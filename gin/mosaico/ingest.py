"""Build GinWorld records (docs/GIN.md section 2) in ``generated/<sequence_name>/`` and push each to Mosaico.

    python -m gin.mosaico ingest [--offline] [--kinds camera_day,lint_lot,plastic_run,video,gin_session] [--no-replace]

Two steps, so that ``generated/`` alone is enough for every downstream module:

1. build: raw/ -> generated/<seq>/ (meta.json + lot.json | run.json | frames.parquet + frames/ | video.mp4 + poster.jpg).
   Camera frames are hard links to the raw PNGs (copy when linking fails); videos are transcoded with ffmpeg.
2. push: generated/<seq>/ -> one Mosaico sequence (skipped with ``--offline`` / MOSAICO_OFFLINE=1, or with a
   warning when mosaicod is unreachable).

Topics: /gin/settings (GinLotSettings), /gin/seed_cotton (SeedCottonSample), /gin/lint_quality (LintQuality),
/gin/plastic_trial (PlasticTrialResult), /gin/camera/label (GinCameraLabel), /gin/camera/frame (CompressedImage PNG),
/video/frame (CompressedImage JPEG, decimated to ~2 fps).

``gin_session`` records (GinSim, docs/GIN.md section 7) are written by ``python -m gin.sim``, not built here; ingest
pushes them: /sim/gin_stand (GinSimGinStand), /sim/moisture (GinSimMoisture), /sim/plant (GinSimPlant),
/sim/camera_event (GinSimCameraEvent), /video/frame (the real archival excerpt), all 10 Hz SIMULATED signals with
sequence metadata ``synthetic: true`` and the ground-truth events in ``events_json``.

Time axis: camera days carry the source DATE_TIME (gin-local clock, timezone not stated in the source; encoded as if
UTC). Tables have no full date (lint lots give day-month only, plastic runs none) and videos no capture time: their
messages use a relative axis starting at 0 and ``meta.time_axis`` says so. Nothing is filled in.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import unquote, urlparse

import pandas as pd

from gin.config import SOURCES, VIDEO_FILES, attribution, generated_dir, raw_dir

log = logging.getLogger("gin.mosaico.ingest")

KINDS = ("camera_day", "lint_lot", "plastic_run", "video", "gin_session")
CAMERA_CLASSES = ("Cotton", "Plastic", "Empty-Tray", "HIE")
CLASS_COUNT_KEY = {"Cotton": "n_cotton", "Plastic": "n_plastic", "Empty-Tray": "n_empty_tray", "HIE": "n_hand"}
VIDEO_MAX_W = 1280
MISSING = {".", "", "NA", "N/A", "nan", "NaN"}


# ------------------------------------------------------------------ small helpers


def read_text(path: Path) -> str:
    b = Path(path).read_bytes()
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp1252", errors="replace")


def num(v: Any) -> Any:
    """'.' / '' -> None; numeric strings -> int or float; anything else unchanged (stripped)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return None if isinstance(v, float) and not math.isfinite(v) else v
    s = str(v).strip()
    if s in MISSING:
        return None
    try:
        f = float(s.replace(",", "")) if re.fullmatch(r"-?[\d,]*\.?\d+(e-?\d+)?", s, re.I) else None
    except ValueError:
        f = None
    if f is None:
        return s
    return int(f) if re.fullmatch(r"-?\d+", s) else f


def fnum(v: Any) -> Optional[float]:
    v = num(v)
    return float(v) if isinstance(v, (int, float)) else None


def source_block(source_id: str) -> dict:
    s = SOURCES[source_id]
    return {"id": source_id, "title": s["title"], "authors": s["authors"], "url": s["url"], "doi": s.get("doi"),
            "license": s["license"], "internal_only": bool(s["internal_only"]), "attribution": attribution(source_id)}


def base_meta(seq: str, kind: str, source_id: str, title: str, t0_ns: Optional[int], date: Optional[str],
              time_axis: str) -> dict:
    s = SOURCES[source_id]
    return {"sequence_name": seq, "kind": kind, "source_id": source_id, "source_license": s["license"],
            "internal_only": bool(s["internal_only"]), "title": title, "t0_ns": t0_ns, "date": date,
            "time_axis": time_axis, "source": source_block(source_id)}


def link_or_copy(src: Path, dst: Path) -> str:
    """Hard link ``src`` to ``dst`` (copy when linking fails, e.g. across devices). Returns 'link'|'copy'|'kept'."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if os.path.samefile(src, dst) or dst.stat().st_size == src.stat().st_size:
                return "kept"
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_json(path: Path, obj: Any) -> None:
    from mosaico_io.common import clean_json
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(clean_json(obj), indent=2, ensure_ascii=False))
    os.replace(tmp, path)


# ------------------------------------------------------------------ column descriptions


def parse_column_descriptions(text: str) -> dict[str, str]:
    """``name = description`` lines (tabs / extra spaces allowed) -> {name: description}."""
    out: dict[str, str] = {}
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = re.match(r"^\s*([A-Za-z%][\w %()/.-]*?)\s*=\s*(.+?)\s*$", line)
        if m and not line.lstrip().startswith("*"):
            out.setdefault(m.group(1).strip(), m.group(2).strip())
    return out


def parse_treatments(desc: str) -> dict[int, dict]:
    """'1 = Saw gin + Conventional ... in New Mexico; 2 = ...' -> {1: {setup, gin_type, site}}."""
    body = desc.split(":", 1)[1] if ":" in desc else desc
    out: dict[int, dict] = {}
    for part in re.split(r";\s*", body):
        m = re.match(r"\s*(\d+)\s*=\s*(.+?)\s*\.?\s*$", part)
        if not m:
            continue
        text = m.group(2)
        gin_part = re.split(r"\s+\+\s+|\s+coupled\s+", text, maxsplit=1)[0].lower()
        gin_type = "roller" if "roller gin" in gin_part else "saw" if "saw gin" in gin_part else None
        site = None
        for code, pat in (("NM", r"\bNew Mexico\b|\bNM\b"), ("MS", r"\bMississippi\b|\bMS\b"),
                          ("GA", r"\bGeorgia\b|\bGA\b")):
            if re.search(pat, text):
                site = code
                break
        out[int(m.group(1))] = {"setup": text, "gin_type": gin_type, "site": site}
    return out


def parse_cultivars(desc: str) -> dict[str, str]:
    body = desc.split(":", 1)[1] if ":" in desc else desc
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"([A-Z]{2,}\d+)\s+is\s+([^,;]+)", body)}


# ------------------------------------------------------------------ lint lots


# lot.json groups: original column names, null for '.'
LINT_SETTINGS = ("lot", "trt", "rep", "cultivar", "date", "time", "sclotwt", "sgdensit", "sgload", "sgfrsped",
                 "ginspeed", "rgrksped", "rgrkpwr", "rgoutput", "lcfrsped", "lcspeed", "seedump", "gintime", "lintwt",
                 "turnout", "ginrateb", "gintrash", "sedsamwt")
LINT_WAGON = ("waghull", "wagstick", "wagmote", "wagfine", "wagtwist", "wagtotal", "wagmois", "wagsamwt")
LINT_BEFORE_GIN = ("ovrhull", "ovrstick", "ovrmote", "ovrfine", "ovrtwist", "ovrtotal", "ovrmois", "ovrsamwt")
LINT_HVI = ("staple", "micronaire", "strength", "leaf", "colorA", "colorB", "oldcolor", "rd", "plusb", "trash",
            "length", "uniformity")
LINT_HVI_BC = ("stapleBC", "micronaireBC", "strengthBC", "leafBC", "color0A", "color0B", "oldcolorBC", "rdBC",
               "plusbBC", "trashBC", "lengthBC", "uniformityBC")
LINT_AFIS = ("nepsize", "Neps", "Lw", "LwCV", "UQLw", "SFCw", "Ln", "LnCV", "SFCn", "L5n", "Tottrsh", "Trshsiz",
             "Dust", "Trsh", "VFM", "SCNsiz", "SCN", "Fine", "IFC", "Matrat")
LINT_AFIS_BC = tuple(c + "BC" for c in LINT_AFIS)
LINT_MDTA3 = ("ta1lint", "ta1trsh", "ta1frag", "ta1dust")
LINT_SAMPLE = ("premois", "presamwt")
LINT_PLANT = {"roomtemp": "room_temp_f", "roomrh": "room_rh_pct"}
KEEP_TEXT = {"cultivar", "date", "time"}


def _grp(row: dict, cols: Iterable[str]) -> dict:
    return {c: (row.get(c).strip() if c in KEEP_TEXT and isinstance(row.get(c), str) and row.get(c).strip() not in MISSING
                else None if c in KEEP_TEXT else num(row.get(c))) for c in cols}


def lint_lot_from_row(row: dict, treatments: dict[int, dict], cultivars: dict[str, str]) -> tuple[dict, dict]:
    """One CSV row -> (meta, lot.json)."""
    lot = {
        "settings": _grp(row, LINT_SETTINGS),
        "seed_cotton": {"wagon": _grp(row, LINT_WAGON), "before_gin": _grp(row, LINT_BEFORE_GIN)},
        "lint_after_cleaning": {"hvi": _grp(row, LINT_HVI), "afis": _grp(row, LINT_AFIS),
                                "mdta3": _grp(row, LINT_MDTA3), "sample": _grp(row, LINT_SAMPLE)},
        "lint_before_cleaning": {"hvi": _grp(row, LINT_HVI_BC), "afis": _grp(row, LINT_AFIS_BC)},
        "plant": {new: num(row.get(old)) for old, new in LINT_PLANT.items()},
    }
    known = set(LINT_SETTINGS + LINT_WAGON + LINT_BEFORE_GIN + LINT_HVI + LINT_HVI_BC + LINT_AFIS + LINT_AFIS_BC
                + LINT_MDTA3 + LINT_SAMPLE) | set(LINT_PLANT)
    extra = {k: num(v) for k, v in row.items() if k and k not in known}
    if extra:
        lot["other"] = extra                 # columns added in a later version of the file: kept, not dropped
    s = lot["settings"]
    n, trt, cv = int(s["lot"]), int(s["trt"]), str(s["cultivar"])
    tr = treatments.get(trt, {})
    seq = f"LOT_{n:03d}_T{trt}_{cv}"
    t = s.get("time")
    hhmm = f"{int(t):04d}" if isinstance(t, (int, float)) or (isinstance(t, str) and t.isdigit()) else None
    hvi, afis = lot["lint_after_cleaning"]["hvi"], lot["lint_after_cleaning"]["afis"]
    meta = base_meta(seq, "lint_lot", "usda_lint_cleaner",
                     f"Ginning test lot {n}: treatment {trt} ({tr.get('setup') or 'setup not described'}), {cv} rep {s.get('rep')}",
                     0, None, "relative: no year in the source (day-month only, see test_day); one sample per stage")
    meta.update({
        "lot": n, "trt": trt, "setup": tr.get("setup"), "gin_type": tr.get("gin_type"), "site": tr.get("site"),
        "cultivar": cv, "cultivar_name": cultivars.get(cv), "rep": s.get("rep"),
        "test_day": s.get("date"), "test_time": f"{hhmm[:2]}:{hhmm[2:]}" if hhmm else None,
        "uniformity": hvi.get("uniformity"), "length_in": hvi.get("length"), "neps": afis.get("Neps"),
        "sfc_w": afis.get("SFCw"), "leaf": hvi.get("leaf"), "turnout_pct": s.get("turnout"),
        "ginrate_bph": s.get("ginrateb"), "moisture_before_gin_pct": lot["seed_cotton"]["before_gin"].get("ovrmois"),
        "has_before_cleaning": any(v is not None for v in lot["lint_before_cleaning"]["hvi"].values()),
    })
    return meta, lot


def lint_lot_records(raw: Optional[Path] = None) -> list[tuple[dict, dict]]:
    d = Path(raw or raw_dir()) / "usda_lint_cleaner"
    csv_p, desc_p = d / "LengthUniformity.csv", d / "ColumnDescriptions.txt"
    if not csv_p.is_file():
        log.warning("lint lots: %s missing (run python -m gin.fetch)", csv_p)
        return []
    desc = parse_column_descriptions(read_text(desc_p)) if desc_p.is_file() else {}
    treatments = parse_treatments(desc.get("trt", ""))
    cultivars = parse_cultivars(desc.get("cultivar", ""))
    rows = list(csv.DictReader(io.StringIO(read_text(csv_p))))
    out = [lint_lot_from_row(r, treatments, cultivars) for r in rows if (r.get("lot") or "").strip() not in MISSING]
    for m, _ in out:
        m["column_descriptions"] = "ColumnDescriptions.txt" if desc else None
    return out


# ------------------------------------------------------------------ plastic runs


PLASTIC_COLS = {"TestRun": "test_run", "Treatment": "treatment", "Machine": "machine", "Airflow": "airflow", "Rep": "rep",
                "Plastic": "plastic", "Size": "size", "% Removed": "pct_removed",
                "Trash Removed (lb/bale)": "trash_removed_lb_bale",
                "Seed Cotton Removed (lb/bale)": "seed_cotton_lost_lb_bale",
                "Ginning Rate (lb/hr-ft)": "ginning_rate_lb_hr_ft", "Cotton MCwb (%)": "moisture_wb_pct"}


def _dash_items(desc: str) -> dict[str, str]:
    """'...: GLCC - off-the-shelf ...; SM - typical ...' -> {'glcc': 'off-the-shelf ...', 'sm': ...} (lower keys)."""
    body = desc.split(":", 1)[1] if ":" in desc else desc
    out = {}
    for part in re.split(r";\s*", body):
        m = re.match(r"\s*(.+?)\s+-\s+(.+?)\s*$", part)
        if m:
            out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def parse_airflow_cfm(desc: str) -> dict[str, float]:
    """'airflow settings for GLCC: 10,300, 14,000, and 17,800 cubic ft/min' -> {Low:10300, Med:14000, High:17800}."""
    nums = sorted(float(x.replace(",", "")) for x in re.findall(r"\d{1,3}(?:,\d{3})+|\d{4,}", desc))
    return dict(zip(("Low", "Med", "High"), nums)) if len(nums) == 3 else {}


def plastic_run_records(raw: Optional[Path] = None) -> list[tuple[dict, dict]]:
    d = Path(raw or raw_dir()) / "usda_plastic_trials"
    csv_p, desc_p = d / "PlasticExtraction_0.csv", d / "Column Descriptions.txt"
    if not csv_p.is_file():
        log.warning("plastic runs: %s missing (run python -m gin.fetch)", csv_p)
        return []
    desc = parse_column_descriptions(read_text(desc_p)) if desc_p.is_file() else {}
    machines = _dash_items(desc.get("Machine", ""))
    plastics = _dash_items(desc.get("Plastic", ""))
    sizes = _dash_items(desc.get("Size", ""))
    cfm = parse_airflow_cfm(desc.get("Airflow", ""))
    rows = list(csv.DictReader(io.StringIO(read_text(csv_p))))
    out = []
    for i, r in enumerate(rows, start=1):
        r = {k.strip(): v for k, v in r.items() if k}
        run = {k: (v.strip() if isinstance(v, str) and k in ("Treatment", "Machine", "Airflow", "Plastic", "Size")
                   and v.strip() not in MISSING else None if k in ("Treatment", "Machine", "Airflow", "Plastic", "Size")
                   else num(v)) for k, v in r.items()}
        g = {new: run.get(old) for old, new in PLASTIC_COLS.items()}
        seq = f"PLASTIC_RUN_{i:03d}"
        mach = g["machine"] or ""
        size_key = (g["size"] or "").lower().split(" ")[0]
        meta = base_meta(seq, "plastic_run", "usda_plastic_trials",
                         f"Plastic extraction run {i}: {mach} {g['airflow'] or ''} with {g['plastic']} {g['size']} pieces".replace("  ", " "),
                         0, None, "relative: the source has no dates or times")
        meta.update({
            "row": i, "test_run": g["test_run"], "treatment": g["treatment"], "rep": g["rep"],
            "machine": mach or None, "machine_name": machines.get(mach.lower()),
            "airflow": g["airflow"], "airflow_cfm": cfm.get(g["airflow"]) if g["airflow"] else None,
            "plastic": g["plastic"], "plastic_desc": next((v for k, v in plastics.items()
                                                           if g["plastic"] and k == g["plastic"].lower()), None),
            "size": g["size"], "size_desc": next((v for k, v in sizes.items() if k.split(" ")[0] == size_key), None),
            "pct_removed": g["pct_removed"], "seed_cotton_lost_lb_bale": g["seed_cotton_lost_lb_bale"],
            "trash_removed_lb_bale": g["trash_removed_lb_bale"], "ginning_rate_lb_hr_ft": g["ginning_rate_lb_hr_ft"],
            "moisture_wb_pct": g["moisture_wb_pct"],
        })
        out.append((meta, run))
    return out


# ------------------------------------------------------------------ gin camera days


def camera_root(raw: Optional[Path] = None) -> Path:
    return Path(raw or raw_dir()) / "usda_gin_camera" / "final_dataSet"


def _label(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    return None if s in MISSING or s.upper() == "ND" else s


def _bool(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


def _safe_file(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "-", name)


def camera_day_frames(raw: Optional[Path] = None) -> pd.DataFrame:
    """All rows of image_dataset.csv with t_ns, day and the raw image path (None when not downloaded)."""
    root = camera_root(raw)
    csv_p = root / "image_dataset.csv"
    if not csv_p.is_file():
        log.warning("gin camera: %s missing (run python -m gin.fetch)", csv_p)
        return pd.DataFrame()
    rows = list(csv.DictReader(io.StringIO(read_text(csv_p))))
    index: dict[str, dict[str, Path]] = {}
    for p in root.glob("*/*"):
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            index.setdefault(p.name, {})[p.parent.name] = p
    out = []
    for k, r in enumerate(rows):
        name = (r.get("IMAGE_NAME") or "").strip()
        dt = (r.get("DATE_TIME") or "").strip()
        if not name:
            continue
        try:
            ts = datetime.strptime(dt, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            ts = None
        tc = _label(r.get("TRUE_CLASS"))
        cands = index.get(name, {})
        src = cands.get(tc or "") or (next(iter(cands.values())) if cands else None)
        out.append({"csv_row": k, "image_name": name, "date_time": dt or None, "day": dt[:10] if ts else None,
                    "t_ns": int(ts.timestamp() * 1e9) if ts else None, "true_class": tc,
                    "pred_class": _label(r.get("PRED_CLASS")), "empty_class": _label(r.get("EMPTY_CLASS")),
                    "vit4_class": _label(r.get("ViT4_CLASS")), "vit2_class": _label(r.get("ViT2_CLASS")),
                    "is_classed": _bool(r.get("IS_CLASSED")), "used_in_classifier": _bool(r.get("USED_IN_CLASSIFIER")),
                    "raw_image": str(src) if src else None, "raw_folder": src.parent.name if src else None})
    return pd.DataFrame(out)


def build_camera_days(gen: Path, raw: Optional[Path] = None) -> list[str]:
    df = camera_day_frames(raw)
    if df.empty:
        return []
    df = df[df["day"].notna()]
    seqs = []
    for day, g in df.groupby("day", sort=True):
        seq = f"CAM_{day}"
        d = gen / seq
        g = g.sort_values(["t_ns", "csv_row"]).reset_index(drop=True)
        imgs = []
        wanted = set()
        for r in g.itertuples():
            if isinstance(r.raw_image, str):
                rel = f"frames/{r.raw_folder}/{_safe_file(r.image_name)}"
                link_or_copy(Path(r.raw_image), d / rel)
                wanted.add(rel)
                imgs.append(rel)
            else:
                imgs.append(None)
        if (d / "frames").is_dir():           # frames of an earlier, larger fetch that are no longer in raw/
            for p in (d / "frames").rglob("*"):
                if p.is_file() and p.relative_to(d).as_posix() not in wanted:
                    p.unlink()
        frames = pd.DataFrame({
            "t_ns": g["t_ns"].astype("int64"), "image": imgs, "true_class": g["true_class"],
            "pred_class": g["pred_class"], "vit4_class": g["vit4_class"], "vit2_class": g["vit2_class"],
            "empty_class": g["empty_class"], "image_name": g["image_name"], "date_time": g["date_time"],
            "is_classed": g["is_classed"], "used_in_classifier": g["used_in_classifier"], "csv_row": g["csv_row"]})
        d.mkdir(parents=True, exist_ok=True)
        frames.to_parquet(d / "frames.parquet", index=False)
        counts = g["true_class"].value_counts().to_dict()
        n_img = sum(1 for x in imgs if x)
        meta = base_meta(seq, "camera_day", "usda_gin_camera",
                         f"Gin-stream camera, {day}: {len(g)} hand-labelled images ({n_img} on disk)",
                         int(g["t_ns"].iloc[0]), day,
                         "absolute: DATE_TIME from the source (gin-local clock, timezone not stated; encoded as UTC)")
        meta.update({"n_frames": int(len(g)), "n_images": n_img,
                     **{CLASS_COUNT_KEY[c]: int(counts.get(c, 0)) for c in CAMERA_CLASSES},
                     "n_images_by_class": {c: int(sum(1 for x, tc in zip(imgs, g["true_class"]) if x and tc == c))
                                           for c in CAMERA_CLASSES},
                     "t1_ns": int(g["t_ns"].iloc[-1]),
                     "usda_model_agreement": _agreement(g)})
        write_json(d / "meta.json", meta)
        seqs.append(seq)
    return seqs


_PRED_MAP = {"COTTON": "Cotton", "PLASTIC": "Plastic", "EMPTY_TRAY": "Empty-Tray", "HIE": "HIE"}


def _agreement(g: pd.DataFrame) -> dict:
    """PRED_CLASS (USDA authors' classifier) vs the hand label, on the rows where it made a call."""
    p = g["pred_class"].map(lambda x: _PRED_MAP.get(str(x).upper()) if x else None)
    ok = p.notna()
    return {"n": int(ok.sum()), "n_agree": int((p[ok] == g.loc[ok, "true_class"]).sum()),
            "n_no_prediction": int((~ok).sum())}


# ------------------------------------------------------------------ videos


def ffprobe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode:
        raise RuntimeError(f"ffprobe failed on {path}: {r.stderr[-300:]}")
    j = json.loads(r.stdout)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})

    def rate(s):
        try:
            a, b = str(s).split("/")
            return round(float(a) / float(b), 3) if float(b) else None
        except (ValueError, ZeroDivisionError):
            return None
    dur = v.get("duration") or j.get("format", {}).get("duration")
    return {"codec": v.get("codec_name"), "width": v.get("width"), "height": v.get("height"),
            "fps": rate(v.get("avg_frame_rate")) or rate(v.get("r_frame_rate")), "pix_fmt": v.get("pix_fmt"),
            "duration_s": round(float(dur), 3) if dur else None,
            "has_audio": any(s.get("codec_type") == "audio" for s in j.get("streams", [])),
            "size_bytes": int(j.get("format", {}).get("size") or 0)}


def transcode(src: Path, dst: Path, max_w: int = VIDEO_MAX_W, crf: int = 22) -> None:
    """H.264 yuv420p, <= max_w wide (square pixels), +faststart, audio dropped."""
    part = dst.with_name(dst.stem + ".part.mp4")
    vf = f"scale='min({max_w},trunc(iw*sar/2)*2)':-2,setsar=1,format=yuv420p"
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(part)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not part.exists():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed on {src.name}: {r.stderr[-500:]}")
    os.replace(part, dst)


def poster(video: Path, dst: Path, duration_s: Optional[float]) -> None:
    t = max(0.0, min(60.0, 0.2 * (duration_s or 0)))
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
           "-q:v", "3", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not dst.exists():
        raise RuntimeError(f"poster failed for {video}: {r.stderr[-300:]}")


def _file_title(url: str) -> str:
    name = unquote(Path(urlparse(url).path).name)
    return re.sub(r"\.[A-Za-z0-9]+$", "", name).replace("_", " ")


def video_specs() -> list[tuple[str, dict]]:
    return [(sid, spec) for sid, files in VIDEO_FILES.items() for spec in files]


def build_video(gen: Path, sid: str, spec: dict, raw: Optional[Path] = None) -> Optional[str]:
    seq = spec["seq"]
    d = gen / seq
    src = Path(raw or raw_dir()) / sid / spec["name"]
    video, post = d / "video.mp4", d / "poster.jpg"
    if not src.is_file():
        if video.is_file() and (d / "meta.json").is_file():
            log.info("  %s: raw file missing, keeping the existing record", seq)
            return seq
        log.warning("  %s: %s not downloaded -> no record (run python -m gin.fetch)", seq, src.name)
        return None
    d.mkdir(parents=True, exist_ok=True)
    if not video.is_file() or video.stat().st_mtime < src.stat().st_mtime:
        log.info("  %s: transcoding %s ...", seq, src.name)
        t = time.time()
        transcode(src, video)
        log.info("    %.0fs", time.time() - t)
    info = ffprobe(video)
    if not post.is_file() or post.stat().st_mtime < video.stat().st_mtime:
        poster(video, post, info["duration_s"])
    src_info = ffprobe(src)
    s = SOURCES[sid]
    many = len(VIDEO_FILES.get(sid, [])) > 1
    title = f"{_file_title(spec['url'])}" if many else s["title"]
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", spec["url"])
    date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None
    meta = base_meta(seq, "video", sid, title, 0, date,
                     "relative: video time (frame t_ns = seconds from the start of the video)")
    meta.update({"duration_s": info["duration_s"], "width": info["width"], "height": info["height"],
                 "fps": info["fps"], "year": spec.get("year"), "color": bool(spec.get("color")),
                 "scene": spec.get("scene"), "video": "video.mp4", "poster": "poster.jpg",
                 "file_url": spec["url"], "source_collection": s["title"],
                 "original": {"file": spec["name"], "codec": src_info["codec"], "width": src_info["width"],
                              "height": src_info["height"], "fps": src_info["fps"],
                              "duration_s": src_info["duration_s"], "has_audio": src_info["has_audio"],
                              "size_bytes": src_info["size_bytes"]}})
    if date:
        meta["date_from"] = "file name"
    write_json(d / "meta.json", meta)
    return seq


# ------------------------------------------------------------------ build


def _write_table_record(gen: Path, meta: dict, payload: dict, fname: str) -> str:
    d = gen / meta["sequence_name"]
    write_json(d / fname, payload)
    write_json(d / "meta.json", meta)
    return meta["sequence_name"]


def build(kinds: Iterable[str] = KINDS, gen: Optional[Path] = None, raw: Optional[Path] = None) -> dict[str, list[str]]:
    """raw/ -> generated/. Returns {kind: [sequence_name, ...]}."""
    gen = Path(gen or generated_dir())
    gen.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {}
    kinds = list(kinds)
    if "lint_lot" in kinds:
        out["lint_lot"] = [_write_table_record(gen, m, p, "lot.json") for m, p in lint_lot_records(raw)]
    if "plastic_run" in kinds:
        out["plastic_run"] = [_write_table_record(gen, m, p, "run.json") for m, p in plastic_run_records(raw)]
    if "camera_day" in kinds:
        out["camera_day"] = build_camera_days(gen, raw)
    if "video" in kinds:
        vids = []
        for sid, spec in video_specs():
            try:
                s = build_video(gen, sid, spec, raw)
            except Exception as e:  # noqa: BLE001 - one bad video must not stop the others
                log.warning("  ! %s: %s", spec["seq"], e)
                s = None
            if s:
                vids.append(s)
        out["video"] = vids
    if "gin_session" in kinds:      # written by python -m gin.sim (needs the video + camera records above)
        out["gin_session"] = [p.name for p in record_dirs(gen, ["gin_session"])]
        if not out["gin_session"]:
            log.info("no gin_session records (run python -m gin.sim to simulate them)")
    for k, v in out.items():
        log.info("built %d %s record(s)", len(v), k)
    return out


# ------------------------------------------------------------------ push to Mosaico


def _seq_metadata(meta: dict, d: Path, topics: list[tuple[str, str]]) -> dict:
    from mosaico_io.common import metadata_safe
    out = dict(meta)
    for f in ("lot.json", "run.json"):
        if (d / f).is_file():
            out["record_json"] = (d / f).read_text()      # exact payload, so online == offline
    if (d / "events.jsonl").is_file():
        out["events_json"] = json.dumps([json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()
                                         if x.strip()])  # ground truth of a GinSim session, exact
    out["topics"] = [{"topic": t, "ontology": o} for t, o in topics]
    return {k: v for k, v in metadata_safe(out).items() if v is not None}


def _f(v) -> Optional[float]:
    return fnum(v)


def _s(v) -> Optional[str]:
    """str or None (pandas reads null strings back as NaN)."""
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def push_record(d: Path, client, replace: bool = True, video_fps: float = 2.0, jpeg_quality: int = 80) -> str:
    """generated/<seq>/ -> Mosaico sequence (replaced when it exists)."""
    from mosaicolabs import CompressedImage, Message, SessionLevelErrorPolicy
    from mosaicolabs.models.sensors.image import ImageFormat
    from gin.mosaico import ontology as O

    d = Path(d)
    meta = json.loads((d / "meta.json").read_text())
    seq, kind = meta["sequence_name"], meta["kind"]
    if client.sequence_exists(seq):
        if not replace:
            return seq
        client.sequence_delete(seq)
    t0 = int(meta.get("t0_ns") or 0)

    if kind == "lint_lot":
        lot = json.loads((d / "lot.json").read_text())
        topics = [(O.TOPIC_SETTINGS, "GinLotSettings"), (O.TOPIC_SEED_COTTON, "SeedCottonSample"),
                  (O.TOPIC_LINT_QUALITY, "LintQuality")]
        with client.sequence_create(sequence_name=seq, metadata=_seq_metadata(meta, d, topics),
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            s = lot["settings"]
            tw = sw.topic_create(O.TOPIC_SETTINGS, {"time_axis": meta["time_axis"], "fields": "original column names"},
                                 O.GinLotSettings)
            kw = {c: _f(s.get(c)) for c in LINT_SETTINGS if c not in ("lot", "trt", "rep", "cultivar", "date", "time")}
            tw.push(Message(timestamp_ns=t0, data=O.GinLotSettings(
                lot=int(s["lot"]), trt=int(s["trt"]), rep=int(s["rep"]), cultivar=str(s["cultivar"]),
                setup=meta.get("setup"), gin_type=meta.get("gin_type"), site=meta.get("site"),
                roomtemp=_f(lot["plant"].get("room_temp_f")), roomrh=_f(lot["plant"].get("room_rh_pct")), **kw)))
            tw = sw.topic_create(O.TOPIC_SEED_COTTON, {"time_axis": "message 0 = wagon, 1 = before gin",
                                                       "units": "% (moisture % dry basis), lb"}, O.SeedCottonSample)
            for i, (loc, pre) in enumerate((("wagon", "wag"), ("before_gin", "ovr"))):
                g = lot["seed_cotton"][loc]
                tw.push(Message(timestamp_ns=t0 + i, data=O.SeedCottonSample(
                    lot=int(s["lot"]), location=loc, hull_pct=_f(g.get(pre + "hull")), stick_pct=_f(g.get(pre + "stick")),
                    mote_pct=_f(g.get(pre + "mote")), fine_pct=_f(g.get(pre + "fine")),
                    twist_pct=_f(g.get(pre + "twist")), total_pct=_f(g.get(pre + "total")),
                    moisture_db_pct=_f(g.get(pre + "mois")), sample_wt_lb=_f(g.get(pre + "samwt")))))
            tw = sw.topic_create(O.TOPIC_LINT_QUALITY, {"time_axis": "message 0 = before lint cleaning, 1 = after"},
                                 O.LintQuality)
            for i, stage in enumerate(("before_cleaning", "after_cleaning")):
                grp = lot[f"lint_{stage}"]
                bc = "BC" if stage == "before_cleaning" else ""
                hvi, afis = grp["hvi"], grp["afis"]
                hv = {f"hvi_{c.lower()}": _f(hvi.get(c + bc)) for c in ("staple", "micronaire", "strength", "leaf",
                                                                          "oldcolor", "rd", "plusb", "trash", "length",
                                                                          "uniformity")}
                hv["hvi_color_a"] = _f(hvi.get("color0A" if bc else "colorA"))
                hv["hvi_color_b"] = _f(hvi.get("color0B" if bc else "colorB"))
                af = {f"afis_{c.lower()}": _f(afis.get(c + bc)) for c in LINT_AFIS}
                extra = {}
                if not bc:
                    md, sm = grp["mdta3"], grp["sample"]
                    extra = {"mdta3_lint": _f(md.get("ta1lint")), "mdta3_trash": _f(md.get("ta1trsh")),
                             "mdta3_frag": _f(md.get("ta1frag")), "mdta3_dust": _f(md.get("ta1dust")),
                             "moisture_db_pct": _f(sm.get("premois")), "sample_wt_lb": _f(sm.get("presamwt"))}
                tw.push(Message(timestamp_ns=t0 + i, data=O.LintQuality(lot=int(s["lot"]), stage=stage, **hv, **af,
                                                                         **extra)))
        return seq

    if kind == "plastic_run":
        topics = [(O.TOPIC_PLASTIC_TRIAL, "PlasticTrialResult")]
        with client.sequence_create(sequence_name=seq, metadata=_seq_metadata(meta, d, topics),
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            tw = sw.topic_create(O.TOPIC_PLASTIC_TRIAL, {"time_axis": meta["time_axis"]}, O.PlasticTrialResult)
            tw.push(Message(timestamp_ns=t0, data=O.PlasticTrialResult(
                row=int(meta["row"]), test_run=int(meta["test_run"]), treatment=str(meta["treatment"]),
                machine=str(meta["machine"]), airflow=meta.get("airflow"), airflow_cfm=_f(meta.get("airflow_cfm")),
                rep=int(meta["rep"]), plastic=str(meta["plastic"]), size=str(meta["size"]),
                pct_removed=_f(meta.get("pct_removed")), trash_removed_lb_bale=_f(meta.get("trash_removed_lb_bale")),
                seed_cotton_lost_lb_bale=_f(meta.get("seed_cotton_lost_lb_bale")),
                ginning_rate_lb_hr_ft=_f(meta.get("ginning_rate_lb_hr_ft")),
                moisture_wb_pct=_f(meta.get("moisture_wb_pct")))))
        return seq

    if kind == "camera_day":
        fr = pd.read_parquet(d / "frames.parquet")
        imgs = fr[fr["image"].notna()].drop_duplicates("image")
        topics = [(O.TOPIC_CAMERA_LABEL, "GinCameraLabel")]
        if len(imgs):
            topics.append((O.TOPIC_CAMERA_FRAME, "CompressedImage/PNG"))
        with client.sequence_create(sequence_name=seq, metadata=_seq_metadata(meta, d, topics),
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            tw = sw.topic_create(O.TOPIC_CAMERA_LABEL, {"time_axis": meta["time_axis"], "nd": "ND -> null",
                                                        "classes": list(CAMERA_CLASSES)}, O.GinCameraLabel)
            for r in fr.itertuples():
                tw.push(Message(timestamp_ns=int(r.t_ns), data=O.GinCameraLabel(
                    image_name=str(r.image_name), true_class=str(r.true_class), pred_class=_s(r.pred_class),
                    empty_class=_s(r.empty_class), vit4_class=_s(r.vit4_class), vit2_class=_s(r.vit2_class),
                    is_classed=None if pd.isna(r.is_classed) else bool(r.is_classed),
                    used_in_classifier=None if pd.isna(r.used_in_classifier) else bool(r.used_in_classifier),
                    has_image=_s(r.image) is not None, image=_s(r.image))))
            if len(imgs):
                ti = sw.topic_create(O.TOPIC_CAMERA_FRAME, {
                    "format": "png", "kind": "gin-stream plastic-detection camera, 640x480",
                    "files": [{"image": r.image, "image_name": r.image_name, "t_ns": int(r.t_ns)} for r in imgs.itertuples()],
                    "note": "message k = files[k]"}, CompressedImage)
                for r in imgs.itertuples():
                    ti.push(Message(timestamp_ns=int(r.t_ns), data=CompressedImage(
                        data=(d / r.image).read_bytes(), format=ImageFormat.PNG)))
        return seq

    def push_video_frames(sw, video: Path, extra: Optional[dict] = None) -> None:
        from mosaico_io.ingest import _iter_jpeg_frames
        src_fps = float(meta.get("fps") or 25.0)
        every = max(1, round(src_fps / video_fps))
        tv = sw.topic_create(O.TOPIC_VIDEO_FRAME, {"fps": src_fps / every, "source_fps": src_fps, "format": "jpeg",
                                                   "every_nth_frame": every, "time_axis": meta["time_axis"],
                                                   "video": "video.mp4 (full rate in generated/)", **(extra or {})},
                             CompressedImage)
        for _k, t_v, jpg in _iter_jpeg_frames(video, every, jpeg_quality):
            tv.push(Message(timestamp_ns=int(t0 + round(t_v * 1e9)), data=CompressedImage(data=jpg, format=ImageFormat.JPEG)))

    if kind == "video":
        topics = [(O.TOPIC_VIDEO_FRAME, "CompressedImage/JPEG")]
        with client.sequence_create(sequence_name=seq, metadata=_seq_metadata(meta, d, topics),
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            push_video_frames(sw, d / "video.mp4")
        return seq

    if kind == "gin_session":
        df = pd.read_parquet(d / "signals.parquet")
        events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "events.jsonl").is_file() else []
        hz = int(meta.get("hz") or 10)
        topics = [(tp, O.SIM_TOPIC_CLASS[tp].__name__) for tp in O.SIM_TOPIC_COLUMNS]
        video = d / "video.mp4"
        if video.is_file():
            topics.append((O.TOPIC_VIDEO_FRAME, "CompressedImage/JPEG"))
        frame_at = [None] * len(df)                       # camera frame of the plastic event covering each sample
        tsec = df["t_ns"].to_numpy() / 1e9
        for ev in events:
            if ev.get("camera_frame"):
                for i in range(len(df)):
                    if ev["t_start"] <= tsec[i] <= ev["t_end"]:
                        frame_at[i] = ev["camera_frame"]
        units = {c: (meta.get("calibration") or {}).get(c, {}).get("unit") for c in df.columns if c != "t_ns"}
        with client.sequence_create(sequence_name=seq, metadata=_seq_metadata(meta, d, topics),
                                    on_error=SessionLevelErrorPolicy.Delete) as sw:
            for tp, cols in O.SIM_TOPIC_COLUMNS.items():
                cls = O.SIM_TOPIC_CLASS[tp]
                tw = sw.topic_create(tp, {"synthetic": True, "simulator": meta.get("simulator"), "hz": hz,
                                          "columns": list(cols), "units": {c: units.get(c) for c in cols},
                                          "time_axis": meta["time_axis"],
                                          "note": "SIMULATED signals (GinSim), not measurements"}, cls)
                sub = df[["t_ns", *cols]]
                for i, row in enumerate(sub.itertuples(index=False)):
                    vals = row._asdict()
                    ts = int(t0 + int(vals.pop("t_ns")))
                    if cls is O.GinSimCameraEvent:
                        data = cls(plastic_detected=bool(vals["plastic_detected"]),
                                   air_knife_fired=bool(vals["air_knife_fired"]), camera_frame=frame_at[i])
                    elif cls is O.GinSimPlant:
                        data = cls(plant_power_kw=float(vals["plant_power_kw"]), fan_static_inwc=float(vals["fan_static_inwc"]),
                                   lint_flow_lb_min=float(vals["lint_flow_lb_min"]), bale_count=int(vals["bale_count"]))
                    else:
                        data = cls(**{k: float(v) for k, v in vals.items()})
                    tw.push(Message(timestamp_ns=ts, data=data))
            if video.is_file():
                push_video_frames(sw, video, {"archival": True, "note": meta.get("video_note")})
        return seq

    raise ValueError(f"unknown kind {kind!r} in {d}")


def record_dirs(gen: Optional[Path] = None, kinds: Iterable[str] = KINDS) -> list[Path]:
    gen = Path(gen or generated_dir())
    kinds = set(kinds)
    out = []
    if not gen.is_dir():
        return out
    for p in sorted(gen.iterdir()):
        mp = p / "meta.json"
        if mp.is_file():
            try:
                if json.loads(mp.read_text()).get("kind") in kinds:
                    out.append(p)
            except json.JSONDecodeError:
                continue
    return out


def push_all(dirs: list[Path], client, replace: bool = True, video_fps: float = 2.0) -> tuple[int, list[str]]:
    failed = []
    for d in dirs:
        t = time.time()
        try:
            push_record(d, client, replace=replace, video_fps=video_fps)
            log.info("  pushed %s (%.1fs)", d.name, time.time() - t)
        except Exception as e:  # noqa: BLE001 - one bad record must not stop the others
            failed.append(d.name)
            log.warning("  ! %s not pushed: %s: %s", d.name, type(e).__name__, str(e)[:300])
    return len(dirs) - len(failed), failed


def push_sessions(seqs: Iterable[str], replace: bool = True, video_fps: float = 2.0) -> int:
    """Push GinSim session records to mosaicod (used by ``python -m gin.sim``). Warns and returns 0 when mosaicod
    is unreachable (generated/ is complete; ``gin.mosaico ingest --no-build`` pushes them later)."""
    from mosaico_io.common import connect, host_port
    import gin.mosaico.ontology  # noqa: F401
    dirs = [generated_dir() / s for s in seqs if (generated_dir() / s / "meta.json").is_file()]
    sdk_log = logging.getLogger("mosaicolabs")
    sdk_log.setLevel(logging.CRITICAL)
    try:
        client = connect(timeout=5)
    except Exception as e:  # noqa: BLE001
        h, p = host_port()
        print(f"WARNING: mosaicod unreachable at {h}:{p} ({type(e).__name__}); {len(dirs)} sessions are in generated/ "
              f"only. Push later with `python -m gin.mosaico ingest --kinds gin_session --no-build`.", file=sys.stderr)
        return 0
    finally:
        sdk_log.setLevel(logging.WARNING)
    n, failed = push_all(dirs, client, replace=replace, video_fps=video_fps)
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass
    h, p = host_port()
    print(f"pushed {n}/{len(dirs)} gin sessions to mosaicod {h}:{p}" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def main(argv=None) -> int:
    import argparse
    from mosaico_io.common import _env_offline, host_port
    ap = argparse.ArgumentParser(prog="python -m gin.mosaico ingest",
                                 description="raw/ -> generated/ records + Mosaico sequences (docs/GIN.md section 2)")
    ap.add_argument("--offline", action="store_true", help="only write generated/ (no mosaicod)")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--no-replace", action="store_true", help="keep Mosaico sequences that already exist")
    ap.add_argument("--no-build", action="store_true", help="push the existing generated/ records only")
    ap.add_argument("--video-fps", type=float, default=2.0, help="video frame rate on /video/frame (default 2)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("mosaicolabs").setLevel(logging.WARNING)
    kinds = [k.strip() for k in a.kinds.split(",") if k.strip()]
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        ap.error(f"unknown kind(s) {bad}; known: {KINDS}")
    t = time.time()
    built = {} if a.no_build else build(kinds)
    dirs = record_dirs(kinds=kinds)
    summary = ", ".join(f"{len(v)} {k}" for k, v in built.items())
    if a.offline or _env_offline():
        print(f"done (offline): {summary or f'{len(dirs)} records'} in generated/ ({generated_dir()}) "
              f"in {time.time() - t:.1f}s")
        return 0
    try:
        from mosaico_io.common import connect
        import gin.mosaico.ontology  # noqa: F401  (registers the gin ontology)
        sdk_log = logging.getLogger("mosaicolabs")
        sdk_log.setLevel(logging.CRITICAL)        # the SDK logs a traceback per retry while probing
        try:
            client = connect(timeout=5)
        finally:
            sdk_log.setLevel(logging.WARNING)
    except Exception as e:  # noqa: BLE001
        h, p = host_port()
        print(f"WARNING: mosaicod unreachable at {h}:{p} ({type(e).__name__}: {str(e)[:200]}).\n"
              f"         generated/ is complete ({summary}); nothing was pushed to Mosaico. Start mosaicod and run\n"
              f"         `python -m gin.mosaico ingest --no-build`, or use MOSAICO_OFFLINE=1 downstream.",
              file=sys.stderr)
        return 0
    n, failed = push_all(dirs, client, replace=not a.no_replace, video_fps=a.video_fps)
    try:
        client.close()
    except Exception:  # noqa: BLE001
        pass
    h, p = host_port()
    print(f"done: {summary or 'no build'}; pushed {n}/{len(dirs)} sequences to mosaicod {h}:{p} "
          f"in {time.time() - t:.1f}s" + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
