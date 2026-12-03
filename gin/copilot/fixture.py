"""Build a small generated/ tree (docs/GIN.md section 2) from REAL source files, for tests and UI checks
when gin.mosaico has not run. Values are copied from the USDA CSVs unchanged ('.' -> null); nothing is made up.
Every meta.json carries "fixture": true.

    python -m gin.copilot.fixture OUT_DIR --lint LengthUniformity.csv --lint-cols ColumnDescriptions.txt \
        --plastic PlasticExtraction_0.csv --images final_dataSet/ [--max-frames 40] [--video usda_1919.mp4]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from gin import config as gconf

MACHINE_NAMES = {"GLCC": "Off-the-shelf machine evaluated for plastic removal (GLCC)",
                 "SM": "Typical cotton gin stick machine", "CC": "Typical cotton gin 6-cylinder inclined cleaner"}
CLASS_DIRS = {"Cotton": "Cotton", "Plastic": "Plastic", "Empty-Tray": "Empty-Tray", "HIE": "HIE"}

# lot.json groups (original column names kept inside each group)
LOT_GROUPS = {
    "settings": ["date", "time", "sclotwt", "sgdensit", "sgload", "sgfrsped", "ginspeed", "rgrksped", "rgrkpwr",
                 "rgoutput", "lcfrsped", "lcspeed", "seedump", "gintime", "lintwt", "turnout", "ginrateb", "gintrash"],
    "seed_cotton.wagon": ["waghull", "wagstick", "wagmote", "wagfine", "wagtwist", "wagtotal", "wagmois", "wagsamwt"],
    "seed_cotton.before_gin": ["ovrhull", "ovrstick", "ovrmote", "ovrfine", "ovrtwist", "ovrtotal", "ovrmois", "ovrsamwt"],
    "lint_after_cleaning.hvi": ["staple", "micronaire", "strength", "leaf", "colorA", "colorB", "oldcolor", "rd", "plusb",
                                "trash", "length", "uniformity"],
    "lint_after_cleaning.afis": ["nepsize", "Neps", "Lw", "LwCV", "UQLw", "SFCw", "Ln", "LnCV", "SFCn", "L5n", "Tottrsh",
                                 "Trshsiz", "Dust", "Trsh", "VFM", "SCNsiz", "SCN", "Fine", "IFC", "Matrat"],
    "lint_after_cleaning.mdta3": ["ta1lint", "ta1trsh", "ta1frag", "ta1dust"],
    "lint_before_cleaning.hvi": ["stapleBC", "micronaireBC", "strengthBC", "leafBC", "color0A", "color0B", "oldcolorBC",
                                 "rdBC", "plusbBC", "trashBC", "lengthBC", "uniformityBC"],
    "lint_before_cleaning.afis": ["nepsizeBC", "NepsBC", "LwBC", "LwCVBC", "UQLwBC", "SFCwBC", "LnBC", "LnCVBC",
                                  "SFCnBC", "L5nBC", "TottrshBC", "TrshsizBC", "DustBC", "TrshBC", "VFMBC", "SCNsizBC",
                                  "SCNBC", "FineBC", "IFCBC", "MatratBC"],
    "plant": ["roomtemp", "roomrh"],
}


def _v(x):
    if x is None or (isinstance(x, float) and x != x):
        return None
    if hasattr(x, "item"):
        x = x.item()
    return x


def _base(seq: str, kind: str, sid: str, title: str, t0_ns: int, date: str) -> dict:
    s = gconf.SOURCES[sid]
    return {"sequence_name": seq, "kind": kind, "source_id": sid, "source_license": s["license"],
            "internal_only": s["internal_only"], "title": title, "t0_ns": int(t0_ns), "date": date, "fixture": True}


def _write(d: Path, meta: dict, extra: dict[str, dict] | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for name, obj in (extra or {}).items():
        (d / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def setups_from_cols(cols_txt: Path | None) -> dict[int, str]:
    """trt -> setup text, parsed from the source's ColumnDescriptions ('trt = ... 1 = Saw gin + ...; 2 = ...')."""
    if not cols_txt or not Path(cols_txt).exists():
        return {}
    text = Path(cols_txt).read_text(encoding="utf-8", errors="replace")
    line = next((ln for ln in text.splitlines() if ln.strip().lower().startswith("trt")), "")
    return {int(m.group(1)): m.group(2).strip().rstrip(";").strip()
            for m in re.finditer(r"(\d)\s*=\s*([^;]+)", line.split(":", 1)[-1])}


def _site(setup: str) -> str | None:
    s = setup.lower()
    if "new mexico" in s or re.search(r"\bnm\b", s):
        return "NM"
    if "mississippi" in s or re.search(r"\bms\b", s):
        return "MS"
    if re.search(r"\bga\b", s) or "georgia" in s:
        return "GA"
    return None


def build_lint(out: Path, csv: Path, cols_txt: Path | None = None) -> int:
    df = pd.read_csv(csv, na_values=".")
    setups = setups_from_cols(cols_txt)
    for row in df.to_dict("records"):
        row = {k: _v(v) for k, v in row.items()}
        lot, trt, cv = int(row["lot"]), int(row["trt"]), str(row["cultivar"])
        setup = setups.get(trt)
        seq = f"LOT_{lot:03d}_T{trt}_{cv}"
        lotj: dict = {}
        for path, cols in LOT_GROUPS.items():
            node = lotj
            parts = path.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = {c: row.get(c) for c in cols if c in row}
        lotj["plant"] = {"room_temp_f": row.get("roomtemp"), "room_rh_pct": row.get("roomrh")}
        meta = {**_base(seq, "lint_lot", "usda_lint_cleaner", f"Lint-cleaner test lot {lot}", 0, str(row.get("date") or "")),
                "lot": lot, "trt": trt, "setup": setup,
                "gin_type": ("roller" if setup and "roller" in setup.lower() else "saw") if setup else None,
                "site": _site(setup) if setup else None, "cultivar": cv, "rep": row.get("rep"),
                "uniformity": row.get("uniformity"), "length_in": row.get("length"), "neps": row.get("Neps"),
                "sfc_w": row.get("SFCw"), "leaf": row.get("leaf"), "turnout_pct": row.get("turnout"),
                "ginrate_bph": row.get("ginrateb"), "moisture_before_gin_pct": row.get("ovrmois")}
        _write(out / "generated" / seq, meta, {"lot.json": lotj})
    return len(df)


def build_plastic(out: Path, csv: Path) -> int:
    df = pd.read_csv(csv, na_values=".")
    for i, row in enumerate(df.to_dict("records")):   # TestRun repeats per plastic type: number by CSV row
        row = {k: _v(v) for k, v in row.items()}
        n = i + 1
        seq = f"PLASTIC_RUN_{n:03d}"
        m = str(row["Machine"])
        meta = {**_base(seq, "plastic_run", "usda_plastic_trials", f"Plastic extraction test run {n}", 0, ""),
                "test_run": row.get("TestRun"), "machine": m, "machine_name": MACHINE_NAMES.get(m, m), "airflow": row.get("Airflow"),
                "plastic": row.get("Plastic"), "size": row.get("Size"), "pct_removed": row.get("% Removed"),
                "seed_cotton_lost_lb_bale": row.get("Seed Cotton Removed (lb/bale)")}
        _write(out / "generated" / seq, meta, {"run.json": row})
    return len(df)


def build_camera(out: Path, images_root: Path, max_frames: int = 40, per_day: int | None = None,
                 all_labels: bool = False) -> int:
    """images_root = the extracted final_dataSet/ (image_dataset.csv + class folders). Up to `max_frames` images
    present on disk are copied in. With all_labels, every CSV row becomes a frame (image None when not copied),
    as gin.mosaico ingest does after a `--max-images` fetch."""
    csv = images_root / "image_dataset.csv"
    df = pd.read_csv(csv)
    df["path"] = [images_root / CLASS_DIRS.get(c, c) / n for c, n in zip(df["TRUE_CLASS"], df["IMAGE_NAME"])]
    df["ts"] = pd.to_datetime(df["DATE_TIME"])
    df["day"] = df["ts"].dt.strftime("%Y-%m-%d")
    have = df[[p.exists() for p in df["path"]]]
    if per_day:
        have = have.groupby("day", group_keys=False).head(per_day)
    chosen = set(have.sort_values("ts").head(max_frames)["IMAGE_NAME"])
    rows_df = df if all_labels else df[df["IMAGE_NAME"].isin(chosen)]
    nd = lambda v: None if (v != v or str(v).strip().upper() in ("ND", ".", "")) else str(v)  # noqa: E731
    for day, g in rows_df.sort_values("ts").groupby("day"):
        seq = f"CAM_{day}"
        d = out / "generated" / seq
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for r in g.itertuples():
            rel = None
            if r.IMAGE_NAME in chosen:
                folder = CLASS_DIRS.get(r.TRUE_CLASS, r.TRUE_CLASS)
                rel = f"frames/{folder}/{re.sub(r'[^A-Za-z0-9._-]', '-', r.IMAGE_NAME)}"   # same naming as gin.mosaico
                dst = d / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copyfile(r.path, dst)
            rows.append({"t_ns": int(r.ts.value), "image": rel, "true_class": r.TRUE_CLASS,
                         "pred_class": nd(r.PRED_CLASS), "vit4_class": nd(r.ViT4_CLASS), "vit2_class": nd(r.ViT2_CLASS),
                         "empty_class": nd(r.EMPTY_CLASS), "image_name": r.IMAGE_NAME, "date_time": r.DATE_TIME})
        pd.DataFrame(rows).to_parquet(d / "frames.parquet", index=False)
        cnt = g["TRUE_CLASS"].value_counts().to_dict()
        meta = {**_base(seq, "camera_day", "usda_gin_camera", f"Gin-stream camera {day}", int(g["ts"].min().value), day),
                "n_frames": len(g), "n_cotton": int(cnt.get("Cotton", 0)), "n_plastic": int(cnt.get("Plastic", 0)),
                "n_empty_tray": int(cnt.get("Empty-Tray", 0)), "n_hand": int(cnt.get("HIE", 0)),
                "n_images": sum(1 for x in rows if x["image"])}
        _write(d, meta)
    return len(rows_df)


def build_video(out: Path, video: Path, sid: str = "usda_film_1919", seq: str | None = None,
                note: str | None = None) -> str:
    item = gconf.VIDEO_FILES[sid][0] if not seq else next(i for i in gconf.VIDEO_FILES[sid] if i["seq"] == seq)
    seq = item["seq"]
    d = out / "generated" / seq
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(video, d / "video.mp4")
    info = {}
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(d / "video.mp4")],
                           capture_output=True, text=True, timeout=30)
        j = json.loads(p.stdout or "{}")
        st = (j.get("streams") or [{}])[0]
        num, den = (st.get("r_frame_rate") or "0/1").split("/")
        info = {"duration_s": round(float(j.get("format", {}).get("duration", 0)), 2), "width": st.get("width"),
                "height": st.get("height"), "fps": round(float(num) / float(den or 1), 3)}
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "2", "-i", str(d / "video.mp4"), "-frames:v", "1",
                        str(d / "poster.jpg")], timeout=60, check=False)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    s = gconf.SOURCES[sid]
    meta = {**_base(seq, "video", sid, s["title"], 0, str(item.get("year", ""))), **info,
            "year": item.get("year"), "color": item.get("color"), "scene": item.get("scene")}
    if note:
        meta["fixture_note"] = note
    _write(d, meta)
    return seq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--lint", type=Path)
    ap.add_argument("--lint-cols", type=Path)
    ap.add_argument("--plastic", type=Path)
    ap.add_argument("--images", type=Path, help="extracted final_dataSet/ directory")
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--all-labels", action="store_true", help="every CSV row as a frame (image only for copied ones)")
    ap.add_argument("--video", type=Path, help="an mp4 of the 1919 USDA film (or an excerpt of it)")
    ap.add_argument("--video-note")
    a = ap.parse_args()
    if a.lint:
        print("lint lots", build_lint(a.out, a.lint, a.lint_cols))
    if a.plastic:
        print("plastic runs", build_plastic(a.out, a.plastic))
    if a.images:
        print("camera frames", build_camera(a.out, a.images, a.max_frames, all_labels=a.all_labels))
    if a.video:
        print("video", build_video(a.out, a.video, note=a.video_note))


if __name__ == "__main__":
    main()
