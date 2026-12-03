"""GinWorld queries for the copilot: same answers online (mosaicod) and offline (gin/data/generated/).

    list_records(kind=None, **filters) -> list[dict]       record metadata rows (meta.json keys + dir)
    get_record(seq) -> dict                                 row + payload (lot / run / frames / video paths)
    camera_frames(day=None, true_class=None, limit=None, has_image=None) -> DataFrame
    camera_frame_bytes(seq, image) -> bytes | None          the image of one camera frame
    lint_lots(**filters) -> DataFrame                       one row per lot: meta keys + every original column
    plastic_runs(**filters) -> DataFrame                    one row per plastic-extraction row
    videos() -> list[dict]

Filters follow ``mosaico_io.query``: ``machine="GLCC"``, ``trt=[1, 2]`` (one-of), ``pct_removed__gt=80``,
``sequence_name="LOT_0*"`` (glob). Missing values are None / NaN, never filled.
Online / offline: MOSAICO_OFFLINE=1 forces local files, =0 forces mosaicod; unset tries mosaicod once and falls
back to local files (``mosaico_io.common.is_offline``).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from gin.config import SOURCES, generated_dir
from mosaico_io.common import is_offline
from mosaico_io.query import _match_local, _split_filter

KINDS = ("camera_day", "lint_lot", "plastic_run", "video")
BASE_KEYS = ("sequence_name", "kind", "source_id", "source_license", "internal_only", "title", "t0_ns", "date")
CLASS_ALIASES = {"cotton": "Cotton", "plastic": "Plastic", "empty-tray": "Empty-Tray", "empty_tray": "Empty-Tray",
                 "empty": "Empty-Tray", "hie": "HIE", "hand": "HIE", "hand_in_view": "HIE"}
FRAME_COLS = ("sequence_name", "day", "t_ns", "captured_at", "image_name", "image", "image_path", "true_class",
              "pred_class", "empty_class", "vit4_class", "vit2_class", "is_classed", "used_in_classifier")
_CACHE_TTL_S = 60.0
_cache: dict[str, tuple[float, Any]] = {}


def clear_cache() -> None:
    _cache.clear()


def _gen() -> Path:
    return generated_dir()


def _record_dir(seq: str) -> Optional[Path]:
    d = _gen() / seq
    return d if (d / "meta.json").is_file() else None


def _row(meta: dict, read_from: str) -> dict:
    m = {k: v for k, v in meta.items() if k not in ("record_json",)}
    for k in BASE_KEYS:
        m.setdefault(k, None)
    d = _record_dir(str(m["sequence_name"]))
    m["dir"] = str(d) if d else None
    m["read_from"] = read_from
    return m


# ------------------------------------------------------------------ metadata (offline / online)


def _local_metas() -> list[dict]:
    root = _gen()
    out = []
    if not root.is_dir():
        return out
    for p in sorted(root.iterdir()):
        mp = p / "meta.json"
        if not mp.is_file():
            continue
        try:
            m = json.loads(mp.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if m.get("kind") in KINDS:
            out.append(m)
    return out


def _client():
    from mosaico_io.common import connect
    import gin.mosaico.ontology  # noqa: F401  (registers the gin ontology classes)
    return connect()


def _online_metas() -> list[dict]:
    hit = _cache.get("metas")
    if hit and time.time() - hit[0] < _CACHE_TTL_S:
        return hit[1]
    client = _client()
    names = None
    try:
        from mosaicolabs import QuerySequence
        resp = client.query(QuerySequence().with_user_metadata("kind", in_=list(KINDS)))
        names = [it.sequence.name for it in resp] if resp else []
    except Exception:  # noqa: BLE001 - fall back to listing everything
        names = None
    if names is None:
        names = client.list_sequences()
    out = []
    for n in names:
        h = client.sequence_handler(n)
        if h is None:
            continue
        m = dict(h.user_metadata)
        if m.get("kind") in KINDS and m.get("source_id") in SOURCES:
            m.setdefault("sequence_name", n)
            out.append(m)
    _cache["metas"] = (time.time(), out)
    return out


def _metas() -> tuple[list[dict], str]:
    return (_local_metas(), "local") if is_offline() else (_online_metas(), "mosaico")


def _filtered(rows: Iterable[dict], filters: dict) -> list[dict]:
    parsed = [_split_filter(k, v) for k, v in filters.items() if v is not None]
    return [r for r in rows if all(_match_local(r, k, op, v) for k, op, v in parsed)]


def list_records(kind: Optional[str] = None, **filters) -> list[dict]:
    """Record rows (meta.json keys + ``dir`` + ``read_from``), sorted by kind then sequence name."""
    metas, src = _metas()
    if kind:
        filters["kind"] = kind
    rows = [_row(m, src) for m in _filtered(metas, filters)]
    rows.sort(key=lambda r: (KINDS.index(r["kind"]) if r["kind"] in KINDS else 9, str(r["sequence_name"])))
    return rows


def _meta(seq: str) -> tuple[dict, str]:
    if is_offline():
        d = _record_dir(seq)
        if d is None:
            raise KeyError(f"record not found in {_gen()}: {seq}")
        return json.loads((d / "meta.json").read_text()), "local"
    h = _client().sequence_handler(seq)
    if h is None:
        raise KeyError(f"sequence not found in mosaicod: {seq}")
    m = dict(h.user_metadata)
    m.setdefault("sequence_name", seq)
    return m, "mosaico"


def _payload(meta: dict, fname: str) -> Optional[dict]:
    d = _record_dir(meta["sequence_name"])
    if d is not None and (d / fname).is_file():
        return json.loads((d / fname).read_text())
    if meta.get("record_json"):
        return json.loads(meta["record_json"])
    return None


def _local_file(seq: str, rel: Optional[str]) -> Optional[str]:
    d = _record_dir(seq)
    if d is None or not isinstance(rel, str) or not rel:
        return None
    p = d / rel
    return str(p) if p.is_file() else None


def get_record(seq: str) -> dict:
    """Row + payload: ``lot`` (lot.json) | ``run`` (run.json) | ``frames`` (list of frame dicts) |
    ``video_path`` / ``poster_path`` (local files, None when only Mosaico has the record)."""
    meta, src = _meta(seq)
    row = _row(meta, src)
    kind = row["kind"]
    if kind == "lint_lot":
        row["lot"] = _payload(meta, "lot.json")
    elif kind == "plastic_run":
        row["run"] = _payload(meta, "run.json")
    elif kind == "camera_day":
        row["frames"] = _frames_of(seq, src).to_dict("records")
    elif kind == "video":
        row["video_path"] = _local_file(seq, meta.get("video") or "video.mp4")
        row["poster_path"] = _local_file(seq, meta.get("poster") or "poster.jpg")
    return row


# ------------------------------------------------------------------ camera frames


def _norm_class(c: Optional[str]) -> Optional[str]:
    if c is None:
        return None
    return CLASS_ALIASES.get(str(c).strip().lower(), str(c).strip())


def _frames_local(seq: str) -> pd.DataFrame:
    d = _record_dir(seq)
    if d is None or not (d / "frames.parquet").is_file():
        return pd.DataFrame(columns=list(FRAME_COLS))
    df = pd.read_parquet(d / "frames.parquet")
    df["image_path"] = [str(d / x) if isinstance(x, str) and (d / x).is_file() else None for x in df["image"]]
    return df


def _frames_online(seq: str) -> pd.DataFrame:
    from gin.mosaico.ontology import TOPIC_CAMERA_FRAME, TOPIC_CAMERA_LABEL, GinCameraLabel
    client = _client()
    th = client.topic_handler(seq, TOPIC_CAMERA_LABEL)
    if th is None:
        return pd.DataFrame(columns=list(FRAME_COLS))
    rows = []
    for msg in th.get_data_streamer():
        lab = msg.get_data(GinCameraLabel) if hasattr(msg, "get_data") else msg.data
        rows.append({"t_ns": int(msg.timestamp_ns), "image_name": lab.image_name, "true_class": lab.true_class,
                     "pred_class": lab.pred_class, "empty_class": lab.empty_class, "vit4_class": lab.vit4_class,
                     "vit2_class": lab.vit2_class, "is_classed": lab.is_classed,
                     "used_in_classifier": lab.used_in_classifier, "has_image": lab.has_image,
                     "image": getattr(lab, "image", None)})
    df = pd.DataFrame(rows)
    files = {}
    fh = client.topic_handler(seq, TOPIC_CAMERA_FRAME)
    if fh is not None:
        for f in fh.user_metadata.get("files") or []:
            files.setdefault((f.get("image_name"), int(f.get("t_ns"))), f.get("image"))
    if len(df):
        df["image"] = [im if isinstance(im, str) and im else files.get((n, int(t))) if h else None
                       for im, n, t, h in zip(df["image"], df["image_name"], df["t_ns"], df["has_image"])]
        df["image_path"] = [_local_file(seq, x) for x in df["image"]]
        df["date_time"] = pd.to_datetime(df["t_ns"], unit="ns").dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def _frames_of(seq: str, src: str) -> pd.DataFrame:
    df = _frames_local(seq) if src == "local" else _frames_online(seq)
    if df.empty:
        return pd.DataFrame(columns=list(FRAME_COLS))
    df = df.copy()
    df["sequence_name"] = seq
    df["day"] = seq[4:] if seq.startswith("CAM_") else None
    df["captured_at"] = df["date_time"].str.replace(" ", "T") if "date_time" in df else None
    for c in FRAME_COLS:
        if c not in df:
            df[c] = None
    df = df.astype({c: object for c in ("pred_class", "empty_class", "vit4_class", "vit2_class", "image",
                                        "image_path")})
    df = df.where(df.notna(), None)
    return df[list(FRAME_COLS)].reset_index(drop=True)


def camera_frames(day: Optional[str | list[str]] = None, true_class: Optional[str | list[str]] = None,
                  limit: Optional[int] = None, has_image: Optional[bool] = None) -> pd.DataFrame:
    """Hand-labelled gin-camera frames with the USDA authors' model outputs, in time order.

    ``day``: 'YYYY-MM-DD' (or a list); ``true_class``: Cotton | Plastic | Empty-Tray | HIE (aliases: plastic,
    empty_tray, hand ...); ``has_image=True`` keeps frames whose image is available. ``image_path`` is the
    local file (None when the image was not downloaded, or only Mosaico has it: use camera_frame_bytes)."""
    metas, src = _metas()
    days = {day} if isinstance(day, str) else set(day) if day else None
    seqs = sorted(m["sequence_name"] for m in metas if m.get("kind") == "camera_day"
                  and (days is None or m.get("date") in days or str(m["sequence_name"])[4:] in days))
    frames = [_frames_of(s, src) for s in seqs]
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=list(FRAME_COLS))
    df = pd.concat(frames, ignore_index=True)
    if true_class:
        want = {_norm_class(c) for c in ([true_class] if isinstance(true_class, str) else true_class)}
        df = df[df["true_class"].isin(want)]
    if has_image is not None:
        df = df[df["image"].notna() == bool(has_image)]
    df = df.sort_values(["t_ns", "image_name"], kind="stable")
    if limit:
        df = df.head(int(limit))
    return df.reset_index(drop=True)


def camera_frame_bytes(seq: str, image: str) -> Optional[bytes]:
    """Image bytes of one frame (``image`` = the frames' relative path): local file, else the Mosaico
    /gin/camera/frame message."""
    p = _local_file(seq, image)
    if p:
        return Path(p).read_bytes()
    if is_offline():
        return None
    from mosaicolabs import CompressedImage
    from gin.mosaico.ontology import TOPIC_CAMERA_FRAME
    fh = _client().topic_handler(seq, TOPIC_CAMERA_FRAME)
    if fh is None:
        return None
    files = fh.user_metadata.get("files") or []
    k = next((i for i, f in enumerate(files) if f.get("image") == image), None)
    if k is None:
        return None
    t = int(files[k]["t_ns"])
    before = sum(1 for f in files[:k] if int(f["t_ns"]) == t)       # several images in the same second
    for i, msg in enumerate(fh.get_data_streamer(start_timestamp_ns=t, end_timestamp_ns=t + 1)):
        if i == before:
            img = msg.get_data(CompressedImage) if hasattr(msg, "get_data") else msg.data
            return bytes(img.data)
    return None


# ------------------------------------------------------------------ tables


_DROP = ("source", "topics", "record_json", "time_axis", "column_descriptions")


def _flat_lot(lot: Optional[dict]) -> dict:
    out: dict = {}

    def walk(o):
        for k, v in (o or {}).items():
            if isinstance(v, dict):
                walk(v)
            else:
                out.setdefault(k, v)
    walk(lot)
    return out


def _table(kind: str, fname: str, filters: dict) -> pd.DataFrame:
    metas, src = _metas()
    rows = []
    for m in metas:
        if m.get("kind") != kind:
            continue
        row = {k: v for k, v in m.items() if k not in _DROP and not isinstance(v, (dict, list))}
        row["attribution"] = (m.get("source") or {}).get("attribution") if isinstance(m.get("source"), dict) else None
        payload = _payload(m, fname)
        for k, v in _flat_lot(payload).items():
            row.setdefault(k, v)
        for k in BASE_KEYS:
            row.setdefault(k, None)
        row["read_from"] = src
        rows.append(row)
    rows = _filtered(rows, filters)
    if not rows:
        return pd.DataFrame()
    key = "lot" if kind == "lint_lot" else "row"
    rows.sort(key=lambda r: (r.get(key) is None, r.get(key) or 0))
    df = pd.DataFrame(rows)
    return df.where(df.notna(), None) if len(df) else df


def lint_lots(**filters) -> pd.DataFrame:
    """84 ginning test lots: meta keys (lot, trt, setup, gin_type, site, cultivar, rep, uniformity, length_in,
    neps, sfc_w, leaf, turnout_pct, ginrate_bph, moisture_before_gin_pct ...) + every original column of
    LengthUniformity.csv (None where the source has '.'). E.g. ``lint_lots(site="NM", gin_type="roller")``."""
    return _table("lint_lot", "lot.json", filters)


def plastic_runs(**filters) -> pd.DataFrame:
    """135 plastic-extraction rows: machine, machine_name, airflow, airflow_cfm, plastic, size, pct_removed,
    seed_cotton_lost_lb_bale (None in 120 rows) ... + the original CSV columns. E.g. ``plastic_runs(machine="GLCC")``."""
    return _table("plastic_run", "run.json", filters)


def videos() -> list[dict]:
    """Video records with ``video_path`` / ``poster_path`` (local files or None)."""
    out = []
    for r in list_records("video"):
        r["video_path"] = _local_file(r["sequence_name"], r.get("video") or "video.mp4")
        r["poster_path"] = _local_file(r["sequence_name"], r.get("poster") or "poster.jpg")
        out.append(r)
    return out


# ------------------------------------------------------------------ smoke CLI


def smoke(argv=None) -> int:
    t = time.time()
    recs = list_records()
    mode = recs[0]["read_from"] if recs else ("local" if is_offline() else "mosaico")
    by = {k: sum(r["kind"] == k for r in recs) for k in KINDS}
    print(f"[{mode}] records: {by}")
    cf = camera_frames()
    if len(cf):
        print(f"camera frames: {len(cf)} labelled, {int(cf['image'].notna().sum())} with image; by class "
              f"{cf['true_class'].value_counts().to_dict()}")
        ex = cf[cf["image"].notna()].head(1)
        if len(ex):
            r = ex.iloc[0]
            b = camera_frame_bytes(r["sequence_name"], r["image"])
            print(f"  e.g. {r['sequence_name']} {r['image']} {r['true_class']} (USDA model: {r['pred_class']}), "
                  f"{len(b) if b else 0} bytes")
    ll = lint_lots()
    if len(ll):
        print(f"lint lots: {len(ll)}; mean uniformity by gin_type "
              f"{ll.groupby('gin_type')['uniformity'].apply(lambda s: round(pd.to_numeric(s).mean(), 2)).to_dict()}")
    pr = plastic_runs()
    if len(pr):
        print(f"plastic runs: {len(pr)}; mean % removed by machine "
              f"{pr.groupby('machine')['pct_removed'].apply(lambda s: round(pd.to_numeric(s).mean(), 1)).to_dict()}; "
              f"seed_cotton_lost known in {int(pr['seed_cotton_lost_lb_bale'].notna().sum())}")
    for v in videos():
        print(f"video {v['sequence_name']}: {v.get('duration_s')} s {v.get('width')}x{v.get('height')} "
              f"{'local' if v['video_path'] else 'mosaico only'} - {str(v.get('scene'))[:70]}")
    if recs:
        g = get_record(recs[0]["sequence_name"])
        print(f"get_record({recs[0]['sequence_name']}): keys {sorted(g)[:12]}...")
    print(f"done in {time.time() - t:.1f}s", file=sys.stderr)
    return 0
