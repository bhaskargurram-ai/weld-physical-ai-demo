"""Export GinWorld records for curation (docs/GIN.md section 3; input contract of ``curate/common.py``).

    python -m gin.mosaico export [--max-images 400] [--out gin/data/export]

- video items: ``export/<clip_id>.mp4`` + ``<clip_id>.json``, one per video record (the whole video; curation cuts it).
- session items (GinSim, docs/GIN.md section 7): ``export/<SIM seq>.mp4`` + sidecar, one per gin_session: the real
  archival excerpt, with ``synthetic_signals: true``, ``signal_stats`` (SIMULATED) and ``events`` (the ground-truth
  anomaly windows, ``t_start``/``t_end`` in session seconds), like the weld sidecars carry defects.
- image items: photo-only sidecars ``export/<clip_id>.json`` (``media_type: "image"``, ``photos: ["photos/<seq>/<file>"]``),
  one per selected camera frame: class-balanced over the hand labels, up to ``--max-images`` across all days.

Media come from generated/ (hard links, copy across devices); when a record is only in Mosaico, videos are rebuilt
from the /video/frame JPEGs (decimated rate, said in ``video_source``) and frames from /gin/camera/frame.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

from gin.config import SOURCES, attribution, export_dir
from gin.fetch import class_balanced
from gin.mosaico.ingest import link_or_copy
from gin.mosaico.query import (camera_frame_bytes, camera_frames, get_session, is_offline, list_records, sessions,
                               videos)

SIDECAR_KEYS = ("clip_id", "sequence_name", "kind", "media_type", "t0_s", "t1_s", "source", "labels")


def source_of(source_id: str) -> dict:
    s = SOURCES[source_id]
    return {"id": source_id, "title": s["title"], "authors": s["authors"], "url": s["url"], "doi": s.get("doi"),
            "license": s["license"], "internal_only": bool(s["internal_only"]), "attribution": attribution(source_id)}


def _clear_previous(out: Path) -> None:
    for pat in ("*.json", "*.mp4", "clips.jsonl", "photos/*/*", "posters/*"):
        for f in out.glob(pat):
            if f.is_file():
                f.unlink()


def _rebuild_video_from_mosaico(seq: str, dst: Path) -> Optional[float]:
    """mp4 from the /video/frame JPEGs (online, no local record). Returns its fps or None."""
    import cv2
    import numpy as np
    from mosaicolabs import CompressedImage
    from mosaico_io.export import _Enc
    from gin.mosaico.ontology import TOPIC_VIDEO_FRAME
    from gin.mosaico.query import _client
    th = _client().topic_handler(seq, TOPIC_VIDEO_FRAME)
    if th is None:
        return None
    fps = float(th.user_metadata.get("fps") or 2.0)
    enc = None
    for msg in th.get_data_streamer():
        img = msg.get_data(CompressedImage) if hasattr(msg, "get_data") else msg.data
        arr = cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            continue
        if enc is None:
            enc = _Enc(dst, fps, arr.shape[1], arr.shape[0])
        enc.write(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    if enc is None:
        return None
    enc.close()
    return fps


def export_videos(out: Path) -> list[dict]:
    res = []
    for v in videos():
        seq = v["sequence_name"]
        cid = seq
        dst = out / f"{cid}.mp4"
        if v.get("video_path"):
            link_or_copy(Path(v["video_path"]), dst)
            vsrc, fps = "generated/video.mp4", v.get("fps")
        elif not is_offline():
            fps = _rebuild_video_from_mosaico(seq, dst)
            vsrc = "mosaico:/video/frame (decimated)"
            if fps is None:
                print(f"  ! {seq}: no video in generated/ or Mosaico, skipped", file=sys.stderr)
                continue
        else:
            print(f"  ! {seq}: video.mp4 missing in generated/, skipped", file=sys.stderr)
            continue
        poster = None
        if v.get("poster_path"):
            poster = f"posters/{cid}.jpg"
            link_or_copy(Path(v["poster_path"]), out / poster)
        sc = {"clip_id": cid, "sequence_name": seq, "kind": "video", "media_type": "video",
              "t0_s": 0.0, "t1_s": v.get("duration_s"), "source": source_of(v["source_id"]), "labels": {},
              "scene": v.get("scene"), "title": v.get("title"), "video": f"{cid}.mp4", "poster": poster,
              "fps": fps, "width": v.get("width"), "height": v.get("height"), "duration_s": v.get("duration_s"),
              "year": v.get("year"), "color": v.get("color"), "date": v.get("date"),
              "internal_only": bool(SOURCES[v["source_id"]]["internal_only"]), "video_source": vsrc,
              "read_from": v.get("read_from")}
        (out / f"{cid}.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False))
        res.append(sc)
        print(f"  {cid:<22} video {v.get('duration_s')} s  {SOURCES[v['source_id']]['license']}")
    return res


SESSION_EVENT_KEYS = ("type", "t_start", "t_end", "severity", "signals", "note", "peak", "camera_frame")


def session_sidecar(g: dict, cid: str, poster: Optional[str]) -> dict:
    """Export sidecar of one GinSim session (``g`` = ``get_session`` row)."""
    m = g["meta"]
    src = source_of("ginsim")
    src["internal_only"] = bool(m.get("internal_only"))          # inherited from the archival footage licence
    src["synthetic"] = True
    vsrc = source_of(m["video_source_id"]) if m.get("video_source_id") in SOURCES else m.get("video_source")
    events = [{k: e.get(k) for k in SESSION_EVENT_KEYS if e.get(k) is not None} | {"synthetic": True}
              for e in g["events"]]
    stats = m.get("signal_stats")
    if not stats and len(g["signals"]):
        df = g["signals"]
        stats = {c: {"mean": round(float(df[c].mean()), 3), "std": round(float(df[c].std()), 3),
                     "min": round(float(df[c].min()), 3), "max": round(float(df[c].max()), 3)}
                 for c in df.columns if c not in ("t_ns", "t_s")}
    return {"clip_id": cid, "sequence_name": g["sequence_name"], "kind": "gin_session", "media_type": "video",
            "t0_s": 0.0, "t1_s": m.get("duration_s"), "source": src,
            "labels": {"anomaly_types": list(m.get("anomaly_types") or []), "synthetic_signals": True},
            "synthetic": True, "synthetic_signals": True, "signal_stats": stats, "events": events,
            "scene": m.get("footage_shows"), "title": m.get("title"), "scenario": m.get("scenario"),
            "video": f"{cid}.mp4", "poster": poster, "fps": m.get("fps"), "width": m.get("width"),
            "height": m.get("height"), "duration_s": m.get("duration_s"), "year": m.get("year"), "color": m.get("color"),
            "video_seq": m.get("video_seq"), "video_t0_s": m.get("video_t0_s"), "video_t1_s": m.get("video_t1_s"),
            "video_source": vsrc, "video_note": m.get("video_note"), "footage_window": m.get("footage_window"),
            "footage_step": m.get("footage_step"), "internal_only": bool(m.get("internal_only")),
            "read_from": g.get("read_from")}


def export_sessions(out: Path) -> list[dict]:
    """One video item per GinSim session (real archival excerpt + SIMULATED signal stats and anomaly windows)."""
    res = []
    for r in sessions():
        seq = r["sequence_name"]
        try:
            g = get_session(seq)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {seq}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        cid = seq
        dst = out / f"{cid}.mp4"
        if g.get("video_path"):
            link_or_copy(Path(g["video_path"]), dst)
        elif not is_offline() and _rebuild_video_from_mosaico(seq, dst) is not None:
            pass
        else:
            print(f"  ! {seq}: session video.mp4 missing, skipped", file=sys.stderr)
            continue
        poster = None
        if g.get("poster_path"):
            poster = f"posters/{cid}.jpg"
            link_or_copy(Path(g["poster_path"]), out / poster)
        sc = session_sidecar(g, cid, poster)
        (out / f"{cid}.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False, default=str))
        res.append(sc)
        print(f"  {cid:<24} session {sc['duration_s']} s  SIMULATED signals, {len(sc['events'])} anomaly windows "
              f"({', '.join(sc['labels']['anomaly_types'])}); footage {sc['video_seq']} {sc['video_t0_s']} s")
    return res


def _clip_id(seq: str, row: dict, used: set[str]) -> str:
    hhmmss = str(row.get("captured_at") or "")[11:19].replace(":", "")
    base = f"{seq}_{hhmmss or row['image_name']}"
    cid, k = base, 1
    while cid in used:
        k += 1
        cid = f"{base}_{k}"
    used.add(cid)
    return cid


def export_images(out: Path, max_images: int = 400) -> list[dict]:
    df = camera_frames(has_image=True) if is_offline() else camera_frames()
    if not is_offline() and len(df):
        df = df[df["image"].notna()]       # online: image in Mosaico (bytes) even when not local
    if df.empty or max_images <= 0:
        return []
    df = df.drop_duplicates(["sequence_name", "image"])
    rows = class_balanced(df.to_dict("records"), max_images, class_key="true_class", order_key="captured_at")
    src = source_of("usda_gin_camera")
    used: set[str] = set()
    res = []
    for r in sorted(rows, key=lambda r: (r["t_ns"], r["image_name"])):
        seq = r["sequence_name"]
        name = Path(r["image"]).name
        rel = f"photos/{seq}/{Path(r['image']).parent.name}_{name}"
        dst = out / rel
        if r.get("image_path"):
            link_or_copy(Path(r["image_path"]), dst)
        else:
            b = camera_frame_bytes(seq, r["image"])
            if not b:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b)
        cid = _clip_id(seq, r, used)
        sc = {"clip_id": cid, "sequence_name": seq, "kind": "camera_day", "media_type": "image",
              "t0_s": 0.0, "t1_s": 0.0, "source": src,
              "labels": {"true_class": r["true_class"], "usda_model_class": r.get("pred_class"),
                         "usda_models": {"pred_class": r.get("pred_class"), "empty_class": r.get("empty_class"),
                                         "vit4_class": r.get("vit4_class"), "vit2_class": r.get("vit2_class")},
                         "used_in_usda_training": r.get("used_in_classifier")},
              "captured_at": r.get("captured_at"), "captured_at_tz": "not stated in the source (gin-local clock)",
              "photos": [rel], "video": None, "image_name": r["image_name"], "t_ns": int(r["t_ns"]),
              "internal_only": False}
        (out / f"{cid}.json").write_text(json.dumps(sc, indent=2, ensure_ascii=False, default=str))
        res.append(sc)
    return res


def export(out_dir: Optional[str | Path] = None, max_images: int = 400, clear: bool = True) -> list[dict]:
    out = Path(out_dir or export_dir())
    out.mkdir(parents=True, exist_ok=True)
    if clear:
        _clear_previous(out)      # stale items of an earlier export must not reach curation
    res = export_videos(out) + export_sessions(out) + export_images(out, max_images)
    with open(out / "clips.jsonl", "w") as f:
        for s in res:
            f.write(json.dumps({k: s.get(k) for k in (*SIDECAR_KEYS, "video", "photos")}, default=str) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gin.mosaico export", description="generated/ (or Mosaico) -> export/")
    ap.add_argument("--out", default=None, help="default <GIN_DATA_DIR>/export")
    ap.add_argument("--max-images", type=int, default=400, help="class-balanced camera frames (default 400)")
    a = ap.parse_args(argv)
    t = time.time()
    res = export(a.out, a.max_images)
    n_vid = sum(r["media_type"] == "video" and r["kind"] == "video" for r in res)
    n_ses = sum(r["kind"] == "gin_session" for r in res)
    imgs = [r for r in res if r["media_type"] == "image"]
    by = {}
    for r in imgs:
        by[r["labels"]["true_class"]] = by.get(r["labels"]["true_class"], 0) + 1
    print(f"done: {n_vid} video items, {n_ses} GinSim session items (simulated signals), {len(imgs)} image items {by} -> {a.out or export_dir()} "
          f"[{'offline' if is_offline() else 'mosaicod'}] in {time.time() - t:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
