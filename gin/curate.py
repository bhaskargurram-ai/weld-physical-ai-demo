"""GinWorld curation (docs/GIN.md section 4): ``export/`` -> ``curated/``.

    python -m gin.curate [--input gin/data/export] [--out gin/data/curated] [--backend curator-next|lite]

Video items (the films and NRCS harvest clips)
  curator-next  real NVIDIA Cosmos Curator Next on the GPU pod (``curate.curator_next``): video-cut (5 s fixed
                stride) -> video-transcode -> video-caption (Curator's VLM) -> video-embed (Cosmos-Embed1).
                Curator's media_root is ``curated/curator/`` (its own Lance table + clips); the kept clips are
                linked into ``curated/clips/``. Optional stages that fail (or are skipped with --no-caption /
                --no-embed) fall back to gin template captions / lite embeddings and are listed in
                ``curated/curator_skipped_stages.json``. ``--configs-only`` writes the YAML recipes and stops.
  lite          CPU: 5 s clips cut and transcoded with ``curate.video`` (H.264), lite embeddings, template captions.
Image items (gin-stream camera frames): the lite image path for every backend (Curator handles video only):
  JPEG copy, quality metrics, lite embedding, template caption built only from sidecar facts.

GinSim session items (``kind: gin_session``, docs/GIN.md section 7) are video items like the films: real archival
footage paired with SIMULATED signals. Their template captions say so ("simulated sensor signals", "archival
footage") and name the simulated anomaly windows that overlap each clip; the manifest ``labels`` of their clips add
``synthetic_signals: true`` and ``events_in_clip``.

Filters reject only unusable items (unreadable, near-black, archive slates, blank white, extreme blur, too
short) - never black-and-white film or bright, low-contrast cotton for being what they are. Near-duplicates
are removed within one label (images: hand label; videos: one source video).

Outputs: ``manifest.jsonl`` (keys ``MANIFEST_KEYS``), ``clips/``, ``lance/``, ``dataset_card.md`` and, when a
Curator stage was skipped, ``curator_skipped_stages.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from curate.common import CLIP_DEFAULTS, ClipInput, defects_overlapping, discover_inputs
from curate.manifest import ClipRecord, dedup, write_lance
from gin import config
from gin.prompts import GIN_CURATOR_CAPTION_PROMPT, norm_class

log = logging.getLogger("gin.curate")

TEMPLATE_MODEL = "gin_template"
LITE_EMBED_NAME = "weldlite"          # curate.video.EMBED_NAME: the same CPU embedding, whatever the domain

# docs/GIN.md section 4, exactly these keys in this order.
MANIFEST_KEYS = ("clip_id", "media_type", "clip_uri", "sequence_name", "kind", "t0_s", "t1_s", "kept",
                 "reject_reason", "quality", "caption", "caption_model", "labels", "source")
SOURCE_KEYS = ("id", "title", "authors", "url", "doi", "license", "internal_only", "attribution")

# What the camera is (docs/GIN.md section 1, Zenodo 12104349 description) - used in image template captions.
CAMERA_DESC = {
    "usda_gin_camera": ("USDA-ARS plastic-detection camera mounted over the seed-cotton stream at a commercial "
                        "cotton gin (hand-labelled 640x480 frames, 2022-11 to 2023-12)"),
}
LABEL_TEXT = {
    "cotton": "Cotton (seed cotton, no plastic)",
    "plastic": "Plastic (plastic contamination in view)",
    "empty_tray": "Empty-Tray (no seed cotton on the tray)",
    "hand": "HIE (hand in view)",
}


@dataclass
class GinThresholds:
    """Only truly unusable items are rejected. Measured on the real data (2026-12-03): gin-camera Cotton
    frames have blur (Laplacian var, 320 px) 39-106, mean luma 157-201, glare 0-8 %; 1919 film scenes have
    blur 70-110 and luma ~90-120; the NARA archive slates ("RG 33-2", "END OF RECORDING") are static
    (motion < 0.1) with 84-91 % near-black pixels."""
    min_duration_s: float = 2.0
    min_blur: float = 4.0            # extreme blur only (no real gin item is near this)
    black_luma: float = 6.0          # near-black: mean luma below this ...
    black_dark_frac: float = 0.97    # ... or almost every pixel near-black
    slate_dark_frac: float = 0.8     # digital archive slate: mostly black AND ...
    slate_motion: float = 0.1        # ... perfectly static (film scenes have grain/jitter > 0.5)
    white_glare_frac: float = 0.95   # blank white frame (cotton frames peak at 8 %)
    dedup_cosine: float = 0.98


# ------------------------------------------------------------------ sidecar helpers
def gin_source(sidecar: dict[str, Any]) -> dict[str, Any]:
    """Source block for a row: the sidecar's ``source`` completed from the gin.config registry."""
    src = dict(sidecar.get("source") or {}) if isinstance(sidecar.get("source"), dict) else {}
    sid = src.get("id") or sidecar.get("source_id")
    reg = config.SOURCES.get(str(sid), {}) if sid else {}
    out: dict[str, Any] = {"id": sid or "unknown"}
    for k in SOURCE_KEYS[1:]:
        v = src.get(k, reg.get(k))
        if k == "attribution" and v is None and reg:
            v = config.attribution(str(sid))
        out[k] = v
    out["internal_only"] = bool(out.get("internal_only"))
    return out


def video_facts(inp: ClipInput) -> dict[str, Any]:
    """Title / year / colour / scene of a video item: sidecar first, else the gin.config VIDEO_FILES registry."""
    sc = inp.sidecar
    src = gin_source(sc)
    reg = {}
    for v in config.VIDEO_FILES.get(str(src["id"]), []):
        if v.get("seq") == inp.sequence_name:
            reg = v
    meta = inp.meta
    pick = lambda k: sc.get(k, meta.get(k, reg.get(k)))  # noqa: E731
    return {"title": src.get("title"), "year": pick("year"), "color": pick("color"), "scene": pick("scene"),
            "duration_s": pick("duration_s"), "license": src.get("license")}


def item_kind(inp: ClipInput) -> str:
    return str(inp.sidecar.get("kind") or ("camera_day" if inp.is_image else "video"))


def is_session(inp: ClipInput) -> bool:
    """A GinSim session item (SIMULATED signals + real archival footage)."""
    sc = inp.sidecar
    return str(sc.get("kind")) == "gin_session" or bool(sc.get("synthetic_signals"))


def session_events_in(inp: ClipInput, t0: float, t1: float) -> list[dict[str, Any]]:
    """Simulated anomaly windows of a session that overlap [t0, t1] (session seconds), compact."""
    evs = [e for e in (inp.sidecar.get("events") or []) if isinstance(e, dict)]
    return [{"type": e.get("type"), "t_start": e.get("t_start"), "t_end": e.get("t_end"),
             "severity": e.get("severity"), "synthetic": True} for e in defects_overlapping(evs, t0, t1)]


def item_labels(inp: ClipInput) -> dict[str, Any]:
    """Sidecar labels with the classes normalised to cotton|plastic|empty_tray|hand (raw spelling kept)."""
    raw = inp.sidecar.get("labels") if isinstance(inp.sidecar.get("labels"), dict) else {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in ("true_class", "usda_model_class"):
            n = norm_class(v)
            out[k] = n
            if v is not None and str(v) != str(n):
                out[f"{k}_raw"] = v
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------ template captions (facts only)
def template_caption(rec: ClipRecord) -> str:
    inp = rec.source
    src = gin_source(inp.sidecar)
    if inp.is_image:
        labels = item_labels(inp)
        cam = CAMERA_DESC.get(str(src["id"]), "camera frame")
        bits = [f"Gin-stream camera frame from the {cam}."]
        when = inp.sidecar.get("captured_at")
        if when:
            bits.append(f"Captured {when}.")
        lab = labels.get("true_class")
        bits.append(f"Hand label: {LABEL_TEXT.get(lab, lab)}." if lab else "No hand label.")
        q = rec.quality or {}
        if q.get("width") and q.get("height"):
            bits.append(f"Image {q['width']}x{q['height']} px.")
        bits.append(f"Source: {src.get('title')} ({src.get('license')}).")
        return " ".join(bits)
    if is_session(inp):
        return session_caption(rec)
    f = video_facts(inp)
    era = []
    if f["year"]:
        era.append(str(f["year"]))
    if f["color"] is not None:
        era.append("colour" if f["color"] else "black-and-white")
    head = f"Excerpt {rec.t0_s:.1f}-{rec.t1_s:.1f} s of \"{f['title'] or inp.sequence_name}\""
    head += f" ({', '.join(era)} footage)." if era else "."
    if f["scene"]:
        head += f" Archive description of the whole video (not of this excerpt): {f['scene']}"
    return head + " This excerpt has no individual description (template caption)."


def session_caption(rec: ClipRecord) -> str:
    """Template caption of a GinSim session clip: archival footage + simulated sensor signals, overlapping windows."""
    inp = rec.source
    sc = inp.sidecar
    vsrc = sc.get("video_source") if isinstance(sc.get("video_source"), dict) else {}
    era = [str(sc["year"])] if sc.get("year") else []
    if sc.get("color") is not None:
        era.append("colour" if sc["color"] else "black-and-white")
    vt0 = sc.get("video_t0_s")
    where = (f" ({vt0 + rec.t0_s:.1f}-{vt0 + rec.t1_s:.1f} s of the film)"
             if isinstance(vt0, (int, float)) else "")
    head = (f"Excerpt {rec.t0_s:.1f}-{rec.t1_s:.1f} s of GinSim session {inp.sequence_name}: archival footage"
            f"{' (' + ', '.join(era) + ')' if era else ''} from \"{vsrc.get('title') or sc.get('video_seq')}\"{where}, "
            "shown with simulated sensor signals (GinSim, for illustration; the footage was not recorded with these "
            "signals).")
    if sc.get("scene"):
        head += f" The footage window shows: {sc['scene']}."
    evs = session_events_in(inp, rec.t0_s, rec.t1_s)
    if evs:
        head += " Simulated anomaly windows overlapping this clip: " + "; ".join(
            f"{e['type']} {e['t_start']:.1f}-{e['t_end']:.1f} s ({e['severity']})" for e in evs) + "."
    else:
        head += " No simulated anomaly window overlaps this clip."
    return head + " (template caption)"


# ------------------------------------------------------------------ filters / dedup
def gin_filters(records: list[ClipRecord], th: GinThresholds) -> None:
    """Set kept/reject_reason (first failing rule wins). Bright, low-contrast and B/W items pass."""
    for r in records:
        if not r.kept:
            continue
        q = r.quality or {}
        reason = None
        if q.get("error"):
            reason = "unreadable"
        elif not r.source.is_image and (r.end_s - r.start_s) < th.min_duration_s:
            reason = "too_short"
        elif q.get("mean_luma") is not None and (q["mean_luma"] < th.black_luma
                                                 or (q.get("dark_frac") or 0) > th.black_dark_frac):
            reason = "near_black"
        elif (q.get("motion") is not None and q["motion"] < th.slate_motion
              and (q.get("dark_frac") or 0) > th.slate_dark_frac):
            reason = "archive_slate"
        elif (q.get("glare_frac") or 0) > th.white_glare_frac:
            reason = "blank_white"
        elif q.get("blur") is not None and q["blur"] < th.min_blur:
            reason = "extreme_blur"
        if reason:
            r.kept, r.reject_reason = False, reason


def dedup_group(r: ClipRecord) -> tuple:
    if r.source.is_image:
        return ("image", gin_source(r.source.sidecar)["id"], item_labels(r.source).get("true_class"))
    return ("video", r.source.sequence_name)


def gin_dedup(records: list[ClipRecord], cosine: float) -> int:
    """Near-duplicate removal within each label group (reuses ``curate.manifest.dedup`` per group)."""
    groups: dict[tuple, list[ClipRecord]] = defaultdict(list)
    for r in records:
        groups[dedup_group(r)].append(r)
    return sum(dedup(g, cosine) for g in groups.values())


# ------------------------------------------------------------------ outputs
def manifest_row(r: ClipRecord) -> dict[str, Any]:
    q = r.quality or {}
    row = {
        "clip_id": r.clip_id,
        "media_type": r.source.media_type,
        "clip_uri": r.clip_uri,
        "sequence_name": r.source.sequence_name,
        "kind": item_kind(r.source),
        "t0_s": r.t0_s,
        "t1_s": r.t1_s,
        "kept": bool(r.kept),
        "reject_reason": r.reject_reason,
        "quality": {k: (v.item() if hasattr(v, "item") else v) for k, v in q.items()},
        "caption": r.caption,
        "caption_model": r.caption_model,
        "labels": item_labels(r.source),
        "source": gin_source(r.source.sidecar),
    }
    if is_session(r.source):
        row["labels"] = {**row["labels"], "synthetic_signals": True,
                         "events_in_clip": session_events_in(r.source, r.t0_s, r.t1_s)}
    assert tuple(row) == MANIFEST_KEYS
    return row


def write_manifest(records: list[ClipRecord], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "manifest.jsonl"
    with path.open("w") as f:
        for r in sorted(records, key=lambda x: (x.source.media_type, x.source.sequence_name, x.t0_s, x.clip_id)):
            f.write(json.dumps(manifest_row(r), ensure_ascii=False, default=str) + "\n")
    log.info("wrote %s (%d rows)", path, len(records))
    return path


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    p = p / "manifest.jsonl" if p.is_dir() else p
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def write_card(rows: list[dict], out: Path, backend: str, skipped: dict[str, str] | None = None,
               input_dir: str | Path | None = None) -> Path:
    """dataset_card.md: sources, licences, internal-only flags, counts, filters."""
    kept = [r for r in rows if r["kept"]]
    by_src: dict[str, dict] = {}
    for r in rows:
        s = r["source"]
        d = by_src.setdefault(s["id"], {"src": s, "total": 0, "kept": 0, "media": Counter()})
        d["total"] += 1
        d["kept"] += bool(r["kept"])
        d["media"][r["media_type"]] += 1
    internal = sorted({r["source"]["id"] for r in kept if r["source"].get("internal_only")})
    rej = Counter(r["reject_reason"] for r in rows if not r["kept"])
    labels = Counter((r.get("labels") or {}).get("true_class") for r in kept if r["media_type"] == "image")
    seqs = Counter(r["sequence_name"] for r in kept if r["media_type"] == "video")
    caps = Counter(r["caption_model"] for r in rows)
    vid_s = sum((r["t1_s"] or 0) - (r["t0_s"] or 0) for r in kept if r["media_type"] == "video")
    L = ["# GinWorld curated dataset", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `python -m gin.curate --backend {backend}`"
         + (f" from `{input_dir}`" if input_dir else "") + ".", ""]
    if internal:
        L += [f"> **INTERNAL USE ONLY.** Contains material licensed CC BY-NC-ND ({', '.join(internal)}). "
              "Drop every row whose `source.internal_only` is true before any external or commercial use.", ""]
    n_sim = sum(1 for r in rows if r.get("kind") == "gin_session")
    if n_sim:
        L += [f"> **SIMULATED SIGNALS.** {n_sim} rows (`kind: gin_session`, source `ginsim`) are real archival footage "
              "paired with GinSim sensor streams generated by this repository for illustration "
              "(docs/GIN.md section 7). The footage was not recorded with those signals; their anomaly windows "
              "(`labels.events_in_clip`) are simulated ground truth.", ""]
    L += [("All other items are real public data; nothing else is simulated." if n_sim else
           "All items are real public data; nothing is simulated.") + " Captions marked `" + TEMPLATE_MODEL + "` are "
          "built only from source facts (source, capture time, hand label, what the camera is / the archive's "
          "description of the whole video); other caption models are Cosmos Curator's VLM.", "",
          "## Sources", "", "| source | licence | internal only | kept / total | attribution |", "|---|---|---|---|---|"]
    for sid, d in sorted(by_src.items()):
        s = d["src"]
        L.append(f"| `{sid}` {s.get('title') or ''} | {s.get('license')} | {'yes' if s.get('internal_only') else 'no'} | "
                 f"{d['kept']} / {d['total']} | {s.get('attribution') or ''} |")
    L += ["", "## Counts", "",
          f"- items: {len(kept)} kept of {len(rows)} "
          f"({sum(r['media_type'] == 'video' for r in kept)} video clips, {vid_s / 60:.1f} min; "
          f"{sum(r['media_type'] == 'image' for r in kept)} camera frames)",
          f"- camera frames kept by hand label: {dict(sorted((str(k), v) for k, v in labels.items())) or '{}'}",
          f"- video clips kept per video: {dict(sorted(seqs.items())) or '{}'}",
          f"- rejected by reason: {dict(sorted(rej.items())) or '{}'}",
          f"- caption models: {dict(sorted((str(k), v) for k, v in caps.items()))}"]
    if skipped:
        L += ["", "## Cosmos Curator stages skipped", "",
              "These optional stages did not run; their output was replaced by gin template captions / lite "
              "embeddings (details in `curator_skipped_stages.json`):", ""]
        L += [f"- `{k}`: {str(v).strip().splitlines()[-1][:200] if str(v).strip() else ''}" for k, v in skipped.items()]
    th = GinThresholds()
    L += ["", "## Filters", "",
          "Only unusable items are rejected: `unreadable` (decode error), `too_short` (< "
          f"{th.min_duration_s:g} s), `near_black` (mean luma < {th.black_luma:g} or > {th.black_dark_frac:.0%} "
          f"near-black pixels), `archive_slate` (static, > {th.slate_dark_frac:.0%} black: digital archive slates), "
          f"`blank_white` (> {th.white_glare_frac:.0%} saturated pixels), `extreme_blur` (Laplacian variance < "
          f"{th.min_blur:g}). Black-and-white film and bright, low-contrast cotton frames are kept. "
          f"`near_duplicate`: cosine >= {th.dedup_cosine} on mean-centred embeddings, only within one hand label "
          "(frames) or one source video (clips).", "",
          "## Files", "", "- `manifest.jsonl`: one row per item: " + ", ".join(f"`{k}`" for k in MANIFEST_KEYS),
          "- `clips/`: `<clip_id>.mp4` (H.264) / `<clip_id>.jpg`", "- `lance/`: one row per item with embeddings",
          "- `curator/`: Cosmos Curator Next media_root (curator-next backend only)", ""]
    path = out / "dataset_card.md"
    path.write_text("\n".join(L))
    return path


def finish(records: list[ClipRecord], out: Path, probes: dict, backend: str, th: GinThresholds,
           do_dedup: bool = True, skipped: dict[str, str] | None = None, input_dir=None) -> list[dict]:
    for r in records:
        if not r.caption:
            r.caption, r.caption_model = template_caption(r), TEMPLATE_MODEL
    gin_filters(records, th)
    if do_dedup:
        n = gin_dedup(records, th.dedup_cosine)
        log.info("near-duplicate removal (per label) dropped %d items", n)
    write_lance(records, out / "lance", probes)
    write_manifest(records, out)
    skipped_path = out / "curator_skipped_stages.json"
    if skipped:
        skipped_path.write_text(json.dumps(skipped, indent=2))
    elif skipped_path.exists():
        skipped_path.unlink()
    rows = read_manifest(out)
    write_card(rows, out, backend, skipped, input_dir)
    return rows


# ------------------------------------------------------------------ lite
def _rel(out: Path, p: Path) -> str:
    return p.resolve().relative_to(out.resolve()).as_posix()


def cut_video(inp: ClipInput, out: Path, clip_s: float, stride_s: float, min_s: float) -> list[tuple[ClipRecord, Any]]:
    """Cut one export video into fixed-stride clips under ``out/clips`` (curate.video primitives)."""
    from curate.video import EMBED_NAME, analyze, embed, plan_spans, probe, transcode

    clips_dir = out / "clips"
    try:
        pr = probe(inp.video)
    except Exception as exc:  # noqa: BLE001
        r = ClipRecord(clip_id=inp.clip_id, clip_uri="", source=inp, start_s=0.0, end_s=0.0, quality={"error": str(exc)})
        return [(r, None)]
    spans = plan_spans(pr.duration_s, clip_s, stride_s, min_s)
    if not spans:
        r = ClipRecord(clip_id=inp.clip_id, clip_uri="", source=inp, start_s=0.0, end_s=pr.duration_s,
                       quality={"duration_s": round(pr.duration_s, 3)})
        r.kept, r.reject_reason = False, "too_short"
        return [(r, pr)]
    res = []
    for k, (a, b) in enumerate(spans):
        cid = inp.clip_id if len(spans) == 1 else f"{inp.clip_id}_{k:03d}"
        dst = clips_dir / f"{cid}.mp4"
        rec = ClipRecord(clip_id=cid, clip_uri=f"clips/{cid}.mp4", source=inp, start_s=a, end_s=b)
        try:
            whole = len(spans) == 1 and a == 0.0
            transcode(inp.video, dst, None if whole else a, None if whole else b - a)
            cpr = probe(dst)
            q, visual = analyze(dst)
            q.pop("arc_on_frac", None)          # welding metric, meaningless here
            q.update({"duration_s": round(cpr.duration_s, 3), "width": cpr.width, "height": cpr.height,
                      "fps": round(cpr.fps, 3)})
            rec.quality = q
            rec.embedding, rec.embedding_name = embed(visual, None), EMBED_NAME
            res.append((rec, cpr))
        except Exception as exc:  # noqa: BLE001
            log.warning("clip %s failed: %s", cid, exc)
            rec.quality = {"error": str(exc)}
            res.append((rec, None))
    return res


def image_items(images: list[ClipInput], out: Path) -> tuple[list[ClipRecord], dict]:
    """Lite image path (``curate.lite.process_images``): clips/<clip_id>.jpg, quality, embedding."""
    from curate.lite import process_images

    recs, probes = process_images(images, out / "clips")
    for r in recs:
        r.clip_uri = f"clips/{r.clip_id}.jpg"
        for k in ("motion", "arc_on_frac", "duration_s", "fps"):
            r.quality.pop(k, None)
    return recs, probes


def _split(input_dir) -> tuple[list[ClipInput], list[ClipInput]]:
    inputs = discover_inputs(input_dir)
    if not inputs:
        raise SystemExit(f"no export items (*.mp4 + sidecars or photo sidecars) in {input_dir}")
    return [i for i in inputs if not i.is_image], [i for i in inputs if i.is_image]


def _fresh_clips(out: Path) -> None:
    d = out / "clips"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)


def run_lite(input_dir, out_dir, *, clip_s: float = CLIP_DEFAULTS["clip_s"], stride_s: float | None = None,
             min_s: float = CLIP_DEFAULTS["min_s"], workers: int = 4, th: GinThresholds | None = None,
             do_dedup: bool = True) -> list[dict]:
    out = Path(out_dir)
    th = th or GinThresholds()
    videos, images = _split(input_dir)
    log.info("lite: %d videos + %d camera frames from %s", len(videos), len(images), input_dir)
    _fresh_clips(out)
    records, probes = [], {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(lambda v: cut_video(v, out, clip_s, stride_s or clip_s, min_s), videos):
            for rec, pr in res:
                records.append(rec)
                if pr is not None:
                    probes[rec.clip_id] = pr
    img_recs, img_probes = image_items(images, out)
    records += img_recs
    probes.update(img_probes)
    return finish(records, out, probes, "lite", th, do_dedup, None, input_dir)


# ------------------------------------------------------------------ curator-next
def gin_s3_settings() -> dict[str, str]:
    """``curate.curator_next.s3_settings`` with gin defaults for the bucket prefix and profile name."""
    from curate.curator_next import s3_settings

    s3 = s3_settings()
    if not os.environ.get("S3_PREFIX"):
        s3["prefix"] = "ginworld"
    if not os.environ.get("CURATOR_S3_PROFILE"):
        s3["profile"] = "ginworld"
    return s3


def build_gin_configs(videos: list[ClipInput], out: Path, *, captioner: str = "qwen3_8_27b_fp8",
                      embed_variant: str = "336p", clip_s: float = CLIP_DEFAULTS["clip_s"],
                      stride_s: float | None = None, min_s: float = CLIP_DEFAULTS["min_s"],
                      skip_caption: bool = False, skip_embed: bool = False) -> tuple[dict, list[Path], dict]:
    """Curator Next recipe configs for the video items -> (configs, yaml paths, s3 settings)."""
    from curate import curator_next as cn

    s3 = gin_s3_settings()
    uris = [cn.s3_uri_for(i, s3) for i in videos]
    root = (out / "curator").resolve()
    cfgs = cn.build_configs(media_root=str(root), input_uris=uris, clip_s=clip_s, stride_s=stride_s or clip_s,
                            min_s=min_s, captioner=captioner, embed_variant=embed_variant,
                            storage_profile=s3["profile"], caption_prompt=GIN_CURATOR_CAPTION_PROMPT,
                            whole_session=False, skip_caption=skip_caption, skip_embed=skip_embed)
    cdir = out / "configs"
    paths = cn.write_configs(cfgs, cdir)
    for p in paths:
        p.write_text(p.read_text().replace("WeldWorld Curator Next recipe config",
                                           "GinWorld Curator Next recipe config (gin.curate via curate.curator_next)"))
    (cdir / "weld_caption_prompt.txt").unlink(missing_ok=True)
    (cdir / "gin_caption_prompt.txt").write_text(GIN_CURATOR_CAPTION_PROMPT + "\n")
    (cdir / "inputs.json").write_text(json.dumps(
        [{"clip_id": i.clip_id, "video": str(i.video.resolve()), "s3_uri": u} for i, u in zip(videos, uris)], indent=2))
    return cfgs, paths, s3


def run_curator_next(input_dir, out_dir, *, captioner: str = "qwen3_8_27b_fp8", embed_variant: str = "336p",
                     clip_s: float = CLIP_DEFAULTS["clip_s"], stride_s: float | None = None,
                     min_s: float = CLIP_DEFAULTS["min_s"], configs_only: bool = False, skip_upload: bool = False,
                     skip_caption: bool = False, skip_embed: bool = False, th: GinThresholds | None = None,
                     do_dedup: bool = True) -> list[dict] | None:
    from curate import curator_next as cn
    from curate.video import EMBED_NAME, analyze, embed

    out = Path(out_dir).resolve()
    th = th or GinThresholds()
    videos, images = _split(input_dir)
    if not videos:
        raise SystemExit(f"no video items in {input_dir} for Curator ({len(images)} camera frames: use --backend lite)")
    log.info("curator-next: %d videos -> Cosmos Curator, %d camera frames -> lite image path", len(videos), len(images))
    cfgs, paths, s3 = build_gin_configs(videos, out, captioner=captioner, embed_variant=embed_variant, clip_s=clip_s,
                                        stride_s=stride_s, min_s=min_s, skip_caption=skip_caption, skip_embed=skip_embed)
    log.info("wrote %d Curator Next configs to %s: %s", len(paths), out / "configs", ", ".join(cfgs))
    if configs_only:
        return None

    home = os.environ.get("CURATOR_HOME")
    if not home or not Path(home).is_dir():
        raise SystemExit("CURATOR_HOME must point at a cosmos-curator checkout with `pixi install` done "
                         "(configs were written; run them manually or use --backend lite)")
    root = out / "curator"
    if (root / "lance").exists() and not (root / "staging").exists():
        raise SystemExit(f"{root}/lance exists but was not written by Curator; Curator Next appends to "
                         "<media_root>/lance - remove it or use a fresh --out directory.")
    skipped: dict[str, str] = {}
    if skip_caption:
        skipped["03-video-caption"] = "skipped by --no-caption"
    if skip_embed:
        skipped["04-video-embed"] = "skipped by --no-embed"
    profile_file = cn.write_aws_profile(s3)
    if not skip_upload:
        cn.upload_inputs(videos, s3, Path(home))
    if captioner in cn.CAPTION_VARIANTS_COSMOS3:
        cn.stage_sessions(videos, root)
    cn.patch_remote_code()
    for p in paths:
        try:
            res = cn.run_stage(p, Path(home), profile_file)
        except RuntimeError as exc:
            if p.stem not in cn.OPTIONAL_STAGES:
                raise
            skipped[p.stem] = str(exc)[-1500:]
            log.warning("Curator stage %s failed - continuing without it (gin template captions / lite "
                        "embeddings fill in):\n%s", p.stem, str(exc)[-800:])
            res = {"ok": False, "skipped": True, "error": str(exc)[-4000:]}
        (out / "configs" / f"{p.stem}.result.json").write_text(json.dumps(res, indent=2, default=str))

    records = cn.read_back(root, videos, captioner)
    _fresh_clips(out)
    probes: dict[str, Any] = {}
    no_cap = 0
    for r in records:
        src = Path(r.clip_uri)
        src = src if src.is_absolute() else Path.cwd() / src
        dst = out / "clips" / f"{r.clip_id}.mp4"
        if src.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            r.clip_uri = _rel(out, dst)
            try:
                q, visual = analyze(dst)
                q.pop("arc_on_frac", None)
                r.quality = {**q, "duration_s": round(r.end_s - r.start_s, 3)}
                if r.embedding is None:
                    r.embedding, r.embedding_name = embed(visual, None), EMBED_NAME
            except Exception as exc:  # noqa: BLE001
                r.quality = {"error": str(exc)}
        else:
            r.quality = {"error": f"Curator clip not found: {r.clip_uri}"}
        if not r.caption:
            no_cap += 1
    if no_cap:
        log.warning("%d Curator clips have no Curator caption -> gin template captions", no_cap)
    img_recs, img_probes = image_items(images, out)
    probes.update(img_probes)
    rows = finish(records + img_recs, out, probes, "curator-next", th, do_dedup, skipped, input_dir)
    if skipped:
        log.warning("Cosmos Curator ran with %d stage(s) skipped: %s", len(skipped), ", ".join(skipped))
    return rows


# ------------------------------------------------------------------ CLI
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m gin.curate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(config.export_dir()), help="gin.mosaico export dir")
    ap.add_argument("--out", default=str(config.curated_dir()))
    ap.add_argument("--backend", choices=("curator-next", "lite"), default="curator-next")
    ap.add_argument("--clip-seconds", type=float, default=CLIP_DEFAULTS["clip_s"])
    ap.add_argument("--stride-seconds", type=float, default=None, help="default = clip seconds")
    ap.add_argument("--min-seconds", type=float, default=CLIP_DEFAULTS["min_s"])
    ap.add_argument("--captioner", default="qwen3_8_27b_fp8",
                    help="curator-next: qwen3_8_27b_fp8|qwen3_8_27b (video-caption) or cosmos3_nano|cosmos3_super "
                         "(multimodal-caption with the gin caption prompt)")
    ap.add_argument("--embed-variant", default="336p")
    ap.add_argument("--configs-only", action="store_true", help="curator-next: only write the YAML recipes")
    ap.add_argument("--skip-upload", action="store_true", help="curator-next: inputs already in S3/MinIO")
    ap.add_argument("--no-caption", action="store_true", help="curator-next: skip Curator captioning")
    ap.add_argument("--no-embed", action="store_true", help="curator-next: skip Cosmos-Embed1")
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-blur", type=float, default=GinThresholds.min_blur)
    ap.add_argument("--dedup-cosine", type=float, default=GinThresholds.dedup_cosine)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    th = GinThresholds(min_duration_s=a.min_seconds, min_blur=a.min_blur, dedup_cosine=a.dedup_cosine)
    t0 = time.time()
    if a.backend == "lite":
        rows = run_lite(a.input, a.out, clip_s=a.clip_seconds, stride_s=a.stride_seconds, min_s=a.min_seconds,
                        workers=a.workers, th=th, do_dedup=not a.no_dedup)
    else:
        rows = run_curator_next(a.input, a.out, captioner=a.captioner, embed_variant=a.embed_variant,
                                clip_s=a.clip_seconds, stride_s=a.stride_seconds, min_s=a.min_seconds,
                                configs_only=a.configs_only, skip_upload=a.skip_upload, skip_caption=a.no_caption,
                                skip_embed=a.no_embed, th=th, do_dedup=not a.no_dedup)
        if rows is None:
            print(f"configs written to {Path(a.out) / 'configs'}")
            return 0
    kept = [r for r in rows if r["kept"]]
    rej = Counter(r["reject_reason"] for r in rows if not r["kept"])
    print(f"[{a.backend}] kept {len(kept)}/{len(rows)} items "
          f"({sum(r['media_type'] == 'video' for r in kept)} clips, {sum(r['media_type'] == 'image' for r in kept)} "
          f"frames); rejected: {dict(rej) or '{}'}; captions: {dict(Counter(r['caption_model'] for r in rows))}; "
          f"{time.time() - t0:.1f}s")
    print(f"manifest: {Path(a.out) / 'manifest.jsonl'}\ncard: {Path(a.out) / 'dataset_card.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
