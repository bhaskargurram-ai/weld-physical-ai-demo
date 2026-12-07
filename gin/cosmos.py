"""GinWorld Cosmos 3 warm-cache (docs/GIN.md section 5).

    python -m gin.cosmos warm [--curated DIR] [--limit-images N] [--limit-clips N] [--limit-explain N] [--preset live]
                              [--no-classify] [--no-describe] [--no-explain] [--no-generate] [--no-transfer]
                              [--think] [--dry-run]

Runs through the shared ``worldmodels`` package (after ``gin.config.use_gin_data_dir()``, so its cache lands in
``gin/data/cache/worldmodels``):

* classify  the kept gin-camera frames (class-balanced) with the Cosmos 3 Reasoner -> strict JSON class
* describe  the kept video clips (balanced across videos) -> cotton-chain step, equipment, safety notes
* explain   each GinSim anomaly window (docs/GIN.md section 7): the Reasoner gets the curated session clip that
            overlaps the window (real archival footage) + a compact summary of the SIMULATED signals in the window and
            their baseline, and answers ``{what_happened, likely_cause, operator_checks[], confidence, note}``
            (``kind: "explain"``; round-robin over anomaly types, ``--limit-explain`` default 16)
* what-if   Cosmos 3 Generator image2video from real frames (gin.prompts.WHAT_IF_JOBS)
* transfer  Cosmos 3 Transfer (edge control computed from a real archive clip) (gin.prompts.TRANSFER_JOBS)

Writes ``cache/gin/warm_report.json`` (every result: item, kind, output, source, latency, path) and
``cache/gin/eval.json`` (accuracy, per-class precision/recall and confusion matrix of the Reasoner vs the hand
labels, computed ONLY over real model outputs - ``cosmos3-local`` / ``nim`` or a cache entry that came from
one - next to the USDA authors' own model on the same frames). Heuristic fallbacks and placeholders are
recorded with ``source: heuristic-fallback`` and never counted or shown as model output.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Optional

from gin import config
from gin.prompts import (CLASSES, PROMPT_VERSION, TRANSFER_JOBS, WHAT_IF_JOBS, GinParseError, classify_messages,
                         describe_messages, explain_messages, gin_scene_prompt, norm_class, parse_classification,
                         parse_description, parse_explanation)

REAL_SOURCES = ("cosmos3-local", "nim")


# ------------------------------------------------------------------ helpers
def out_dir() -> Path:
    return config.cache_dir() / "gin"


def report_path() -> Path:
    return out_dir() / "warm_report.json"


def eval_path() -> Path:
    return out_dir() / "eval.json"


def is_real(res: dict) -> bool:
    """True only for an answer the model actually produced: live (cosmos3-local / nim) or an exact cache hit
    of such an answer. Heuristic fallbacks, placeholders and 'nearest' cache matches are not."""
    if not isinstance(res, dict) or res.get("placeholder"):
        return False
    src = res.get("source")
    if src in REAL_SOURCES:
        return True
    return src == "cache" and res.get("origin_source") in REAL_SOURCES and res.get("cache_match") in (None, "exact")


def src_label(res: dict) -> str:
    src = res.get("source")
    if src == "cache" and res.get("origin_source"):
        return f"cache of {res['origin_source']}"
    return str(src)


def read_rows(curated: Path) -> list[dict]:
    p = curated / "manifest.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def item_path(row: dict, curated: Path) -> Optional[Path]:
    uri = str(row.get("clip_uri") or "")
    if not uri:
        return None
    p = Path(uri)
    p = p if p.is_absolute() else curated / p
    return p.resolve() if p.exists() else None


def _round_robin(groups: dict[Any, list[dict]], limit: Optional[int]) -> list[dict]:
    order = [groups[k] for k in sorted(groups, key=lambda k: (k is None, str(k)))]
    out = [r for batch in zip_longest(*order) for r in batch if r is not None]
    return out[:limit] if limit is not None and limit >= 0 else out


def select_frames(rows: list[dict], limit: Optional[int]) -> list[dict]:
    """Kept camera frames, class-balanced (round-robin over the hand labels)."""
    groups: dict[Any, list[dict]] = defaultdict(list)
    for r in sorted((r for r in rows if r.get("kept") and r.get("media_type") == "image"), key=lambda r: r["clip_id"]):
        groups[(r.get("labels") or {}).get("true_class")].append(r)
    return _round_robin(groups, limit)


def select_clips(rows: list[dict], limit: Optional[int]) -> list[dict]:
    """Kept video clips, balanced across source videos. GinSim session clips are excluded: their footage is an
    excerpt of the same films (described through the film records); sessions get ``explain`` jobs instead."""
    groups: dict[Any, list[dict]] = defaultdict(list)
    for r in sorted((r for r in rows if r.get("kept") and r.get("media_type") == "video"
                     and r.get("kind") != "gin_session"),
                    key=lambda r: (r.get("t0_s") or 0, r["clip_id"])):
        groups[r.get("sequence_name")].append(r)
    if limit is not None and limit >= 0:
        # spread each video's picks over its length instead of taking its first clips
        n_per = max(1, -(-limit // max(1, len(groups))))
        for k, lst in groups.items():
            if len(lst) > n_per:
                step = len(lst) / n_per
                groups[k] = [lst[int(i * step + step / 2)] for i in range(n_per)]
    return _round_robin(groups, limit)


def clip_context(row: dict) -> dict:
    """Title / year / colour / archive scene for the describe prompt (never a label)."""
    src = row.get("source") or {}
    ctx: dict[str, Any] = {"title": src.get("title")}
    for v in config.VIDEO_FILES.get(str(src.get("id")), []):
        if v.get("seq") == row.get("sequence_name"):
            ctx.update({"year": v.get("year"), "color": v.get("color"), "scene": v.get("scene")})
    return ctx


# ------------------------------------------------------------------ Reasoner calls
def _call(messages: list, path: Path, media: str, think: bool) -> dict:
    from worldmodels import reason
    kw = {"image_path": str(path)} if media == "image" else {"video_path": str(path)}
    return reason.chat_meta(messages, think=think, **kw)


def _result(kind: str, item: str, path: Path, res: dict) -> dict:
    return {"item": item, "kind": kind, "path": str(path), "output": None, "source": res.get("source"),
            "origin_source": res.get("origin_source"), "real": is_real(res), "latency_ms": res.get("latency_ms"),
            "model": res.get("model"), "cache_key": res.get("cache_key"), "cache_match": res.get("cache_match"),
            "error": res.get("error"), "prompt_version": PROMPT_VERSION,
            # the offline/replay notice of a fallback is not model text: keep raw text for real answers only
            "raw_text": (res.get("text") or "")[:4000] if is_real(res) else None,
            "reasoning": (res.get("reasoning") or "")[:3000] if is_real(res) else None}


def _parse_with_retry(kind: str, item: str, path: Path, media: str, messages: list, retry_messages: Optional[list],
                      parse: Callable[[str, str], dict], think: bool) -> dict:
    res = _call(messages, path, media, think)
    out = _result(kind, item, path, res)
    if not out["real"]:
        return out
    try:
        out["output"] = parse(res.get("text") or "", res.get("reasoning") or "")
        return out
    except GinParseError as e:
        out["parse_error"] = str(e)
    if retry_messages is None:
        return out
    res2 = _call(retry_messages, path, media, False)
    if is_real(res2):
        try:
            out.update(_result(kind, item, path, res2))
            out["latency_ms"] = (res.get("latency_ms") or 0) + (res2.get("latency_ms") or 0)
            out["output"] = parse(res2.get("text") or "", res2.get("reasoning") or "")
            out["attempts"] = 2
            out.pop("parse_error", None)
        except GinParseError as e:
            out["parse_error"] = f"{out.get('parse_error')}; retry: {e}"
    return out


def classify_frame(row: dict, path: Path, think: bool = False) -> dict:
    out = _parse_with_retry("classify", row["clip_id"], path, "image", classify_messages(),
                            classify_messages(retry=True), parse_classification, think)
    labels = row.get("labels") or {}
    out["true_class"] = norm_class(labels.get("true_class"))
    out["usda_model_class"] = norm_class(labels.get("usda_model_class"))
    return out


def describe_clip(row: dict, path: Path, think: bool = False) -> dict:
    out = _parse_with_retry("describe", row["clip_id"], path, "video", describe_messages(clip_context(row)),
                            None, parse_description, think)
    out.update({"sequence_name": row.get("sequence_name"), "t0_s": row.get("t0_s"), "t1_s": row.get("t1_s"),
                "data_source": (row.get("source") or {}).get("id")})
    return out


# ------------------------------------------------------------------ explain (GinSim anomaly windows)
SUMMARY_SIGNALS = ("gin_stand_load_pct", "saw_rpm", "feeder_speed_pct", "seed_cotton_moisture_pct", "lint_moisture_pct",
                   "dryer_air_temp_f", "lint_cleaner_rpm", "lint_cleaner_amps", "fan_static_inwc", "plant_power_kw",
                   "lint_flow_lb_min")


def _r(v: float, nd: int = 2) -> float:
    return round(float(v), nd)


def window_summary(signals, events: list[dict], event: dict, pre_s: float = 15.0) -> dict:
    """Compact summary of one anomaly window: for every analog signal the baseline (mean of the ``pre_s`` seconds
    before the window outside any anomaly window; else every sample outside all windows) and the window
    min/mean/max with the time of the largest deviation; camera / air-knife flags as counts + times.
    The same signals are summarised for every window type (the anomaly type is not given away)."""
    import numpy as np

    t = signals["t_ns"].to_numpy(dtype="float64") / 1e9
    a, b = float(event["t_start"]), float(event["t_end"])
    inside = (t >= a) & (t <= b)
    in_any = np.zeros(len(t), dtype=bool)
    for e in events:
        in_any |= (t >= float(e["t_start"])) & (t <= float(e["t_end"]))
    base = (t >= a - pre_s) & (t < a) & ~in_any
    label = f"mean of the {min(pre_s, a):.0f} s before the window"
    if base.sum() < 20:
        base = ~in_any
        label = "mean of all samples outside the anomaly windows"
    if base.sum() == 0:
        base = ~inside
        label = "mean of all samples outside this window"
    out: dict[str, Any] = {"t_start": _r(a, 1), "t_end": _r(b, 1), "duration_s": _r(b - a, 1), "baseline_window": label,
                           "signals": {}, "flags": {}, "synthetic": True}
    for c in SUMMARY_SIGNALS:
        if c not in signals or not inside.any():
            continue
        v = signals[c].to_numpy(dtype="float64")
        bl = float(v[base].mean()) if base.any() else float("nan")
        w = v[inside]
        k = int(np.argmax(np.abs(w - bl))) if bl == bl else int(np.argmax(w))
        out["signals"][c] = {"baseline": _r(bl), "window_min": _r(w.min()), "window_mean": _r(w.mean()),
                             "window_max": _r(w.max()), "t_extreme": _r(t[inside][k], 1)}
    for c in ("plastic_detected", "air_knife_fired"):
        if c in signals and inside.any():
            v = signals[c].to_numpy()
            rises = [i for i in range(1, len(v)) if v[i] and not v[i - 1] and inside[i]]
            out["flags"][c] = (f"{len(rises)} pulse(s) in the window at {', '.join(f'{t[i]:.1f} s' for i in rises)}"
                               if rises else "no pulse in the window")
    return out


def overlapping_clip(rows: list[dict], seq: str, a: float, b: float) -> Optional[dict]:
    """The kept curated clip of session ``seq`` with the largest overlap with [a, b] (session seconds)."""
    best, best_ov = None, 0.0
    for r in rows:
        if not (r.get("kept") and r.get("media_type") == "video" and r.get("sequence_name") == seq):
            continue
        ov = min(b, float(r.get("t1_s") or 0)) - max(a, float(r.get("t0_s") or 0))
        if ov > best_ov + 1e-6:
            best, best_ov = r, ov
    return best


def select_explain_jobs(rows: list[dict], limit: Optional[int], log: Callable[[str], None] = print) -> list[dict]:
    """One job per GinSim anomaly window (round-robin over anomaly types): {session, event, events, signals, row}."""
    try:
        from gin.mosaico.query import get_session, sessions
        seqs = [r["sequence_name"] for r in sessions()]
    except Exception as e:  # noqa: BLE001
        log(f"! explain: cannot list GinSim sessions ({type(e).__name__}: {e})")
        return []
    groups: dict[Any, list[dict]] = defaultdict(list)
    for seq in sorted(seqs):
        try:
            g = get_session(seq)
        except Exception as e:  # noqa: BLE001
            log(f"! explain: {seq}: {type(e).__name__}: {e}")
            continue
        for ev in sorted(g["events"], key=lambda e: e["t_start"]):
            groups[ev.get("type")].append({"session": g, "event": ev, "row": overlapping_clip(
                rows, seq, float(ev["t_start"]), float(ev["t_end"]))})
    return _round_robin(groups, limit)


def explain_window(job: dict, path: Path, think: bool = False) -> dict:
    g, ev, row = job["session"], job["event"], job["row"]
    m = g["meta"]
    summary = window_summary(g["signals"], g["events"], ev)
    vs = m.get("video_source") if isinstance(m.get("video_source"), dict) else {}
    ctx = {"title": vs.get("title"), "year": m.get("year"), "shows": m.get("footage_shows")}
    item = f"{g['sequence_name']}@{float(ev['t_start']):.1f}-{float(ev['t_end']):.1f}"
    out = _parse_with_retry("explain", item, path, "video", explain_messages(summary, ctx), None, parse_explanation,
                            think)
    idx = next((i for i, e in enumerate(g["events"]) if e is ev), None)
    out.update({"session": g["sequence_name"], "event_index": idx, "event_type": ev.get("type"),
                "t_start": ev.get("t_start"), "t_end": ev.get("t_end")})
    out.update({"sequence_name": g["sequence_name"], "clip_id": row["clip_id"], "clip_t0_s": row.get("t0_s"),
                "clip_t1_s": row.get("t1_s"), "event": {k: ev.get(k) for k in ("type", "t_start", "t_end", "severity",
                                                                                 "camera_frame")},
                "ground_truth": {"type": ev.get("type"), "severity": ev.get("severity"), "note": ev.get("note"),
                                 "source": "GinSim ground truth (simulated)"},
                "signal_summary": summary, "synthetic_signals": True, "data_source": "ginsim",
                "footage_source": m.get("video_source_id"), "video_note": m.get("video_note")})
    return out


# ------------------------------------------------------------------ evaluation
def confusion_stats(pairs: list[tuple[str, str]], labels: tuple[str, ...] = CLASSES) -> dict:
    """Accuracy, per-class precision/recall/F1 and confusion matrix (rows = hand label, cols = prediction)."""
    idx = {c: i for i, c in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in pairs:
        m[idx[t]][idx[p]] += 1
    n = len(pairs)
    per = {}
    for c, i in idx.items():
        tp = m[i][i]
        pred = sum(m[r][i] for r in range(len(labels)))
        sup = sum(m[i])
        prec = tp / pred if pred else None
        rec = tp / sup if sup else None
        f1 = None if prec is None or rec is None else (2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        per[c] = {"precision": None if prec is None else round(prec, 4), "recall": None if rec is None else round(rec, 4),
                  "f1": None if f1 is None else round(f1, 4), "support": sup, "n_pred": pred}
    tp = sum(1 for t, p in pairs if t == "plastic" and p == "plastic")
    fp = sum(1 for t, p in pairs if t != "plastic" and p == "plastic")
    fn = sum(1 for t, p in pairs if t == "plastic" and p != "plastic")
    return {"n": n, "accuracy": round(sum(m[i][i] for i in range(len(labels))) / n, 4) if n else None,
            "per_class": per, "confusion": {"labels": list(labels), "rows": "hand label", "cols": "prediction",
                                            "matrix": m},
            "plastic_detection": {"tp": tp, "fp": fp, "fn": fn, "tn": n - tp - fp - fn,
                                  "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                                  "recall": round(tp / (tp + fn), 4) if tp + fn else None}}


def compute_eval(results: list[dict]) -> dict:
    """Eval over classify results. Cosmos metrics use ONLY real model outputs that parsed into a class; the
    USDA authors' model is scored on exactly those frames (and, separately, on every selected frame)."""
    rs = [r for r in results if r.get("kind") == "classify"]
    labelled = [r for r in rs if r.get("true_class") in CLASSES]
    real = [r for r in labelled if r.get("real")]
    parsed = [r for r in real if isinstance(r.get("output"), dict) and r["output"].get("class") in CLASSES]
    cosmos = confusion_stats([(r["true_class"], r["output"]["class"]) for r in parsed])
    cosmos.update({"n_frames_selected": len(rs), "n_with_hand_label": len(labelled), "n_real_outputs": len(real),
                   "n_unparseable_real_outputs": len(real) - len(parsed),
                   "n_excluded_not_model_output": len(labelled) - len(real),
                   "excluded_sources": dict(Counter(str(r.get("source")) for r in labelled if not r.get("real"))),
                   "counted_sources": dict(Counter(src_label(r) for r in parsed)),
                   "models": sorted({str(r.get("model")) for r in parsed if r.get("model")})})
    same = [r for r in parsed if r.get("usda_model_class") in CLASSES]
    usda = confusion_stats([(r["true_class"], r["usda_model_class"]) for r in same])
    usda["n_not_determined"] = len(parsed) - len(same)
    usda_all_r = [r for r in labelled if r.get("usda_model_class") in CLASSES]
    usda_all = confusion_stats([(r["true_class"], r["usda_model_class"]) for r in usda_all_r])
    usda_all["n_not_determined"] = len(labelled) - len(usda_all_r)
    counted = {id(r) for r in parsed}
    note = None
    if not parsed:
        note = ("No real Cosmos Reasoner outputs yet (backend offline / replay without cache): nothing to evaluate. "
                "Run `python -m gin.cosmos warm` with the Reasoner up (local vLLM :8000 or NIM).")
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "prompt_version": PROMPT_VERSION,
        "classes": list(CLASSES),
        "hand_label_source": "usda_gin_camera TRUE_CLASS (hand labels by the dataset authors)",
        "cosmos_reasoner": cosmos,
        "usda_model_same_frames": {**usda, "model": "USDA-ARS authors' classifier (image_dataset.csv PRED_CLASS)"},
        "usda_model_all_selected_frames": usda_all,
        "note": note,
        "items": [{"clip_id": r["item"], "path": r["path"], "true_class": r.get("true_class"),
                   "usda_model_class": r.get("usda_model_class"),
                   "cosmos_class": (r.get("output") or {}).get("class") if r.get("real") else None,
                   "confidence": (r.get("output") or {}).get("confidence") if r.get("real") else None,
                   "plastic_visible": (r.get("output") or {}).get("plastic_visible") if r.get("real") else None,
                   "source": r.get("source"), "origin_source": r.get("origin_source"),
                   "counted": id(r) in counted} for r in rs],
    }


# ------------------------------------------------------------------ generator inputs from real data
def make_edge_control(clip: Path, out: Path, max_fps: float = 24.0, max_frames: int = 121) -> Path:
    """Canny edge control video of a real clip (<= 24 fps, <= 121 frames) for Cosmos Transfer."""
    import cv2
    import numpy as np

    from worldmodels.video import write_mp4

    if out.exists() and out.stat().st_size > 0:
        return out
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = max(1, round(fps / max_fps))
    frames, i = [], 0
    while len(frames) < max_frames:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, img = cap.retrieve()
            if ok:
                g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
                e = cv2.Canny(g, 60, 150)
                frames.append(np.repeat(e[:, :, None], 3, axis=2))
        i += 1
    cap.release()
    if len(frames) < 5:
        raise IOError(f"{clip}: too few frames for an edge control")
    return write_mp4(frames, out, fps=fps / step)


def _middle_frame(clip: Path, item: str) -> Path:
    from worldmodels.video import extract_frame
    p = out_dir() / "frames" / f"{item}_middle.png"
    if not p.exists():
        extract_frame(clip, p, "middle")
    return p


def pick_by_step(step: str, sources: list[str], rows: list[dict], describes: list[dict], curated: Path,
                 override: Optional[str]) -> Optional[tuple[dict, Path, str]]:
    """A kept film clip that shows ``step``: --gin-stand-clip override, else a real Cosmos description with that
    step, else a Curator VLM caption mentioning it. Never a guess."""
    by_id = {r["clip_id"]: r for r in rows if r.get("kept")}
    if override and override in by_id and (p := item_path(by_id[override], curated)):
        return by_id[override], p, "--gin-stand-clip"
    for d in describes:
        if d.get("real") and (d.get("output") or {}).get("step") == step and d.get("data_source") in sources:
            r = by_id.get(d["item"])
            if r and (p := item_path(r, curated)):
                return r, p, f"Cosmos Reasoner description ({src_label(d)}): step={step}"
    words = {"ginning": ("gin stand", "gin saw", "saw gin", "ginning")}.get(step, (step.replace("_", " "),))
    for r in rows:
        if (r.get("kept") and r.get("media_type") == "video" and (r.get("source") or {}).get("id") in sources
                and r.get("caption_model") and not str(r["caption_model"]).startswith("gin_template")
                and any(w in str(r.get("caption") or "").lower() for w in words)):
            p = item_path(r, curated)
            if p:
                return r, p, f"Curator caption ({r.get('caption_model')}) mentions {step}"
    return None


def pick_for_job(spec: dict, rows: list[dict], describes: list[dict], curated: Path,
                 override: Optional[str]) -> Optional[tuple[dict, Path, str]]:
    kept = [r for r in rows if r.get("kept")]
    if spec.get("kind") == "image":
        want = spec.get("true_class")
        for r in sorted((r for r in kept if r.get("media_type") == "image"
                         and (r.get("labels") or {}).get("true_class") == want), key=lambda r: r["clip_id"]):
            if (p := item_path(r, curated)):
                return r, p, f"gin-camera frame, hand label {want}"
        return None
    if spec.get("step"):
        return pick_by_step(spec["step"], spec.get("sources", []), rows, describes, curated, override)
    vids = [r for r in kept if r.get("media_type") == "video" and (r.get("source") or {}).get("id") == spec.get("source")]
    pref = spec.get("prefer_seq") or []
    by_seq: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(vids, key=lambda r: r.get("t0_s") or 0):
        by_seq[r["sequence_name"]].append(r)
    for seq in [s for s in pref if s in by_seq] + sorted(s for s in by_seq if s not in pref):
        lst = by_seq[seq]
        r = lst[len(lst) // 2]
        if (p := item_path(r, curated)):
            return r, p, f"middle clip of {seq}"
    return None


# ------------------------------------------------------------------ warm
def warm(curated: Optional[Path] = None, *, limit_images: Optional[int] = None, limit_clips: Optional[int] = None,
         limit_explain: Optional[int] = 16, do_explain: bool = True,
         preset: str = "live", do_classify: bool = True, do_describe: bool = True, do_generate: bool = True,
         do_transfer: bool = True, think: bool = False, dry_run: bool = False, gin_stand_clip: Optional[str] = None,
         log: Callable[[str], None] = print) -> dict:
    config.use_gin_data_dir()
    from worldmodels import generate, transfer
    from worldmodels.config import get_settings, health_url, probe, resolve_backend

    curated = Path(curated or config.curated_dir()).resolve()
    s = get_settings()
    t_start = time.time()
    rows = read_rows(curated)
    report: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "curated": str(curated), "preset": preset,
                              "prompt_version": PROMPT_VERSION, "worldmodels_cache": str(s.cache_dir),
                              "results": [], "errors": []}
    if not rows:
        report["errors"].append(f"no curated manifest at {curated / 'manifest.jsonl'}")
        log(f"! no curated manifest at {curated / 'manifest.jsonl'} (run python -m gin.curate first)")

    results: list[dict] = report["results"]
    if do_classify or do_describe or do_explain:
        rb = resolve_backend("reasoner", s)
        report["reasoner_backend"] = rb
        log(f"reasoner backend: {rb} (health {health_url('reasoner', s)}: "
            f"{'up' if probe(health_url('reasoner', s), timeout=5) else 'NOT answering'}; model {s.reasoner_model})")

    def run_reasoner(kind: str, items: list[dict], fn) -> list[dict]:
        out = []
        for i, row in enumerate(items, 1):
            path = item_path(row, curated)
            if not path:
                report["errors"].append(f"{kind} {row['clip_id']}: file not found ({row.get('clip_uri')})")
                log(f"! [{i}/{len(items)}] {kind} {row['clip_id']}: file not found")
                continue
            if dry_run:
                log(f"[dry-run] [{i}/{len(items)}] {kind} {row['clip_id']} {path}")
                continue
            try:
                res = fn(row, path, think)
            except Exception as e:  # noqa: BLE001 - a long warm run must not die on one item
                report["errors"].append(f"{kind} {row['clip_id']}: {type(e).__name__}: {e}")
                log(f"! [{i}/{len(items)}] {kind} {row['clip_id']} failed: {type(e).__name__}: {e}")
                continue
            out.append(res)
            tag = f"[{i}/{len(items)}] {kind} {row['clip_id']}"
            if res["real"] and res["output"]:
                o = res["output"]
                what = o["class"] if kind == "classify" else o["step"]
                log(f"{tag}: {what} ({src_label(res)}, {res['latency_ms']} ms)")
            elif res["real"]:
                log(f"{tag}: unparseable model answer ({src_label(res)}, {res['latency_ms']} ms): "
                    f"{res.get('parse_error')}")
            else:
                log(f"{tag}: no model output ({res['source']}; reasoner backend={report.get('reasoner_backend')}, "
                    f"error={(res.get('error') or 'no cached answer for this item')[:400]})")
        return out

    frames = select_frames(rows, limit_images) if do_classify else []
    clips = select_clips(rows, limit_clips) if do_describe else []
    if do_classify:
        log(f"classify: {len(frames)} camera frames "
            f"({dict(Counter((r.get('labels') or {}).get('true_class') for r in frames))})")
        results += run_reasoner("classify", frames, classify_frame)
    describes: list[dict] = []
    if do_describe:
        log(f"describe: {len(clips)} video clips ({dict(Counter(r.get('sequence_name') for r in clips))})")
        describes = run_reasoner("describe", clips, describe_clip)
        results += describes

    if do_explain:
        jobs = select_explain_jobs(rows, limit_explain, log)
        log(f"explain: {len(jobs)} GinSim anomaly windows (SIMULATED signals) "
            f"({dict(Counter(j['event'].get('type') for j in jobs))})")
        for i, job in enumerate(jobs, 1):
            seq, ev = job["session"]["sequence_name"], job["event"]
            tag = f"[{i}/{len(jobs)}] explain {seq} {ev.get('type')} {ev['t_start']}-{ev['t_end']} s"
            path = item_path(job["row"], curated) if job.get("row") else None
            if not path:
                msg = f"explain {seq} {ev.get('type')} {ev['t_start']}-{ev['t_end']} s: no kept curated clip overlaps the window"
                report["errors"].append(msg)
                log(f"! {tag}: no kept curated clip overlaps the window (run python -m gin.curate)")
                continue
            if dry_run:
                log(f"[dry-run] {tag} clip={job['row']['clip_id']}")
                continue
            try:
                res = explain_window(job, path, think)
            except Exception as e:  # noqa: BLE001
                report["errors"].append(f"explain {seq} {ev.get('type')}: {type(e).__name__}: {e}")
                log(f"! {tag} failed: {type(e).__name__}: {e}")
                continue
            results.append(res)
            if res["real"] and res["output"]:
                log(f"{tag}: {res['output']['likely_cause'][:80]} ({src_label(res)}, {res['latency_ms']} ms)")
            elif res["real"]:
                log(f"{tag}: unparseable model answer ({src_label(res)}): {res.get('parse_error')}")
            else:
                log(f"{tag}: no model output ({res['source']}; reasoner backend={report.get('reasoner_backend')}, "
                    f"error={(res.get('error') or 'no cached answer for this item')[:300]})")

    if do_generate or do_transfer:
        gb = resolve_backend("generator", s)
        report["generator_backend"] = gb
        log(f"generator backend: {gb} (health {health_url('generator', s)}: "
            f"{'up' if probe(health_url('generator', s), timeout=5) else 'NOT answering'})")
    w, h = generate.resolve_size(None, generate.PRESETS.get(preset, generate.PRESETS["live"]))

    def media_result(kind: str, job: dict, meta: dict, item: str, picked_by: str, cond: dict) -> dict:
        real = is_real(meta)
        return {"item": item, "kind": kind, "job": job["id"], "title": job["title"], "path": meta.get("path"),
                "output": meta.get("path") if real else None, "source": meta.get("source"),
                "origin_source": meta.get("origin_source"), "real": real, "placeholder": bool(meta.get("placeholder")),
                "latency_ms": meta.get("latency_ms"), "cache_key": meta.get("cache_key"),
                "cache_match": meta.get("cache_match"), "error": meta.get("error"), "backend": meta.get("backend"),
                "picked_by": picked_by, "prompt": job["description"], **cond}

    def log_media(kind: str, jid: str, meta: dict) -> None:
        log(f"{kind} {jid}: {src_label(meta)} {meta.get('latency_ms')} ms -> {meta.get('path')}")
        if meta.get("placeholder") or meta.get("error"):
            log(f"  ^ placeholder, not a model output: backend={meta.get('backend')} "
                f"error={(meta.get('error') or 'generator not reachable and no cached clip')[:600]}")

    if do_generate:
        for job in WHAT_IF_JOBS:
            picked = pick_for_job(job["frame"], rows, describes, curated, gin_stand_clip)
            if not picked:
                msg = f"what_if {job['id']}: no suitable real curated item (needs {job['frame']}); skipped"
                report["errors"].append(msg)
                log(f"- {msg}")
                continue
            row, path, why = picked
            try:
                image = path if row.get("media_type") == "image" else _middle_frame(path, row["clip_id"])
                jw, jh = generate.resolve_size(job.get("resolution"), {"width": w, "height": h})
                prompt = gin_scene_prompt(job["description"], scene=job["scene"], seconds=job["seconds"],
                                          width=jw, height=jh, appearance=job.get("appearance", ""))
                if dry_run:
                    log(f"[dry-run] what_if {job['id']} image={image} ({why})")
                    continue
                meta = generate.what_if_meta(prompt, image_path=str(image), seconds=job["seconds"], seed=job["seed"],
                                             preset=preset, resolution=job.get("resolution"),
                                             match_text=f"{job['id']} {job['title']}")
                results.append(media_result("what_if", job, meta, row["clip_id"], why,
                                            {"image": str(image), "data_source": (row.get("source") or {}).get("id")}))
                log_media("what_if", job["id"], meta)
            except Exception as e:  # noqa: BLE001
                report["errors"].append(f"what_if {job['id']}: {type(e).__name__}: {e}")
                log(f"! what_if {job['id']} failed: {type(e).__name__}: {e}")

    if do_transfer:
        for job in TRANSFER_JOBS:
            picked = pick_for_job(job["clip"], rows, describes, curated, gin_stand_clip)
            if not picked:
                msg = (f"transfer {job['id']}: no curated clip identified as {job['clip']} by a real model output "
                       f"(describe clips with the Reasoner, or pass --gin-stand-clip CLIP_ID); skipped")
                report["errors"].append(msg)
                log(f"- {msg}")
                continue
            row, path, why = picked
            try:
                if dry_run:
                    log(f"[dry-run] transfer {job['id']} clip={path} ({why})")
                    continue
                ctrl = make_edge_control(path, out_dir() / "controls" / f"{row['clip_id']}_edge.mp4")
                prompt = gin_scene_prompt(job["description"], scene=job["scene"], width=w, height=h,
                                          for_transfer=True)
                meta = transfer.sim2real_meta({"edge": str(ctrl)}, prompt, job["seed"], preset=preset)
                results.append(media_result("transfer", job, meta, row["clip_id"], why,
                                            {"controls": {"edge": str(ctrl)}, "source_clip": str(path),
                                             "data_source": (row.get("source") or {}).get("id")}))
                log_media("transfer", job["id"], meta)
            except Exception as e:  # noqa: BLE001
                report["errors"].append(f"transfer {job['id']}: {type(e).__name__}: {e}")
                log(f"! transfer {job['id']} failed: {type(e).__name__}: {e}")

    report["counts"] = {k: dict(Counter(src_label(r) for r in results if r["kind"] == k))
                        for k in ("classify", "describe", "explain", "what_if", "transfer")}
    report["elapsed_s"] = round(time.time() - t_start, 1)
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if dry_run:
        return report
    out_dir().mkdir(parents=True, exist_ok=True)
    rp = report_path()
    if rp.exists():   # never replace a real generated clip from an earlier GPU run with a placeholder
        try:
            old = json.loads(rp.read_text())
            prev = {(r.get("kind"), r.get("job")): r for r in old.get("results", [])
                    if r.get("kind") in ("what_if", "transfer") and r.get("real") and Path(r.get("path") or "").exists()}
            for i, r in enumerate(results):
                key = (r.get("kind"), r.get("job"))
                if key in prev and not r.get("real"):
                    results[i] = {**prev.pop(key), "kept_from_previous_run": True}
                else:
                    prev.pop(key, None)
            for r in prev.values():
                results.append({**r, "kept_from_previous_run": True})
        except Exception:  # noqa: BLE001
            pass
    rp.write_text(json.dumps(report, indent=2, default=str))
    report["report_path"] = str(rp)
    log(f"warm report: {rp}")
    if do_classify:
        ev = compute_eval(results)
        eval_path().write_text(json.dumps(ev, indent=2, default=str))
        c, u = ev["cosmos_reasoner"], ev["usda_model_same_frames"]
        log(f"eval: Cosmos accuracy {c['accuracy']} over n={c['n']} real outputs "
            f"(excluded {c['n_excluded_not_model_output']} non-model, {c['n_unparseable_real_outputs']} unparseable); "
            f"USDA model on the same frames {u['accuracy']} (n={u['n']}) -> {eval_path()}")
        report["eval_path"] = str(eval_path())
    return report


# ------------------------------------------------------------------ CLI
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gin.cosmos", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("warm", help="classify frames, describe clips, render what-ifs; write cache/gin/*.json")
    w.add_argument("--curated", default=None, help="curated dir (default gin/data/curated)")
    w.add_argument("--limit-images", type=int, default=None, help="max camera frames (class-balanced)")
    w.add_argument("--limit-clips", type=int, default=None, help="max video clips (balanced across videos)")
    w.add_argument("--limit-explain", type=int, default=16,
                   help="max GinSim anomaly windows to explain (round-robin over types; default 16)")
    w.add_argument("--no-explain", action="store_true")
    w.add_argument("--preset", default="live", choices=("smoke", "live", "showcase"))
    w.add_argument("--no-classify", action="store_true")
    w.add_argument("--no-describe", action="store_true")
    w.add_argument("--no-generate", action="store_true")
    w.add_argument("--no-transfer", action="store_true")
    w.add_argument("--think", action="store_true", help="ask the Reasoner for a <think> trace first")
    w.add_argument("--gin-stand-clip", default=None, help="clip_id of a film clip showing a gin stand")
    w.add_argument("--dry-run", action="store_true")
    ev = sub.add_parser("eval", help="recompute cache/gin/eval.json from cache/gin/warm_report.json")
    ev.add_argument("--report", default=None)
    a = ap.parse_args(argv)
    config.use_gin_data_dir()
    if a.cmd == "eval":
        rp = Path(a.report) if a.report else report_path()
        rep = json.loads(rp.read_text())
        e = compute_eval(rep.get("results", []))
        eval_path().parent.mkdir(parents=True, exist_ok=True)
        eval_path().write_text(json.dumps(e, indent=2, default=str))
        print(json.dumps({k: e[k] for k in ("cosmos_reasoner", "usda_model_same_frames")}, default=str)[:2000])
        return 0
    rep = warm(Path(a.curated) if a.curated else None, limit_images=a.limit_images, limit_clips=a.limit_clips,
               limit_explain=a.limit_explain, do_explain=not a.no_explain,
               preset=a.preset, do_classify=not a.no_classify, do_describe=not a.no_describe,
               do_generate=not a.no_generate, do_transfer=not a.no_transfer, think=a.think, dry_run=a.dry_run,
               gin_stand_clip=a.gin_stand_clip, log=lambda m: print(m, flush=True))
    return 1 if rep["errors"] and not rep["results"] and not a.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
