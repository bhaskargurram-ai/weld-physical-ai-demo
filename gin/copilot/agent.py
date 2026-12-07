"""Gin Copilot chat: Claude with tools over the GinWorld files, or a scripted router with computed answers.

Backends (env COPILOT_LLM): `claude` (default when ANTHROPIC_API_KEY is set) or `scripted` (no key, or forced).
Both yield the same UI event stream as the welding copilot (sent to the browser as SSE):
  {"type": "text", "delta"} | {"type": "thinking", "delta"} | {"type": "tool_start", "id", "name", "input"}
  {"type": "tool_end", "id", "name", "ok", "summary"} | {"type": "card", "card"} | {"type": "ui", ...}
  {"type": "done"} | {"type": "error", "message"}
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from .data import (ANOMALY_TYPES, CLASS_LABEL, CLASSES, LINT_METRICS, PLASTIC_GROUPS, SIM_NOTE, GinData, anomaly_info,
                   clean_json, norm_class, signal_info)

log = logging.getLogger("gin.copilot.agent")

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-fable-5-2", "claude-fable-5-1", "claude-sonnet-5-5"}

SYSTEM_PROMPT = """You are Gin Copilot, an assistant for cotton-gin managers and engineers, inside an INTERNAL demo \
that runs the WeldWorld physical-AI chain (real data -> Mosaico -> NVIDIA Cosmos Curator -> NVIDIA Cosmos 3 -> \
copilot) on REAL public cotton data:

- USDA-ARS gin-stream camera images (Pelletier, Wanjura, Holt; Zenodo 12104349, CC BY 4.0): 640x480 frames from \
plastic-detection cameras over the seed-cotton stream at commercial gins, hand-labelled Cotton / Plastic / \
Empty-Tray / HIE (hand in view), plus the labels of the USDA authors' own model (PRED_CLASS; "ND" = not determined).
- USDA-ARS lint-cleaner trials (Armijo et al., CC0): 84 test lots = 7 gin + lint-cleaner setups x 4 cultivars x \
3 reps; HVI uniformity / length, AFIS neps, turnout... Setups 1-4 in New Mexico, 5-6 Mississippi, 7 Georgia.
- USDA-ARS plastic-removal trials (Whitelock, Armijo, Funk; public domain): 135 runs, machine GLCC (3 airflows) / \
SM stick machine / CC 6-cylinder cleaner x plastic type x size, % plastic removed. Seed-cotton loss, trash, \
ginning rate and moisture were measured in only a few runs (the tool reports how many).
- Films and clips: USDA 1919 film, USDA NRCS 2020 harvest/module-building clips, Hoefler 1948 film \
(CC BY-NC-ND: internal only).
- GinSim sessions (SIM_*): SIMULATED gin sensor streams for illustration (gin-stand load, saw rpm, moisture, lint \
flow, plant power, lint-cleaner amps...), calibrated to published USDA ranges where they exist, with ground-truth \
anomaly windows (gin_stand_choke, high_moisture, over_drying, plastic_contamination, idle_running, \
lint_cleaner_overload). Each session is paired with an excerpt of REAL archival footage that was NOT recorded with \
those signals; plastic events carry a REAL USDA gin-camera Plastic frame (also not captured at that moment).
- Cosmos 3 results (cache): classify (camera frames), describe (video clips), what-if (generated video from a \
real frame), explain (an anomaly window of a GinSim session: what happened, what to check). Each carries a \
`source`: cosmos3-local / nim (real model output), cache (copy of an earlier result; see origin), \
heuristic-fallback or placeholder (NOT model results).

Rules - follow them strictly:
- Only state numbers a tool returned, with the n behind each (lots, runs, frames). Never invent data, and do not \
fill gaps from general knowledge of ginning. If the data has no answer, say "the data does not show that".
- Small groups (n = 3, 9, 12) are small: say so before ranking setups or machines; differences within one sd are \
not a finding.
- Always name the source of a Cosmos result. Never present a heuristic-fallback or placeholder as Cosmos 3. If \
there are no Cosmos results or no eval yet, say so plainly.
- For seed-cotton loss questions always give the caveat from plastic_stats (measured in few runs, one condition).
- Every number from a GinSim session is SIMULATED: say "simulated" whenever you quote one, never present it as a \
measurement, and never mix it with the real USDA statistics. Say the footage is real archival film that was not \
recorded with the signals. Use show_session to open the Gin replay at the moment you are talking about.
- Use show_item to open the tab you are talking about (camera frames by class/day, videos, trials); show_session \
for a GinSim session in the Gin replay.
- Short markdown: lead with the answer, then the evidence (small table or bullets). No preamble."""


# =============================================================================== tools
_CLS = {"type": "string", "enum": CLASSES, "description": "cotton, plastic, empty_tray or hand (hand in view)"}
TOOL_SPECS: list[dict] = [
    {"name": "camera_overview",
     "description": "Gin-camera frames loaded: count per day and per hand-label class, and how many have a Cosmos 3 "
                    "classification.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "search_frames",
     "description": "Find gin-camera frames by class and/or day. `label` picks which label the class filter uses: the "
                    "hand label (ground truth), the USDA authors' model, or Cosmos 3. `disagree` keeps frames where "
                    "that model's label differs from the hand label.",
     "input_schema": {"type": "object", "properties": {
         "cls": _CLS, "day": {"type": "string", "description": "YYYY-MM-DD or CAM_YYYY-MM-DD"},
         "label": {"type": "string", "enum": ["hand", "usda", "cosmos"]},
         "disagree": {"type": "string", "enum": ["usda", "cosmos"]},
         "limit": {"type": "integer", "description": "frames to return (default 12, max 60)"}}}},
    {"name": "cosmos_eval",
     "description": "Cosmos 3 frame classification vs the hand labels (cache/gin/eval.json: accuracy, confusion matrix, "
                    "n, sources) next to the USDA authors' model. Says honestly when there is no eval yet.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "cosmos_results",
     "description": "List Cosmos 3 results from the cache: classify (camera frames), describe (video clips), what_if "
                    "(generated video from a real frame), each with its source.",
     "input_schema": {"type": "object", "properties": {
         "task": {"type": "string", "enum": ["classify", "describe", "what_if"]},
         "sequence": {"type": "string", "description": "record name, e.g. VID_USDA1919"},
         "limit": {"type": "integer"}}}},
    {"name": "lint_stats",
     "description": "Lint-cleaner test lots grouped by setup (treatment 1-7), cultivar, site or gin type: n, mean, sd, "
                    "min, max per metric.",
     "input_schema": {"type": "object", "properties": {
         "by": {"type": "string", "enum": ["setup", "cultivar", "site", "gin_type"]},
         "metrics": {"type": "array", "items": {"type": "string", "enum": list(LINT_METRICS)}},
         "cultivar": {"type": "string", "enum": ["DG3385", "FM1830", "PHY444", "NG4545"]},
         "site": {"type": "string", "enum": ["NM", "MS", "GA"]},
         "setup": {"type": "integer", "description": "treatment number 1-7"}}}},
    {"name": "plastic_stats",
     "description": "Plastic-removal runs: % plastic removed grouped by machine / treatment (machine + GLCC airflow) / "
                    "size / plastic type, with n, plus seed-cotton loss and the caveat on how few runs measured it.",
     "input_schema": {"type": "object", "properties": {
         "by": {"type": "array", "items": {"type": "string", "enum": list(PLASTIC_GROUPS)}},
         "machine": {"type": "string", "description": "GLCC, SM, CC or a treatment like 'GLCC High'"},
         "plastic": {"type": "string", "description": "Shopping Bag, 1-Ply non-tacky or Multi-ply"},
         "size": {"type": "string", "description": "2X2, 4X12 or 2x48 or Bag"}}}},
    {"name": "list_videos",
     "description": "All video records (films, harvest clips) with year, licence, duration, scene, curated clips and "
                    "Cosmos results; also the expected videos that are not downloaded.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "describe_video",
     "description": "One video: source scene description, Curator captions of its clips, Cosmos 3 description and what-ifs.",
     "input_schema": {"type": "object", "properties": {
         "sequence": {"type": "string", "description": "VID_USDA1919, VID_HOEFLER1948, VID_NRCS_1119... or '1919', '1948', 'NRCS 1119'"}},
         "required": ["sequence"]}},
    {"name": "list_sessions",
     "description": "GinSim sessions (SIMULATED gin signals paired with real archival footage): name, scenario, "
                    "duration, the real video used, anomaly counts by type, how many anomalies have a Cosmos 3 explanation.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "session_anomalies",
     "description": "Ground-truth anomaly windows of GinSim sessions (SIMULATED signals), filtered by session and/or type, "
                    "with the simulated signal values in each window vs the rest of the session.",
     "input_schema": {"type": "object", "properties": {
         "seq": {"type": "string", "description": "session, e.g. SIM_03_VID_USDA1919, SIM_03 or 3"},
         "type": {"type": "string", "enum": list(ANOMALY_TYPES)}}}},
    {"name": "explain_anomaly",
     "description": "One anomaly of a GinSim session: ground-truth note, simulated signal values in the window, the "
                    "Cosmos 3 explanation(s) with their source, and for plastic events the real USDA camera frame.",
     "input_schema": {"type": "object", "properties": {
         "seq": {"type": "string", "description": "session, e.g. SIM_03_VID_USDA1919, SIM_03 or 3"},
         "event": {"type": "integer", "description": "event index in the session (0-based, as session_anomalies lists)"}},
         "required": ["seq", "event"]}},
    {"name": "show_session",
     "description": "Open the Gin replay tab on a GinSim session, optionally at time t (seconds from the session start).",
     "input_schema": {"type": "object", "properties": {
         "seq": {"type": "string"}, "t": {"type": "number", "description": "seconds from the session start"}},
         "required": ["seq"]}},
    {"name": "data_sources",
     "description": "Every dataset with authors, licence, link, internal-only flag and how many records are loaded.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "show_item",
     "description": "Open a tab of the app on an item: camera (optionally filtered by class/day), videos (optionally one "
                    "sequence), trials (lint or plastic), flow (How it works).",
     "input_schema": {"type": "object", "properties": {
         "tab": {"type": "string", "enum": ["flow", "replay", "camera", "videos", "trials"]},
         "cls": _CLS, "day": {"type": "string"}, "sequence": {"type": "string"},
         "trial": {"type": "string", "enum": ["lint", "plastic"]}},
         "required": ["tab"]}},
]
TOOL_NAMES = [t["name"] for t in TOOL_SPECS]


def validate_input(name: str, args: Any) -> str | None:
    spec = next((t for t in TOOL_SPECS if t["name"] == name), None)
    if spec is None:
        return f"unknown tool {name}"
    if not isinstance(args, dict):
        return "input must be an object"
    sch = spec["input_schema"]
    for r in sch.get("required", []):
        if args.get(r) in (None, ""):
            return f"missing required field '{r}'"
    for k, v in args.items():
        p = sch["properties"].get(k)
        if p is None:
            return f"unknown field '{k}'"
        if v is None:
            continue
        typ = p.get("type")
        ok = {"string": isinstance(v, str), "integer": isinstance(v, int) and not isinstance(v, bool),
              "number": isinstance(v, (int, float)) and not isinstance(v, bool),
              "boolean": isinstance(v, bool), "array": isinstance(v, list)}.get(typ, True)
        if not ok:
            return f"field '{k}' must be {typ}"
        if "enum" in p and v not in p["enum"]:
            return f"field '{k}' must be one of {p['enum']}"
        if typ == "array" and "enum" in p.get("items", {}):
            bad = [x for x in v if x not in p["items"]["enum"]]
            if bad:
                return f"field '{k}' items must be in {p['items']['enum']}"
    return None


def _strip_values(o: Any) -> Any:
    """Drop per-row value lists from stats before they go to the LLM (the UI cards keep them)."""
    if isinstance(o, dict):
        return {k: _strip_values(v) for k, v in o.items() if k != "values"}
    if isinstance(o, list):
        return [_strip_values(v) for v in o]
    return o


def tool_result_text(out: dict, limit: int = 8000) -> str:
    s = json.dumps(clean_json(_strip_values(out.get("result"))), default=str)
    return s if len(s) <= limit else s[:limit] + "...(truncated)"


def _frame_card(f: dict) -> dict:
    c = f.get("cosmos") or {}
    return {"id": f["id"], "url": f["url"], "day": f["day"], "time": f["time"], "hand": f["hand"],
            "usda": f["usda"], "usda_raw": f["usda_raw"],
            "cosmos": {"class": c.get("class"), "source": c.get("source"), "label": c.get("label"),
                       "is_model": c.get("is_model"), "confidence": c.get("confidence")} if c else None}


def resolve_video(data: GinData, ref: str) -> str:
    vids = [r.get("sequence_name") for r in data.by_kind("video")]
    if ref in vids:
        return ref
    r = re.sub(r"[^a-z0-9]", "", ref.lower())
    for v in vids:
        if r and (r in v.lower().replace("_", "") or v.lower().replace("_", "").endswith(r)):
            return v
    keys = {"1919": "USDA1919", "1948": "HOEFLER1948", "hoefler": "HOEFLER1948", "usda film": "USDA1919"}
    for k, v in keys.items():
        if k in ref.lower():
            hit = next((x for x in vids if v in x), None)
            if hit:
                return hit
    m = re.search(r"\b(\d{4})\b", ref)
    if m:
        hit = next((x for x in vids if x.endswith(m.group(1)) or f"_{m.group(1)}" in x), None)
        if hit:
            return hit
    raise LookupError(f"no video record matches '{ref}'. Loaded: {', '.join(vids) or 'none'}")


class Toolbox:
    def __init__(self, data: GinData):
        self.data = data

    def call(self, name: str, args: dict | None, ctx: dict | None = None) -> dict:
        ctx = ctx if ctx is not None else {}
        args = {k: v for k, v in (args or {}).items() if v is not None}
        err = validate_input(name, args)
        if err:
            return {"result": {"error": err}, "cards": [], "ui": [], "is_error": True}
        try:
            out = getattr(self, f"t_{name}")(ctx=ctx, **args)
        except LookupError as e:
            return {"result": {"error": str(e)}, "cards": [], "ui": [], "is_error": True}
        except Exception as e:  # noqa: BLE001
            log.exception("tool %s failed", name)
            return {"result": {"error": f"{type(e).__name__}: {e}"}, "cards": [], "ui": [], "is_error": True}
        out.setdefault("cards", [])
        out.setdefault("ui", [])
        out["result"] = clean_json(out.get("result"))
        return out

    # ------------------------------------------------------------ camera
    def t_camera_overview(self, ctx: dict) -> dict:
        s = self.data.camera_summary()
        return {"result": {**s, "classes": CLASS_LABEL}}

    def t_search_frames(self, ctx: dict, cls: str | None = None, day: str | None = None, label: str = "hand",
                        disagree: str | None = None, limit: int = 12) -> dict:
        limit = max(1, min(int(limit), 60))
        r = self.data.search_frames(cls=cls, day=day, label=label, disagree=disagree, limit=limit)
        frames = [_frame_card(f) for f in r["frames"]]
        desc = " · ".join(x for x in (
            f"{label} label = {CLASS_LABEL.get(norm_class(cls) or '', cls)}" if cls else None,
            f"day {day}" if day else None, f"{disagree} label differs from hand label" if disagree else None) if x)
        title = f"{r['total']} gin-camera frame{'s' if r['total'] != 1 else ''}" + (f" · {desc}" if desc else "")
        ctx["last_frames"] = {"cls": cls, "day": day}
        return {"result": {"total": r["total"], "shown": len(frames), "counts_by_hand_label": r["counts_by_hand_label"],
                           "matching_frames_without_image_on_disk": r["matching_without_image"],
                           "frames": [{k: f[k] for k in ("id", "day", "time", "hand", "usda", "usda_raw", "cosmos")} for f in frames]},
                "cards": [{"type": "frames", "title": title, "frames": frames, "total": r["total"]}] if frames else [],
                "ui": []}

    def t_cosmos_eval(self, ctx: dict) -> dict:
        ev = self.data.eval()
        summ = self.data.cosmos_summary()
        res = {"eval_available": ev["available"], "reason": ev.get("reason"), "n": ev.get("n"),
               "cosmos": ev.get("cosmos"), "usda_model_in_eval": ev.get("usda"),
               "usda_model_all_loaded_frames": ev["usda_all_frames"],
               "cosmos_on_loaded_frames": ev.get("cosmos_live"), "cosmos_sources_on_loaded_frames": ev.get("cosmos_live_sources"),
               "cosmos_attempted_no_output": ev.get("cosmos_attempted_no_output"),
               "cosmos_results": summ["tasks"]}
        cards = []
        cm = (ev.get("cosmos") or {}).get("confusion")
        if ev["available"] and cm and cm.get("n"):
            srcs = (ev.get("cosmos") or {}).get("sources")
            cards.append({"type": "matrix", "title": "Cosmos 3 vs hand labels", **cm,
                          "note": "cache/gin/eval.json" + (f" · sources {json.dumps(srcs)}" if srcs else "")})
        u = ev["usda_all_frames"]
        if u["n"]:
            cards.append({"type": "matrix", "title": "USDA authors' model vs hand labels", **u,
                          "note": "computed from frames.parquet of all loaded frames (PRED_CLASS); ND = not determined"})
        return {"result": res, "cards": cards}

    def t_cosmos_results(self, ctx: dict, task: str | None = None, sequence: str | None = None, limit: int = 20) -> dict:
        rs = [r for r in self.data.cosmos_results() if (not task or r["task"] == task)
              and (not sequence or r.get("sequence_name") == sequence or r.get("clip_id") == sequence)]
        keep = ("task", "clip_id", "sequence_name", "source", "origin", "label", "is_model", "placeholder", "latency_s",
                "class", "confidence", "notes", "text", "step", "equipment", "safety", "change", "prompt", "media_url",
                "source_frame_url", "error")
        return {"result": {"total": len(rs), "by_source": _count(r["source"] for r in rs),
                           "results": [{k: r.get(k) for k in keep if r.get(k) is not None} for r in rs[:max(1, min(limit, 60))]]}}

    # ------------------------------------------------------------ trials
    def t_lint_stats(self, ctx: dict, by: str = "setup", metrics: list[str] | None = None, cultivar: str | None = None,
                     site: str | None = None, setup: int | None = None) -> dict:
        r = self.data.lint_stats(by=by, metrics=metrics, cultivar=cultivar, site=site, trt=setup)
        ms = list(r["metrics"])
        cols = [{"k": "group", "l": "Setup" if by == "setup" else by.replace("_", " ").title()}, {"k": "n", "l": "n lots"}]
        for m in ms:
            info = LINT_METRICS[m]
            cols.append({"k": m, "l": f"{info['label']}{' (' + info['unit'] + ')' if info['unit'] else ''}"})
        rows = []
        for g in r["groups"]:
            row = {"group": g["label"] + (f" · {g['setup']}" if g.get("setup") else ""), "n": g["n_lots"]}
            for m in ms:
                s = g["metrics"][m]
                row[m] = (f"{s['mean']:.{_dig(m)}f} ± {s['sd']:.{_dig(m)}f} (n={s['n']})" if s["sd"] is not None
                          else (f"{s['mean']:.{_dig(m)}f} (n={s['n']})" if s["mean"] is not None else "no data"))
            rows.append(row)
        title = f"Lint-cleaner lots by {by} · {r['n_lots']} lots" + (
            f" · {', '.join(f'{k}={v}' for k, v in r['filters'].items())}" if r["filters"] else "")
        return {"result": r, "cards": [{"type": "table", "title": title, "columns": cols, "rows": rows,
                                        "note": "mean ± sd; " + r["note"]}],
                "ui": []}

    def t_plastic_stats(self, ctx: dict, by: list[str] | None = None, machine: str | None = None,
                        plastic: str | None = None, size: str | None = None) -> dict:
        r = self.data.plastic_stats(by=by, machine=machine, plastic=plastic, size=size)
        # loss means are only shown per treatment: pooled over GLCC airflows they would hide a 3-75 lb/bale spread
        show_loss = "treatment" in r["by"] or "airflow" in r["by"]
        cols = [{"k": b, "l": b.title()} for b in r["by"]] + [
            {"k": "n", "l": "n runs"}, {"k": "pct", "l": "% plastic removed (mean ± sd)"},
            {"k": "range", "l": "min–max"}] + ([{"k": "loss", "l": "seed cotton lost, lb/bale"}] if show_loss else [])
        rows = []
        for g in r["groups"]:
            p, lo = g["pct_removed"], g["seed_cotton_lost_lb_bale"]
            rows.append({**g["key"], "n": g["n"],
                         "pct": f"{p['mean']:.1f} ± {p['sd']:.1f}" if p["sd"] is not None else f"{p['mean']}",
                         "range": f"{p['min']:.0f}–{p['max']:.0f}" if p["n"] else "",
                         "loss": f"{lo['mean']:.1f} (n={lo['n']})" if lo["n"] else "not measured"})
        return {"result": r, "cards": [
            {"type": "table", "title": f"Plastic-removal runs by {' × '.join(r['by'])} · {r['n_runs']} runs", "columns": cols,
             "rows": rows, "note": "Source: USDA-ARS plastic-extraction trials (public domain)."},
            {"type": "note", "level": "warn", "text": r["loss"]["text"]}]}

    # ------------------------------------------------------------ videos
    def t_list_videos(self, ctx: dict) -> dict:
        vids = self.data.videos()
        miss = self.data.missing_videos()
        res = [{"sequence_name": v["sequence_name"], "title": v.get("title"), "year": v.get("year"),
                "duration_s": v.get("duration_s"), "license": v["source"].get("license"),
                "internal_only": v["source"].get("internal_only"), "scene": v.get("scene"),
                "curated_clips": len(v["clips"]), "kept_clips": sum(1 for c in v["clips"] if c.get("kept")),
                "cosmos_descriptions": len(v["descriptions"]), "what_ifs": len(v["what_ifs"]),
                "playable": bool(v.get("video_url"))} for v in vids]
        return {"result": {"videos": res, "not_downloaded": [m["sequence_name"] for m in miss]},
                "cards": [{"type": "table", "title": f"{len(vids)} video records" + (f" · {len(miss)} not downloaded" if miss else ""),
                           "columns": [{"k": "sequence_name", "l": "Record"}, {"k": "year", "l": "Year"},
                                       {"k": "license", "l": "Licence"}, {"k": "curated_clips", "l": "Curated clips"},
                                       {"k": "cosmos_descriptions", "l": "Cosmos descr."}],
                           "rows": res}] if res else []}

    def t_describe_video(self, ctx: dict, sequence: str) -> dict:
        seq = resolve_video(self.data, sequence)
        v = next(x for x in self.data.videos() if x["sequence_name"] == seq)
        ctx["last_video"] = seq
        res = {"sequence_name": seq, "title": v.get("title"), "year": v.get("year"), "duration_s": v.get("duration_s"),
               "scene_from_source": v.get("scene"), "license": v["source"].get("license"),
               "internal_only": v["source"].get("internal_only"), "attribution": v["source"].get("attribution"),
               "curated_clips": [{k: c.get(k) for k in ("clip_id", "t0_s", "t1_s", "kept", "caption", "caption_model")}
                                 for c in v["clips"]],
               "cosmos_descriptions": [{k: d.get(k) for k in ("clip_id", "text", "step", "equipment", "safety", "source",
                                                              "label", "is_model")} for d in v["descriptions"]],
               "what_ifs": [{k: w.get(k) for k in ("change", "prompt", "source", "label", "placeholder", "media_url")}
                            for w in v["what_ifs"]]}
        card = {"type": "video", "title": f"{v.get('title') or seq}", "sequence_name": seq, "video_url": v.get("video_url"),
                "poster_url": v.get("poster_url"), "year": v.get("year"), "license": v["source"].get("license"),
                "internal_only": v["source"].get("internal_only"), "scene": v.get("scene")}
        return {"result": res, "cards": [card], "ui": [{"action": "show", "tab": "videos", "sequence": seq}]}

    def t_data_sources(self, ctx: dict) -> dict:
        return {"result": {"sources": [{k: s.get(k) for k in ("id", "title", "authors", "license", "internal_only", "url",
                                                              "doi", "records")} for s in self.data.sources()]}}

    def t_show_item(self, ctx: dict, tab: str, cls: str | None = None, day: str | None = None,
                    sequence: str | None = None, trial: str | None = None) -> dict:
        ui = {"action": "show", "tab": tab}
        if cls:
            ui["cls"] = norm_class(cls)
        if day:
            ui["day"] = day.replace("CAM_", "")
        if sequence:
            ui["sequence"] = (resolve_video(self.data, sequence) if tab == "videos" else
                              self.data.resolve_session(sequence) if tab == "replay" else sequence)
        if trial:
            ui["trial"] = trial
        return {"result": {"shown": ui}, "ui": [ui]}


    # ------------------------------------------------------------ GinSim sessions (SIMULATED signals)
    def t_list_sessions(self, ctx: dict) -> dict:
        ss = self.data.sessions()
        res = [{"sequence_name": s["sequence_name"], "scenario": s.get("scenario"), "duration_s": s.get("duration_s"),
                "real_video": s.get("video_seq"), "video_t0_s": s.get("video_t0_s"), "playable": bool(s.get("video_url")),
                "anomalies": s["anomaly_counts"], "explained_by_cosmos3": s["n_explained_model"],
                "explanations_any_source": s["n_explained"], "fixture": bool(s.get("fixture"))} for s in ss]
        rows = [{"seq": r["sequence_name"], "scenario": r["scenario"] or "", "dur": f"{r['duration_s']:g} s" if r["duration_s"] else "—",
                 "video": r["real_video"] or "no footage",
                 "anom": ", ".join(f"{anomaly_info(k)['label']} ×{v}" for k, v in r["anomalies"].items()) or "none"} for r in res]
        return {"result": {"simulated": True, "note": SIM_NOTE, "sessions": res},
                "cards": [{"type": "table", "title": f"{len(res)} GinSim sessions · SIMULATED signals, real archival footage",
                           "columns": [{"k": "seq", "l": "Session"}, {"k": "scenario", "l": "Scenario"}, {"k": "dur", "l": "Length"},
                                       {"k": "video", "l": "Real footage"}, {"k": "anom", "l": "Anomalies"}],
                           "rows": rows, "note": SIM_NOTE}] if res else []}

    def _event_brief(self, seq: str, e: dict) -> dict:
        return {"sequence_name": seq, "index": e["index"], "type": e.get("type"), "label": e["label"],
                "t_start": e.get("t_start"), "t_end": e.get("t_end"), "severity": e.get("severity"),
                "signals": e.get("signals"), "ground_truth_note": e.get("note"),
                "simulated_signal_stats": e.get("signal_stats") or {},
                "has_real_camera_frame": bool((e.get("camera_frame_info") or {}).get("url")),
                "explanations": [{"source": r["source"], "label": r["label"], "is_model": r["is_model"]}
                                 for r in e.get("explanations") or []]}

    def t_session_anomalies(self, ctx: dict, seq: str | None = None, type: str | None = None) -> dict:  # noqa: A002
        seqs = [self.data.resolve_session(seq)] if seq else self.data.session_names()
        evs = []
        for sq in seqs:
            for e in self.data.session(sq)["events"]:
                if not type or e.get("type") == type:
                    evs.append(self._event_brief(sq, e))
        rows = [{"seq": e["sequence_name"], "i": e["index"], "type": e["label"],
                 "win": f"{_f(e['t_start'])}–{_f(e['t_end'])} s", "sev": e.get("severity") or "—",
                 "cosmos": ", ".join(x["label"] for x in e["explanations"]) or "not explained yet"} for e in evs]
        title = (f"{len(evs)} {anomaly_info(type)['label'].lower() if type else 'anomaly'} window{'s' if len(evs) != 1 else ''}"
                 f"{' in ' + seqs[0] if seq else f' in {len(seqs)} sessions'} · SIMULATED signals")
        cards = [{"type": "table", "title": title, "columns": [
            {"k": "seq", "l": "Session"}, {"k": "i", "l": "#"}, {"k": "type", "l": "Anomaly"},
            {"k": "win", "l": "Window"}, {"k": "sev", "l": "Severity"}, {"k": "cosmos", "l": "Cosmos 3 explain"}],
            "rows": rows, "note": "Ground truth from GinSim events.jsonl; signals simulated."}] if evs else []
        real = [f for f in (self._frame_of(e) for e in evs) if f and f.get("url")]
        frames = [{"id": f.get("image"), "url": f["url"], "day": f.get("day"), "time": f.get("time"),
                   "hand": f.get("hand") or "plastic", "usda": f.get("usda"), "usda_raw": f.get("usda_raw"), "cosmos": None}
                  for f in real]
        if frames:
            cards.append({"type": "frames", "title": f"Real USDA gin-camera frames (hand label Plastic) attached to these events · "
                                                     "not captured with the simulated signals", "frames": frames, "total": len(frames)})
        return {"result": {"simulated": True, "note": SIM_NOTE, "sessions_searched": len(seqs), "events": evs}, "cards": cards}

    def _frame_of(self, ev: dict) -> dict | None:
        if not ev.get("has_real_camera_frame"):
            return None
        e = self.data.session(ev["sequence_name"])["events"][ev["index"]]
        return e.get("camera_frame_info")

    def t_explain_anomaly(self, ctx: dict, seq: str, event: int) -> dict:
        sq = self.data.resolve_session(seq)
        d = self.data.session(sq)
        if not 0 <= int(event) < len(d["events"]):
            raise LookupError(f"{sq} has {len(d['events'])} events (index 0-{len(d['events']) - 1})")
        e = d["events"][int(event)]
        exps = [{k: r.get(k) for k in ("source", "origin", "label", "is_model", "placeholder", "text", "cause",
                                         "operator_check", "visible_in_footage", "confidence", "latency_s", "model", "error")}
                for r in e.get("explanations") or []]
        cf = e.get("camera_frame_info")
        res = {**self._event_brief(sq, e), "simulated": True, "note": SIM_NOTE, "video_note": d["video_note"],
               "real_video": d.get("video_seq"), "explanations": exps,
               "real_camera_frame": ({k: cf.get(k) for k in ("image", "url", "hand", "usda", "day", "note")} if cf else None)}
        ctx["last_session"] = sq
        card = {"type": "event", "sequence_name": sq, "event": {k: e.get(k) for k in (
            "index", "type", "label", "color", "t_start", "t_end", "severity", "note", "signal_stats", "signals")},
            "explanations": e.get("explanations") or [], "camera_frame": cf, "video_note": d["video_note"]}
        return {"result": res, "cards": [card]}

    def t_show_session(self, ctx: dict, seq: str, t: float | None = None) -> dict:
        sq = self.data.resolve_session(seq)
        ui = {"action": "show", "tab": "replay", "sequence": sq, **({"t": float(t)} if t is not None else {})}
        ctx["last_session"] = sq
        return {"result": {"shown": ui}, "ui": [ui]}


def _f(v: Any, d: int = 1) -> str:
    return "?" if v is None else f"{float(v):.{d}f}"


def _count(it) -> dict:
    out: dict[str, int] = {}
    for x in it:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def _sd(v: Any, d: int) -> str:
    return "n/a" if v is None else f"{float(v):.{max(d, 1)}f}"


def _dig(m: str) -> int:
    return {"length_in": 3, "neps": 0, "neps_before": 0, "ginrate_bph": 2}.get(m, 1)


def _summary(name: str, out: dict) -> str:
    r = out.get("result") or {}
    if out.get("is_error"):
        return str(r.get("error", "error"))
    if name == "search_frames":
        return f"{r.get('total')} frames"
    if name == "camera_overview":
        return f"{r.get('n_frames')} frames · {r.get('n_days')} days"
    if name == "cosmos_eval":
        return "eval.json loaded" if r.get("eval_available") else "no eval.json yet"
    if name == "cosmos_results":
        return f"{r.get('total')} results"
    if name == "lint_stats":
        return f"{r.get('n_lots')} lots · {len(r.get('groups') or [])} groups"
    if name == "plastic_stats":
        return f"{r.get('n_runs')} runs · loss measured in {(r.get('loss') or {}).get('measured')}"
    if name == "list_videos":
        return f"{len(r.get('videos') or [])} videos"
    if name == "describe_video":
        return str(r.get("sequence_name"))
    if name == "data_sources":
        return f"{len(r.get('sources') or [])} sources"
    if name == "show_item":
        return f"opened {(r.get('shown') or {}).get('tab')}"
    if name == "list_sessions":
        return f"{len(r.get('sessions') or [])} sessions (simulated)"
    if name == "session_anomalies":
        return f"{len(r.get('events') or [])} anomalies (simulated)"
    if name == "explain_anomaly":
        return f"{r.get('sequence_name')} #{r.get('index')} · {len(r.get('explanations') or [])} explanations"
    if name == "show_session":
        sh = r.get("shown") or {}
        return f"opened replay {sh.get('sequence')}" + (f" @ {sh['t']:.1f} s" if sh.get("t") is not None else "")
    return "ok"


# =============================================================================== agents
@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ctx: dict = field(default_factory=dict)
    claude_messages: list = field(default_factory=list)
    created: float = field(default_factory=time.time)


class BaseAgent:
    name = "base"
    label = "Agent"

    def __init__(self, toolbox: Toolbox):
        self.tb = toolbox

    async def run_tool(self, session: Session, name: str, args: dict, tool_id: str | None = None):
        tool_id = tool_id or uuid.uuid4().hex[:8]
        yield {"type": "tool_start", "id": tool_id, "name": name, "input": args}
        out = await asyncio.to_thread(self.tb.call, name, args, session.ctx)
        for c in out.get("cards", []):
            yield {"type": "card", "card": c}
        for a in out.get("ui", []):
            yield {"type": "ui", **a}
        yield {"type": "tool_end", "id": tool_id, "name": name, "ok": not out.get("is_error"),
               "summary": _summary(name, out)}
        yield ("__result__", out)

    async def run(self, session: Session, text: str) -> AsyncIterator[dict]:  # pragma: no cover - abstract
        raise NotImplementedError
        yield {}


async def _stream_text(text: str, delay: float = 0.0) -> AsyncIterator[dict]:
    for chunk in re.findall(r"\S+\s*|\s+", text):
        yield {"type": "text", "delta": chunk}
        if delay:
            await asyncio.sleep(delay)


# ------------------------------------------------------------------------------- demo prompts
def demo_prompts(data: GinData) -> list[dict]:
    """The suggested prompts, each answerable from the loaded data (the scripted agent answers all of them)."""
    kc = data.kind_counts()
    out = []
    if kc.get("gin_session"):
        evs = [e for s in data.sessions() for e in s["events_brief"]]
        types = [e["type"] for e in evs]
        first = "gin_stand_choke" if "gin_stand_choke" in types else (types[0] if types else None)
        if first:
            lab = anomaly_info(first)["label"].lower()
            out.append({"label": f"Show the {lab} and what caused it" if first != "gin_stand_choke"
                        else "Show the gin-stand choke and what caused it",
                        "hint": "Gin replay · SIMULATED signals · Cosmos 3 explain"})
        out.append({"label": "Which sessions had plastic contamination?" if "plastic_contamination" in types
                    else "Which GinSim sessions had anomalies?", "hint": "GinSim ground truth · real USDA frame"})
    if kc.get("camera_day"):
        out.append({"label": "How well does Cosmos 3 spot plastic on the gin camera, vs the USDA model?",
                    "hint": "Cosmos 3 eval · confusion matrix"})
        cam = data.camera_summary()
        if cam["image_counts"].get("plastic"):
            out.append({"label": "Show me plastic frames from the gin camera", "hint": "Mosaico · camera frames"})
        else:
            day = next((d for d in cam["days"] if d["n_images"]), None)
            if day:
                out.append({"label": f"Show me the gin-camera frames from {day['day']}", "hint": "Mosaico · camera frames"})
    if kc.get("lint_lot"):
        out.append({"label": "Which lint-cleaner setup gave the best length uniformity?", "hint": "84 lots · n per setup"})
        out.append({"label": "Does cultivar matter for neps?", "hint": "Lint lots by cultivar"})
    if kc.get("plastic_run"):
        out.append({"label": "Which machine removes the most plastic, and at what size?", "hint": "135 runs · machine × size"})
        out.append({"label": "How much seed cotton does the GLCC lose with the plastic?", "hint": "Honest caveat"})
    vids = data.by_kind("video")
    if vids:
        v = next((x for x in vids if x.get("source_id") == "usda_film_1919"), vids[0])
        out.append({"label": f"What does the {_vid_name(v)} show?",
                    "hint": "Curator captions · Cosmos 3 describe"})
    if kc.get("video") or kc.get("camera_day"):
        out.append({"label": "What if module wrap tears into the cotton?", "hint": "Cosmos 3 what-if results"})
    return out


def _vid_name(v: dict) -> str:
    sid = v.get("source_id")
    return {"usda_film_1919": "1919 USDA film", "hoefler_film_1948": "1948 Hoefler film",
            "usda_nrcs_harvest_2020": f"NRCS harvest clip {str(v.get('sequence_name', '')).split('_')[-1]}"}.get(
        sid, str(v.get("sequence_name", "video")))


# ------------------------------------------------------------------------------- scripted
class ScriptedAgent(BaseAgent):
    """Deterministic router over the same tools; every number in the reply is computed from the tool results."""
    name = "scripted"
    label = "Scripted (no LLM)"

    def __init__(self, toolbox: Toolbox, delay: float | None = None):
        super().__init__(toolbox)
        self.delay = float(os.environ.get("COPILOT_SCRIPT_DELAY", "0.008")) if delay is None else delay

    _SESSION_Q = re.compile(r"\bsessions?\b|replay|chok|ginsim|simulat|anomal|over.?dr|idle.?run|overload|"
                            r"high.?moisture|air.?knife|what caused|\bsim[_ ]?\d+")
    _TYPE_Q = (("gin_stand_choke", r"chok"), ("plastic_contamination", r"plastic"), ("high_moisture", r"high.?moisture|\bwet\b"),
               ("over_drying", r"over.?dr|too dry"), ("idle_running", r"idle"), ("lint_cleaner_overload", r"overload|lint.?cleaner"))

    def session_route(self, t: str, ctx: dict) -> list[tuple[str, dict]]:
        data = self.tb.data
        ss = data.sessions()
        if not ss:
            return [("list_sessions", {})]
        typ = next((k for k, pat in self._TYPE_Q if re.search(pat, t)), None)
        m = re.search(r"\bsim[_ ]?0*(\d+)|session\s+#?0*(\d+)", t)
        seq = None
        if m:
            try:
                seq = data.resolve_session(m.group(1) or m.group(2))
            except LookupError:
                seq = None
        if re.search(r"\bwhich\b|\blist\b|how many|\ball\b|any session", t):
            if typ or seq or re.search(r"anomal|event|problem|fault", t):
                plan = [("session_anomalies", {k: v for k, v in (("type", typ), ("seq", seq)) if v})]
                hit = next(((x["sequence_name"], e) for x in ss if not seq or x["sequence_name"] == seq
                            for e in x["events_brief"] if not typ or e["type"] == typ), None)
                if hit:
                    plan.append(("show_session", {"seq": hit[0], "t": round(max(0.0, float(hit[1].get("t_start") or 0) - 2.0), 1)}))
                return plan
            return [("list_sessions", {}), ("show_item", {"tab": "replay"})]
        if typ or re.search(r"what caused|explain|why|cause", t):
            cands = [(s["sequence_name"], e) for s in ss if not seq or s["sequence_name"] == seq for e in s["events_brief"]
                     if not typ or e["type"] == typ]
            if not cands:
                return [("session_anomalies", {k: v for k, v in (("type", typ), ("seq", seq)) if v})]
            explained = {s["sequence_name"]: s["n_explained_model"] for s in ss}
            sq, e = sorted(cands, key=lambda c: -explained.get(c[0], 0))[0] if not seq else cands[0]
            t0 = round(max(0.0, float(e.get("t_start") or 0) - 3.0), 1)
            return [("explain_anomaly", {"seq": sq, "event": e["index"]}), ("show_session", {"seq": sq, "t": t0})]
        if seq:
            return [("session_anomalies", {"seq": seq}), ("show_session", {"seq": seq})]
        return [("list_sessions", {}), ("show_item", {"tab": "replay"})]

    def route(self, text: str, ctx: dict) -> list[tuple[str, dict]]:
        t = text.lower()
        if self._SESSION_Q.search(t):
            return self.session_route(t, ctx)
        cls = next((c for c, pat in (("plastic", r"plastic"), ("empty_tray", r"empty"), ("hand", r"\bhands?\b|hand in view|\bhie\b"),
                                     ("cotton", r"cotton frames|clean cotton|frames? of cotton")) if re.search(pat, t)), None)
        day = re.search(r"(20\d\d-\d\d-\d\d)", t)
        if re.search(r"what.?if|generat|tear|module wrap", t):
            return [("cosmos_results", {"task": "what_if"}), ("show_item", {"tab": "videos"})]
        if re.search(r"\b(sources?|licen[cs]e|credits?|attribution)\b", t):
            return [("data_sources", {})]
        if re.search(r"accura|confusion|how well|spot|eval|vs\.? the usda|compare.*model|cosmos.*(classif|label)", t):
            return [("cosmos_eval", {}), ("show_item", {"tab": "camera"})]
        if re.search(r"disagree|wrong|miss(ed|es)?|mistake", t) and re.search(r"usda|model|frame|camera", t):
            return [("search_frames", {"disagree": "cosmos" if "cosmos" in t else "usda", "limit": 12})]
        if re.search(r"frames?|camera|images?|photos?|pictures?", t) and not re.search(r"film|video|clip", t):
            args: dict[str, Any] = {"limit": 12}
            if cls:
                args["cls"] = cls
            if day:
                args["day"] = day.group(1)
            ui = {"tab": "camera", **({"cls": cls} if cls else {}), **({"day": day.group(1)} if day else {})}
            return [("search_frames", args), ("show_item", ui)]
        if re.search(r"seed.?cotton (loss|lost)|lose|loss|lost", t):
            return [("plastic_stats", {"by": ["treatment"]}), ("show_item", {"tab": "trials", "trial": "plastic"})]
        if re.search(r"plastic|glcc|stick machine|cylinder|remov", t):
            by = ["machine", "size"]
            if re.search(r"airflow|treatment", t):
                by = ["treatment"]
            elif re.search(r"type|bag|wrap|ply", t) and "size" not in t:
                by = ["machine", "plastic"]
            return [("plastic_stats", {"by": by}), ("show_item", {"tab": "trials", "trial": "plastic"})]
        if re.search(r"uniformity|neps?\b|length|lint|cultivar|setup|turnout|short fiber|leaf", t):
            metric = ("neps" if re.search(r"\bneps?\b", t) else "length_in" if re.search(r"\blength\b(?! uniformity)", t)
                      and "uniformity" not in t else "turnout_pct" if "turnout" in t else "sfc_w" if "short fiber" in t
                      else "leaf" if "leaf" in t else "uniformity")
            by = "cultivar" if "cultivar" in t or "variety" in t else "site" if re.search(r"\bsites?\b|state", t) else "setup"
            metrics = [metric] + (["uniformity_before"] if metric == "uniformity" else ["neps_before"] if metric == "neps" else [])
            return [("lint_stats", {"by": by, "metrics": metrics}), ("show_item", {"tab": "trials", "trial": "lint"})]
        if re.search(r"film|video|clip|1919|1948|nrcs|harvest|module|hoefler|show\b", t):
            m = re.search(r"(1919|1948|nrcs[ _]?\d{4}|\b\d{4}\b)", t)
            if m:
                try:
                    seq = resolve_video(self.tb.data, m.group(1))
                    return [("describe_video", {"sequence": seq})]
                except LookupError:
                    pass
            return [("list_videos", {}), ("show_item", {"tab": "videos"})]
        return []

    async def run(self, session: Session, text: str) -> AsyncIterator[dict]:
        plan = self.route(text, session.ctx)
        if not plan:
            async for e in _stream_text(self.help_text(), self.delay):
                yield e
            yield {"type": "done"}
            return
        results: list[tuple[str, dict, dict]] = []
        for name, args in plan:
            out: dict = {}
            async for ev in self.run_tool(session, name, args):
                if isinstance(ev, tuple):
                    out = ev[1]
                else:
                    yield ev
            results.append((name, args, out))
            if out.get("is_error"):
                break
        async for e in _stream_text(self.narrate(text, results), self.delay):
            yield e
        yield {"type": "done"}

    def help_text(self) -> str:
        ps = demo_prompts(self.tb.data)
        if not ps:
            return ("No GinWorld records are loaded yet (generated/ is empty), so there is nothing I can answer from data. "
                    "Run `python -m gin.run_pipeline` or point GIN_DATA_DIR at a data folder.")
        return ("I answer from the loaded GinWorld data only (scripted mode, no LLM). Try: "
                + ", ".join(f"**{p['label']}**" for p in ps[:5]) + ".")

    # ------------------------------------------------------------ narration (numbers from results only)
    def narrate(self, text: str, results: list[tuple[str, dict, dict]]) -> str:
        for name, _, out in results:
            if out.get("is_error"):
                return f"I couldn't run **{name}**: {(out.get('result') or {}).get('error')}."
        by = {n: o.get("result") or {} for n, _, o in results}
        parts: list[str] = []
        if "list_sessions" in by:
            parts.append(_narrate_sessions(by["list_sessions"]))
        if "session_anomalies" in by:
            a = next(a for n, a, _ in results if n == "session_anomalies")
            parts.append(_narrate_anomalies(by["session_anomalies"], a))
        if "explain_anomaly" in by:
            parts.append(_narrate_explain(by["explain_anomaly"]))
        if "cosmos_eval" in by:
            parts.append(_narrate_eval(by["cosmos_eval"]))
        if "search_frames" in by:
            r, a = by["search_frames"], next(a for n, a, _ in results if n == "search_frames")
            parts.append(_narrate_frames(r, a))
        if "lint_stats" in by:
            parts.append(_narrate_lint(by["lint_stats"]))
        if "plastic_stats" in by:
            parts.append(_narrate_plastic(by["plastic_stats"], loss_focus=bool(re.search(r"loss|lose|lost", text.lower()))))
        if "cosmos_results" in by:
            parts.append(_narrate_whatif(by["cosmos_results"], text))
        if "list_videos" in by:
            parts.append(_narrate_videos(by["list_videos"]))
        if "describe_video" in by:
            parts.append(_narrate_video(by["describe_video"]))
        if "data_sources" in by:
            ss = by["data_sources"]["sources"]
            parts.append("**Data sources** (all real, public):\n" + "\n".join(
                f"- **{s['title']}** — {s['authors']} · {s['license']}{' · **internal use only**' if s['internal_only'] else ''}"
                f" · {s['records']} record{'s' if s['records'] != 1 else ''} loaded" for s in ss))
        return "\n\n".join(p for p in parts if p)


def _pct(v: Any, d: int = 1) -> str:
    return "n/a" if v is None else f"{100 * float(v):.{d}f} %"


# ------------------------------------------------------------------------------- GinSim narration (SIMULATED numbers)
_SIM_FOOT = ("_All signal values here are **simulated** (GinSim, for illustration); the footage in the Gin replay is real "
             "archival film that was **not** recorded with these signals._")


def _stat_line(col: str, st: dict) -> str:
    info = signal_info(col)
    d, u = info["d"], f" {info['unit']}" if info["unit"] else ""
    if info.get("binary"):
        return f"- {info['label']}: {'on' if (st.get('max') or 0) >= 1 else 'off'} in the window (simulated)"
    base = st.get("baseline_mean")
    up = base is None or (st.get("mean") is not None and st["mean"] >= base)
    v = st.get("max") if up else st.get("min")
    return (f"- {info['label']}: {'peaks at' if up else 'drops to'} **{v:.{d}f}{u}** (simulated)"
            + (f", vs a mean of {base:.{d}f}{u} in the rest of the session" if base is not None else ""))


def _explain_label(x: dict) -> str:
    return x.get("label") or x.get("source") or "unknown source"


def _narrate_sessions(r: dict) -> str:
    ss = r.get("sessions") or []
    if not ss:
        return ("**No GinSim sessions are loaded** (generated/ has no SIM_* records yet), so there is no replay to show. "
                "`python -m gin.sim` writes them (simulated signals paired with the real video records).")
    lines = [f"**{len(ss)} GinSim session{'s' if len(ss) != 1 else ''}** — **simulated** signals, each paired with real archival footage:"]
    for x in ss:
        an = ", ".join(f"{anomaly_info(k)['label']} ×{v}" for k, v in (x.get("anomalies") or {}).items()) or "no anomalies"
        lines.append(f"- `{x['sequence_name']}` ({_f(x.get('duration_s'), 0)} s, footage {x.get('real_video') or 'none'}): "
                     f"{x.get('scenario') or ''} · {an} · {x.get('explained_by_cosmos3', 0)} explained by Cosmos 3")
    lines.append("\n" + _SIM_FOOT)
    return "\n".join(lines)


def _narrate_anomalies(r: dict, a: dict) -> str:
    evs = r.get("events") or []
    what = anomaly_info(a["type"])["label"].lower() if a.get("type") else "anomaly"
    where = f"in `{a['seq']}`" if a.get("seq") else f"in the {r.get('sessions_searched', 0)} loaded GinSim sessions"
    if not evs:
        return f"**No {what} window** {where}. The GinSim ground truth has none, so there is nothing to show."
    seqs = list(dict.fromkeys(e["sequence_name"] for e in evs))
    if a.get("type") and not a.get("seq"):
        head = (f"**{len(seqs)} session{'s' if len(seqs) != 1 else ''} had {what}** ({len(evs)} window{'s' if len(evs) != 1 else ''}, "
                f"GinSim ground truth on **simulated** signals): " + ", ".join(f"`{s}`" for s in seqs) + ".")
    else:
        head = f"**{len(evs)} {what} window{'s' if len(evs) != 1 else ''}** {where} (GinSim ground truth on **simulated** signals):"
    lines = [head]
    for e in evs:
        exps = e.get("explanations") or []
        model = [x for x in exps if x.get("is_model")]
        ex = (f"Cosmos 3 explanation ({_explain_label(model[0])})" if model else
              f"no Cosmos 3 explanation, only {_explain_label(exps[0])}" if exps else "not explained by Cosmos 3 yet")
        lines.append(f"- `{e['sequence_name']}` #{e['index']} {e['label']} at {_f(e.get('t_start'))}–{_f(e.get('t_end'))} s"
                     f" (severity {e.get('severity') or 'n/a'}): {e.get('ground_truth_note') or ''} · {ex}"
                     + (" · real USDA camera frame attached" if e.get("has_real_camera_frame") else ""))
    if any(e.get("has_real_camera_frame") for e in evs):
        lines.append("\nThe camera frame at each plastic event is a **real USDA gin-camera image** hand-labelled Plastic, "
                     "attached for illustration — it was not taken at that moment.")
    lines.append("\n" + _SIM_FOOT)
    return "\n".join(lines)


def _narrate_explain(r: dict) -> str:
    lines = [f"**{r.get('label')} in `{r.get('sequence_name')}` at {_f(r.get('t_start'))}–{_f(r.get('t_end'))} s** "
             f"(event #{r.get('index')}, severity {r.get('severity') or 'n/a'}) — the replay is open at that moment."]
    if r.get("ground_truth_note"):
        lines.append(f"\n**What GinSim injected (ground truth):** {r['ground_truth_note']}")
    st = r.get("simulated_signal_stats") or {}
    if st:
        lines.append("\n**Simulated signals in the window:**")
        lines += [_stat_line(c, v) for c, v in st.items()]
    exps = r.get("explanations") or []
    model = [x for x in exps if x.get("is_model")]
    if model:
        x = model[0]
        lines.append(f"\n**Cosmos 3 explanation** [{_explain_label(x)}]: {x.get('text') or '(no text in the result)'}")
        if x.get("cause"):
            lines.append(f"- Likely cause: {x['cause'] if isinstance(x['cause'], str) else '; '.join(map(str, x['cause']))}")
        if x.get("operator_check"):
            oc = x["operator_check"]
            lines.append(f"- What to check: {oc if isinstance(oc, str) else '; '.join(map(str, oc))}")
    else:
        lines.append("\n**No Cosmos 3 explanation for this window yet**"
                     + (f"; the cache only holds {', '.join(_explain_label(x) for x in exps)}"
                        + (f": \"{exps[0]['text']}\" (not a Cosmos 3 result)" if exps[0].get("text") else "") if exps else
                        " (`gin.cosmos warm --limit-explain` has not reached it)") + ".")
    lines.append("\n**What caused it:** in this simulation, GinSim injected the anomaly "
                 + ("described in the ground-truth note" if r.get("ground_truth_note") else f"of type {r.get('type')}")
                 + " and the simulated signals follow from it. "
                 + ("The Cosmos 3 explanation above is the model's reading of the real footage plus the simulated signal "
                    "summary. " if model else "")
                 + "A real root cause at a gin would need real sensor data.")
    cf = r.get("real_camera_frame")
    if cf and cf.get("url"):
        lines.append(f"\nAttached: a **real USDA gin-camera frame** ({cf.get('image')}, hand label Plastic) — {cf.get('note') or ''}")
    lines.append("\n" + _SIM_FOOT)
    return "\n".join(lines)


def _narrate_eval(r: dict) -> str:
    out = []
    cos = r.get("cosmos") or {}
    if r.get("eval_available") and cos.get("confusion"):
        cm = cos["confusion"]
        srcs = cos.get("sources")
        out.append(f"**Cosmos 3 vs the hand labels: {_pct(cos.get('accuracy'))} accuracy on n = {cm['n']} frames** "
                   f"(cache/gin/eval.json{', sources ' + ', '.join(f'{k}: {v}' for k, v in srcs.items()) if isinstance(srcs, dict) else ''}).")
        pc = cm.get("per_class", {}).get("plastic", {})
        if pc.get("n"):
            out.append(f"- Plastic frames: recall {_pct(pc.get('recall'))} (n = {pc['n']}).")
        if isinstance(srcs, dict) and any(k in ("heuristic-fallback", "placeholder") for k in srcs):
            out.append("- Some of these labels are **heuristic-fallback, not Cosmos 3**: read the matrix with that in mind.")
        um = (r.get("usda_model_in_eval") or {})
        if um.get("accuracy") is not None:
            out.append(f"- USDA authors' model on the same frames: {_pct(um.get('accuracy'))}.")
    else:
        out.append("**There is no Cosmos 3 evaluation yet**, so I can't say how well Cosmos 3 spots plastic. "
                   + (r.get("reason") or ""))
        no = r.get("cosmos_attempted_no_output") or {}
        if no:
            out.append(f"- {sum(no.values())} frames were sent to the Reasoner but got no model output "
                       f"({', '.join(f'{k}: {v}' for k, v in no.items())}); they are not counted.")
        live = r.get("cosmos_on_loaded_frames")
        if live and live.get("n"):
            src = r.get("cosmos_sources_on_loaded_frames") or {}
            out.append(f"- {live['n']} loaded frames do have a cached classification ({', '.join(f'{k}: {v}' for k, v in src.items())}); "
                       f"they agree with the hand label on {_pct(live.get('accuracy'))}."
                       + (" These are **not** Cosmos 3 results." if not any(k in ("cosmos3-local", "nim", "cache") for k in src) else ""))
    u = r.get("usda_model_all_loaded_frames") or {}
    if u.get("n"):
        pc = (u.get("per_class") or {}).get("plastic") or {}
        out.append(f"\n**USDA authors' model (PRED_CLASS) vs hand labels on all {u['n']} loaded frames:** "
                   f"{_pct(u.get('accuracy'))} agreement"
                   + (f", {u['not_determined']} frames not determined (ND)" if u.get("not_determined") else "") + "."
                   + (f" Plastic recall {_pct(pc.get('recall'))} (n = {pc['n']})." if pc.get("n") else
                      " None of the loaded frames is hand-labelled Plastic, so plastic recall can't be measured on them."))
    return "\n".join(out)


def _narrate_frames(r: dict, a: dict) -> str:
    n = r.get("total", 0)
    what = CLASS_LABEL.get(norm_class(a.get("cls")) or "", "")
    if not n:
        lab = {"usda": "USDA-model", "cosmos": "Cosmos 3"}.get(a.get("label", ""), "hand")
        miss = r.get("matching_frames_without_image_on_disk") or 0
        if miss:
            return (f"**{miss} frame{'s' if miss != 1 else ''}** match" + (f" (hand label {what})" if what else "")
                    + (f" on {a['day']}" if a.get("day") else "") + ", but none of their images is on disk in this "
                    "data folder (only the labels were ingested), so there is nothing to show. Fetching more images "
                    "(`python -m gin.fetch --max-images N`) would fix that.")
        return (f"No loaded gin-camera frame has the {lab} label **{what or a.get('cls')}**"
                + (f" on {a['day']}" if a.get("day") else "") + ". The data has none to show." if a.get("cls") else
                "No frames match that filter.")
    counts = r.get("counts_by_hand_label") or {}
    s = f"**{n} {what.lower() + ' ' if what else ''}frame{'s' if n != 1 else ''}**" + (f" on {a['day']}" if a.get("day") else "")
    if a.get("disagree"):
        s += f" where the {'USDA model' if a['disagree'] == 'usda' else 'Cosmos 3'} label differs from the hand label"
    s += f" — first {r.get('shown')} above; the Gin camera tab shows them all."
    if not a.get("cls"):
        s += " By hand label: " + ", ".join(f"{CLASS_LABEL[c]} {k}" for c, k in counts.items() if k) + "."
    with_c = sum(1 for f in r.get("frames", []) if f.get("cosmos"))
    s += (f"\n\n{with_c} of the shown frames have a Cosmos 3 label (source shown on each card)." if with_c else
          "\n\nNone of the shown frames has a Cosmos 3 classification yet.")
    return s


def _narrate_lint(r: dict) -> str:
    ms = list(r["metrics"])
    m = ms[0]
    info = r["metrics"][m]
    gs = [g for g in r["groups"] if g["metrics"][m]["n"]]
    if not gs:
        return f"The loaded lots have no {info['label'].lower()} values."
    rev = info.get("better") != "lower"
    ranked = sorted(gs, key=lambda g: g["metrics"][m]["mean"], reverse=rev)
    best, worst = ranked[0], ranked[-1]
    d = _dig(m)
    u = f" {info['unit']}" if info["unit"] else ""

    def name(g):
        return g["label"] + (f" ({g['setup']})" if g.get("setup") else "")
    bm, wm = best["metrics"][m], worst["metrics"][m]
    pool_sd = max((g["metrics"][m]["sd"] or 0) for g in gs)
    lines = [f"**{name(best)}** has the {'highest' if rev else 'lowest'} mean {info['label'].lower()}: "
             f"**{bm['mean']:.{d}f}{u}** (sd {_sd(bm['sd'], d)}, n = {bm['n']} lots); "
             f"{'lowest' if rev else 'highest'} is {name(worst)} at {wm['mean']:.{d}f}{u} (n = {wm['n']})."]
    lines.append("\n| " + ("Setup" if r["by"] == "setup" else r["by"].title()) + f" | n | {info['label']} mean ± sd |"
                 + ("".join(f" {r['metrics'][x]['label']} |" for x in ms[1:])) + "\n|---|---|---|" + "---|" * len(ms[1:]))
    for g in ranked:
        s = g["metrics"][m]
        extra = "".join(f" {g['metrics'][x]['mean']:.{_dig(x)}f} (n={g['metrics'][x]['n']}) |" if g["metrics"][x]["mean"] is not None
                        else " not measured |" for x in ms[1:])
        lines.append(f"| {g['label']} | {s['n']} | {s['mean']:.{d}f} ± {_sd(s['sd'], d)} |{extra}")
    spread = bm["mean"] - wm["mean"]
    lo, hi = min(g["metrics"][m]["n"] for g in gs), max(g["metrics"][m]["n"] for g in gs)
    lines.append(f"\nThe best-to-worst gap is {abs(spread):.{d}f}{u}; within-group sd is up to {pool_sd:.{d}f}{u}, with only "
                 + (f"{lo} lots per group." if lo == hi else f"{lo}–{hi} lots per group."))
    if r["by"] == "setup":
        lines.append("Setups ran at different sites (1-4 NM, 5-6 MS, 7 GA) with different seed cotton, so compare setups "
                     "within a site first.")
    return "\n".join(lines)


def _narrate_plastic(r: dict, loss_focus: bool = False) -> str:
    loss = r["loss"]
    if loss_focus:
        lines = [f"**Only {loss['measured']} of {loss['total']} runs measured seed-cotton loss**"
                 + (f" — all with {', '.join(loss['conditions'])} plastic" if loss["conditions"] else "") + ". In those runs:"]
        lines.append("\n| Treatment | n | Seed cotton lost (lb/bale) mean | min–max |\n|---|---|---|---|")
        for t in loss["by_treatment"]:
            lines.append(f"| {t['treatment']} | {t['n']} | {t['mean']:.2f} | {t['min']:.2f}–{t['max']:.2f} |")
        lines.append("\nFor the other plastic types and sizes the data does not show the loss, so I can't give a number for them.")
        return "\n".join(lines)
    gs = [g for g in r["groups"] if g["pct_removed"]["n"]]
    if not gs:
        return "No plastic-trial runs are loaded."
    best = max(gs, key=lambda g: g["pct_removed"]["mean"])
    k = " × ".join(str(v) for v in best["key"].values())
    lines = [f"**Highest mean plastic removal: {k} — {best['pct_removed']['mean']:.1f} %** "
             f"(sd {_sd(best['pct_removed']['sd'], 1)}, n = {best['n']} runs)."]
    if r["by"] == ["machine", "size"]:
        machines = list(dict.fromkeys(g["key"]["machine"] for g in gs))
        sizes = list(dict.fromkeys(g["key"]["size"] for g in gs))
        lines.append("\n| Machine | " + " | ".join(f"{s}" for s in sizes) + " |\n|---|" + "---|" * len(sizes))
        for m in machines:
            cells = []
            for s in sizes:
                g = next((x for x in gs if x["key"]["machine"] == m and x["key"]["size"] == s), None)
                cells.append(f"{g['pct_removed']['mean']:.1f} % (n={g['n']})" if g else "—")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        pooled = []
        for m in machines:
            mg = [g for g in gs if g["key"]["machine"] == m]
            n = sum(g["pct_removed"]["n"] for g in mg)
            pooled.append(f"{m} {sum(g['pct_removed']['mean'] * g['pct_removed']['n'] for g in mg) / n:.1f} % (n={n})")
        lines.append("\nPooled over sizes: " + " · ".join(pooled) + ". GLCC rows pool its three airflows "
                     "(ask by treatment to split them).")
    else:
        lines.append("\n| Group | n | % removed mean ± sd |\n|---|---|---|")
        for g in gs:
            lines.append(f"| {' × '.join(str(v) for v in g['key'].values())} | {g['n']} | "
                         f"{g['pct_removed']['mean']:.1f} ± {_sd(g['pct_removed']['sd'], 1)} |")
    lines.append(f"\nSeed-cotton loss: measured in only {loss['measured']} of {loss['total']} runs (see the caveat above).")
    return "\n".join(lines)


def _narrate_whatif(r: dict, text: str) -> str:
    rs = r.get("results") or []
    if not rs:
        return ("**No Cosmos 3 what-if has been generated yet** (no what-if entries in cache/gin/). I won't describe "
                "what one would look like — there is nothing real to show.")
    stop = {"what", "would", "happen", "happens", "if", "the", "into", "with", "cotton", "gin", "a", "an", "of", "on", "in",
            "show", "me", "tears", "tear", "gets", "get", "and", "to", "does", "look", "like", "what-if"}
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if w not in stop and len(w) > 2}
    hits = [x for x in rs if words & set(re.findall(r"[a-z]+", " ".join(
        str(x.get(k) or "") for k in ("change", "title", "job", "prompt")).lower()))] if words else rs
    if words and not hits:
        lines = [f"**There is no what-if about {' / '.join(sorted(words))} in the cache**, so I can't show one. "
                 f"What the cache does hold ({r['total']}):"]
        for x in rs[:6]:
            lines.append(f"- {x.get('change') or x.get('prompt') or x.get('clip_id') or 'what-if'} — **{x.get('label')}**")
        return "\n".join(lines)
    real = [x for x in rs if x.get("is_model")]
    ph = [x for x in rs if x.get("placeholder")]
    lines = [f"**{r['total']} what-if result{'s' if r['total'] != 1 else ''}** in the cache: {len(real)} generated by Cosmos 3"
             + (f", {len(ph)} placeholder{'s' if len(ph) != 1 else ''} (not model output)" if ph else "") + "."]
    for x in rs[:6]:
        lines.append(f"- {x.get('change') or x.get('prompt') or x.get('clip_id') or 'what-if'} — **{x.get('label')}**")
    lines.append("\nThe Videos tab shows each one next to the real frame it started from.")
    return "\n".join(lines)


def _narrate_videos(r: dict) -> str:
    vs = r.get("videos") or []
    if not vs:
        return "No video records are loaded yet." + (f" Expected but not downloaded: {', '.join(r.get('not_downloaded') or [])}."
                                                    if r.get("not_downloaded") else "")
    lines = [f"**{len(vs)} video record{'s' if len(vs) != 1 else ''} loaded:**"]
    for v in vs:
        lines.append(f"- `{v['sequence_name']}` ({v.get('year')}, {v.get('license')}{', internal only' if v.get('internal_only') else ''}) — "
                     f"{v.get('scene') or ''} · {v['curated_clips']} curated clips, {v['cosmos_descriptions']} Cosmos descriptions")
    if r.get("not_downloaded"):
        lines.append(f"\nNot downloaded yet: {', '.join(r['not_downloaded'])}.")
    return "\n".join(lines)


def _narrate_video(r: dict) -> str:
    lines = [f"**{r.get('title')}** ({r.get('year')}, {r.get('license')}{', internal use only' if r.get('internal_only') else ''})."]
    if r.get("scene_from_source"):
        lines.append(f"\nSource description: {r['scene_from_source']}")
    caps = [c for c in r.get("curated_clips") or [] if c.get("caption")]
    if caps:
        tmpl = all("template" in str(c.get("caption_model") or "") for c in caps)
        if tmpl:
            lines.append(f"\n**{len(caps)} curated clips**, but their captions are **templates built from the record's "
                         "facts** (lite curation, no VLM), so they add nothing beyond the source description.")
            caps = []
        else:
            lines.append(f"\n**Cosmos Curator captions** ({len(caps)} clips):")
        for c in caps[:4]:
            lines.append(f"- {c.get('t0_s')}–{c.get('t1_s')} s · *{c.get('caption_model') or 'caption model not recorded'}*: {c['caption']}")
    else:
        lines.append("\nNo Curator captions for this video yet (no curated clips in curated/manifest.jsonl).")
    ds = [d for d in r.get("cosmos_descriptions") or [] if d.get("is_model")]
    fb = [d for d in r.get("cosmos_descriptions") or [] if not d.get("is_model")]
    if ds:
        lines.append("\n**Cosmos 3 description:**")
        for d in ds[:3]:
            lines.append(f"- [{d.get('label')}] {d.get('step') + ': ' if d.get('step') else ''}{d.get('text') or ''}")
    else:
        lines.append("\nNo Cosmos 3 description of this video yet"
                     + (f" ({len(fb)} clip{'s' if len(fb) != 1 else ''} attempted, all {', '.join(sorted({str(d.get('source')) for d in fb}))}: "
                        "no model output)." if fb else "."))
    return "\n".join(lines)


# ------------------------------------------------------------------------------- claude
class ClaudeAgent(BaseAgent):
    """Anthropic Messages API, manual streaming tool-use loop (same shape as the welding copilot's)."""
    name = "claude"

    def __init__(self, toolbox: Toolbox, client: Any = None, model: str | None = None, max_turns: int = 8):
        super().__init__(toolbox)
        self.model = model or os.environ.get("COPILOT_MODEL", DEFAULT_MODEL)
        self.effort = os.environ.get("COPILOT_EFFORT", "medium")
        self.max_turns = max_turns
        self._client = client
        self.label = f"Claude · {self.model}"

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic()
        return self._client

    def tools(self) -> list[dict]:
        return [{**t, "eager_input_streaming": True} for t in TOOL_SPECS]

    def system(self) -> list[dict]:
        d = self.tb.data
        kc = d.kind_counts()
        cs = d.cosmos_summary()["tasks"]
        inv = (f"Loaded now: {kc.get('camera_day', 0)} camera days ({d.camera_summary()['n_frames']} frames), "
               f"{kc.get('lint_lot', 0)} lint lots, {kc.get('plastic_run', 0)} plastic runs, {kc.get('video', 0)} videos "
               f"({', '.join(v.get('sequence_name') for v in d.by_kind('video')) or 'none'}). Curated clips: "
               f"{len(d.manifest())}. Cosmos results: " + ", ".join(f"{k} {v['total']} ({v['model']} model)" for k, v in cs.items())
               + f". eval.json: {'yes' if (d.cache_gin / 'eval.json').exists() else 'no'}.")
        return [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": inv}]

    def request_kwargs(self, messages: list) -> dict:
        kw: dict[str, Any] = dict(model=self.model, max_tokens=16000, system=self.system(), tools=self.tools(),
                                  messages=messages, thinking={"type": "adaptive", "display": "summarized"},
                                  output_config={"effort": self.effort})
        if self.model in _FALLBACK_MODELS:
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = "default"
        return kw

    def stream_kwargs(self, messages: list) -> dict:
        from copilot.agent import fit_to_sdk      # the welding copilot's SDK-compatibility shim
        return fit_to_sdk(self.client.beta.messages.stream, self.request_kwargs(messages))

    async def run(self, session: Session, text: str) -> AsyncIterator[dict]:
        import anthropic
        msgs = session.claude_messages
        checkpoint = len(msgs)
        msgs.append({"role": "user", "content": text})
        try:
            json_retries = 0
            for _turn in range(self.max_turns):
                try:
                    async with self.client.beta.messages.stream(**self.stream_kwargs(msgs)) as stream:
                        async for event in stream:
                            et = getattr(event, "type", None)
                            if et == "text":
                                yield {"type": "text", "delta": event.text}
                            elif et == "thinking":
                                yield {"type": "thinking", "delta": event.thinking}
                        final = await stream.get_final_message()
                    json_retries = 0
                except ValueError:   # tool-input JSON the SDK could not parse (eager input streaming): re-issue
                    json_retries += 1
                    if json_retries > 2:
                        raise
                    continue
                stop = getattr(final, "stop_reason", None)
                if stop == "refusal":
                    msgs.append({"role": "assistant", "content": final.content})
                    yield {"type": "text", "delta": "\n\n_The model declined this request._"}
                    break
                msgs.append({"role": "assistant", "content": final.content})
                if stop == "pause_turn":
                    continue
                tool_uses = [b for b in final.content if getattr(b, "type", None) == "tool_use"]
                if not tool_uses:
                    break
                if stop == "max_tokens":
                    raise RuntimeError("tool input truncated at max_tokens")
                results = []
                for b in tool_uses:
                    err = validate_input(b.name, b.input)
                    if err:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": json.dumps({"INVALID_INPUT": err})})
                        continue
                    out: dict = {}
                    async for ev in self.run_tool(session, b.name, dict(b.input), b.id):
                        if isinstance(ev, tuple):
                            out = ev[1]
                        else:
                            yield ev
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": tool_result_text(out),
                                    **({"is_error": True} if out.get("is_error") else {})})
                msgs.append({"role": "user", "content": results})
            yield {"type": "done"}
        except anthropic.AuthenticationError:
            del msgs[checkpoint:]
            yield {"type": "error", "message": "Anthropic authentication failed: set ANTHROPIC_API_KEY "
                                               "(or run with COPILOT_LLM=scripted)."}
        except anthropic.RateLimitError:
            del msgs[checkpoint:]
            yield {"type": "error", "message": "Claude API rate limit: retry in a moment."}
        except anthropic.APIStatusError as e:
            del msgs[checkpoint:]
            yield {"type": "error", "message": f"Claude API error {e.status_code}: {e.message}"}
        except anthropic.APIConnectionError:
            del msgs[checkpoint:]
            yield {"type": "error", "message": "Cannot reach the Claude API (network)."}
        except Exception as e:  # noqa: BLE001
            del msgs[checkpoint:]
            log.exception("claude agent failed")
            yield {"type": "error", "message": f"{type(e).__name__}: {e}"}


def llm_backend() -> str:
    v = os.environ.get("COPILOT_LLM", "").lower()
    if v in ("claude", "scripted"):
        return v
    return "claude" if os.environ.get("ANTHROPIC_API_KEY") else "scripted"


def make_agent(toolbox: Toolbox, backend: str | None = None) -> BaseAgent:
    return ClaudeAgent(toolbox) if (backend or llm_backend()) == "claude" else ScriptedAgent(toolbox)
