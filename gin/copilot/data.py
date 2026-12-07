"""Gin Copilot data layer: reads the files of the GinWorld contract (docs/GIN.md) directly.

    generated/<seq>/meta.json (+ frames.parquet, lot.json, run.json, video.mp4, poster.jpg)   sections 2
    curated/manifest.jsonl                                                                     section 4
    cache/gin/eval.json, cache/gin/warm_report.json (+ the result files it lists)              section 5

Nothing here invents a value: a missing file or field becomes an empty list / None and the UI shows an empty
state. Every Cosmos result keeps its `source` (cosmos3-local / nim / cache / heuristic-fallback) and a
`placeholder` flag, and `is_model` is True only for real Cosmos 3 output (or a cached copy of one).

gin.mosaico.query is optional: when it is importable and Mosaico is online it is only used for the
pipeline status (sequence count); the records themselves are read from generated/, which the contract
keeps identical to the Mosaico sequences.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import socket
import time
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote

from gin import config as gconf

log = logging.getLogger("gin.copilot.data")

# ----------------------------------------------------------------------------------------------- classes
CLASSES = ["cotton", "plastic", "empty_tray", "hand"]
CLASS_LABEL = {"cotton": "Cotton", "plastic": "Plastic", "empty_tray": "Empty tray", "hand": "Hand in view"}
_CLASS_ALIASES = {
    "cotton": "cotton", "seed_cotton": "cotton",
    "plastic": "plastic", "plastic_contamination": "plastic",
    "empty_tray": "empty_tray", "empty": "empty_tray", "emptytray": "empty_tray", "tray": "empty_tray",
    "hie": "hand", "hand": "hand", "hand_in_view": "hand", "hands": "hand",
}


def norm_class(v: Any) -> str | None:
    """Hand label / USDA model label / Cosmos label -> cotton | plastic | empty_tray | hand. None = no label
    (the USDA CSV writes ND, "not determined", for frames its models did not classify)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = re.sub(r"[\s\-]+", "_", str(v).strip().lower())
    return _CLASS_ALIASES.get(s)


# ----------------------------------------------------------------------------------------------- metrics
# lint_lot meta.json keys (docs/GIN.md section 2) with the units of the source's ColumnDescriptions.
LINT_METRICS: dict[str, dict] = {
    "uniformity": {"label": "Length uniformity index", "unit": "%", "better": "higher",
                   "col": "uniformity (HVI, after lint cleaning)"},
    "neps": {"label": "Neps", "unit": "count/g", "better": "lower", "col": "Neps (AFIS, after lint cleaning)"},
    "length_in": {"label": "Upper half mean length", "unit": "in", "better": "higher",
                  "col": "length (HVI UHML, after lint cleaning)"},
    "sfc_w": {"label": "Short fiber content (w)", "unit": "%", "better": "lower", "col": "SFCw (AFIS)"},
    "leaf": {"label": "Leaf grade", "unit": "", "better": "lower", "col": "leaf (HVI)"},
    "turnout_pct": {"label": "Turnout", "unit": "%", "better": "higher", "col": "turnout"},
    "ginrate_bph": {"label": "Ginning rate", "unit": "bales/h", "better": "higher", "col": "ginrateb"},
    "moisture_before_gin_pct": {"label": "Seed-cotton moisture before gin", "unit": "% db", "better": None,
                                "col": "ovrmois"},
    "uniformity_before": {"label": "Length uniformity before lint cleaning", "unit": "%", "better": "higher",
                          "col": "uniformityBC (HVI, before lint cleaning)"},
    "neps_before": {"label": "Neps before lint cleaning", "unit": "count/g", "better": "lower",
                    "col": "NepsBC (AFIS, before lint cleaning)"},
}
LINT_GROUPS = {"setup": "trt", "trt": "trt", "cultivar": "cultivar", "site": "site", "gin_type": "gin_type"}
PLASTIC_GROUPS = ("machine", "treatment", "size", "plastic", "airflow")
SIZE_ORDER = ["2x2", "4x12", "2x48 or bag"]
MACHINE_ORDER = ["GLCC", "SM", "CC"]
AIRFLOW_ORDER = ["low", "med", "high"]


def treat_order(v: Any) -> tuple:
    """GLCC Low < GLCC Med < GLCC High < SM < CC."""
    parts = str(v).split(" ")
    m = MACHINE_ORDER.index(parts[0]) if parts[0] in MACHINE_ORDER else 9
    a = AIRFLOW_ORDER.index(parts[1].lower()) if len(parts) > 1 and parts[1].lower() in AIRFLOW_ORDER else -1
    return (m, a, str(v))
MODEL_SOURCES = ("cosmos3-local", "nim")
TASKS = ("classify", "describe", "what_if", "explain")


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def describe_values(vals: Iterable[Any], digits: int = 3) -> dict:
    """n / mean / sd / min / max over the non-null values (sample sd, n-1)."""
    xs = [x for x in (_num(v) for v in vals) if x is not None]
    n = len(xs)
    if not n:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None, "values": []}
    mean = sum(xs) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else None
    r = lambda x: None if x is None else round(x, digits)  # noqa: E731
    return {"n": n, "mean": r(mean), "sd": r(sd), "min": r(min(xs)), "max": r(max(xs)), "values": [r(x) for x in xs]}


def clean_json(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean_json(v) for v in o]
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if hasattr(o, "item") and callable(o.item):        # numpy scalars
        try:
            return clean_json(o.item())
        except Exception:  # noqa: BLE001
            return str(o)
    if isinstance(o, Path):
        return str(o)
    return o


def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.debug("cannot read %s: %s", p, e)
        return None


def source_label(r: dict) -> dict:
    """{source, origin, placeholder, is_model, label} for a Cosmos result. Placeholders and heuristic
    fallbacks are never is_model; a cache hit counts as a model result only when its origin was one."""
    src = str(r.get("source") or "unknown")
    origin = r.get("origin_source")
    ph = bool(r.get("placeholder")) or src == "placeholder"
    if ph:
        return {"source": "placeholder", "origin": origin, "placeholder": True, "is_model": False,
                "label": "placeholder (not a model result)"}
    is_model = src in MODEL_SOURCES or (src == "cache" and origin in MODEL_SOURCES)
    label = src if not (src == "cache" and origin) else f"cache of {origin}"
    if src == "heuristic-fallback":
        label = "heuristic-fallback (not Cosmos 3)"
    elif src == "cache" and not origin:
        label = "cache (origin not recorded)"
    return {"source": src, "origin": origin, "placeholder": False, "is_model": is_model, "label": label}


# ----------------------------------------------------------------------------------------------- GinSim sessions
# docs/GIN.md section 7: SIMULATED gin sensor streams (for illustration) paired with REAL archival footage.
SIM_LABEL = "SIMULATED SIGNALS"
SIM_NOTE = ("GinSim signals are simulated for illustration (synthetic: true), calibrated to published USDA ranges "
            "where they exist; they were not measured at a gin.")
DEFAULT_VIDEO_NOTE = ("Real archival footage, not recorded with these signals: GinSim generated the sensor streams "
                      "separately and paired them with this excerpt for illustration.")
# signals.parquet columns (units in the column name). key = plotted in the replay by default, in this order.
SESSION_SIGNALS: dict[str, dict] = {
    "gin_stand_load_pct": {"label": "Gin-stand load", "short": "Stand load", "unit": "% FL", "d": 1, "key": 1},
    "saw_rpm": {"label": "Saw speed", "short": "Saw", "unit": "rpm", "d": 0, "key": 2},
    "seed_cotton_moisture_pct": {"label": "Seed-cotton moisture", "short": "SC moisture", "unit": "%", "d": 1, "key": 3},
    "lint_flow_lb_min": {"label": "Lint flow", "short": "Lint flow", "unit": "lb/min", "d": 1, "key": 4},
    "plant_power_kw": {"label": "Plant power", "short": "Power", "unit": "kW", "d": 0, "key": 5},
    "lint_cleaner_amps": {"label": "Lint-cleaner current", "short": "LC amps", "unit": "A", "d": 1, "key": 6},
    "feeder_speed_pct": {"label": "Feeder speed", "short": "Feeder", "unit": "%", "d": 0},
    "lint_moisture_pct": {"label": "Lint moisture", "short": "Lint moist.", "unit": "%", "d": 1},
    "dryer_air_temp_f": {"label": "Dryer air temp", "short": "Dryer", "unit": "°F", "d": 0},
    "lint_cleaner_rpm": {"label": "Lint-cleaner saw", "short": "LC saw", "unit": "rpm", "d": 0},
    "fan_static_inwc": {"label": "Fan static pressure", "short": "Fan static", "unit": "in. w.c.", "d": 2},
    "bale_count": {"label": "Bales", "short": "Bales", "unit": "bales", "d": 0},
    "plastic_detected": {"label": "Plastic detected (camera)", "short": "Plastic", "unit": "0/1", "d": 0, "binary": True},
    "air_knife_fired": {"label": "Air knife fired", "short": "Air knife", "unit": "0/1", "d": 0, "binary": True},
}
KEY_SIGNALS = sorted((k for k, v in SESSION_SIGNALS.items() if v.get("key")), key=lambda k: SESSION_SIGNALS[k]["key"])
_UNIT_SUFFIX = (("_pct", "%"), ("_rpm", "rpm"), ("_f", "°F"), ("_c", "°C"), ("_amps", "A"), ("_a", "A"),
                ("_inwc", "in. w.c."), ("_kw", "kW"), ("_kwh", "kWh"), ("_lb_min", "lb/min"), ("_lb", "lb"),
                ("_s", "s"), ("_count", "count"))
ANOMALY_TYPES: dict[str, dict] = {
    "gin_stand_choke": {"label": "Gin-stand choke", "color": "#ff5d5d",
                        "what": "load climbs past ~95 %, saw rpm sags, feeder stops"},
    "high_moisture": {"label": "High moisture", "color": "#338ced",
                      "what": "seed-cotton moisture > 8.5 % for minutes, load rises, lint flow drops"},
    "over_drying": {"label": "Over-drying", "color": "#f2b33d",
                    "what": "moisture < 4.5 % with dryer temperature high: static, fiber damage risk"},
    "plastic_contamination": {"label": "Plastic contamination", "color": "#e76624",
                              "what": "camera detection + air knife; a real USDA Plastic frame is attached"},
    "idle_running": {"label": "Idle running", "color": "#9aa5b4",
                     "what": "saws turn with no cotton: power without lint flow"},
    "lint_cleaner_overload": {"label": "Lint-cleaner overload", "color": "#c792ff",
                              "what": "lint-cleaner amps spike"},
}


def signal_info(col: str) -> dict:
    """Label / unit / digits of a signals.parquet column; unknown columns get their unit from the name suffix."""
    if col in SESSION_SIGNALS:
        return {"col": col, **SESSION_SIGNALS[col]}
    unit = next((u for suf, u in _UNIT_SUFFIX if col.endswith(suf)), "")
    base = col
    for suf, _ in _UNIT_SUFFIX:
        if col.endswith(suf):
            base = col[: -len(suf)]
            break
    return {"col": col, "label": base.replace("_", " ").capitalize(), "short": base.replace("_", " "), "unit": unit, "d": 2}


def anomaly_info(t: Any) -> dict:
    t = str(t or "unknown")
    return {"type": t, **ANOMALY_TYPES.get(t, {"label": t.replace("_", " ").capitalize(), "color": "#8691a0", "what": ""})}


def _explain_fields(body: dict, merged: dict, is_model: bool, has_real_flag: bool) -> dict:
    """A Cosmos `explain` result (anomaly window of a GinSim session) -> text fields + which event it is about.
    Fallback / placeholder text is kept but the caller's source label says what it is."""
    parsed = body.get("parsed") if isinstance(body.get("parsed"), dict) else body
    parsed = parsed if isinstance(parsed, dict) else {}

    def pick(*ks):
        for k in ks:
            v = parsed.get(k)
            if v not in (None, "", [], {}):
                return v
        return None
    text = pick("what_happened", "explanation", "what_happens", "text", "answer", "summary", "description")
    if text is None and isinstance(merged.get("raw_text"), str) and merged["raw_text"].strip():
        text = merged["raw_text"].strip()
    ev = merged.get("event") if isinstance(merged.get("event"), dict) else {}
    idx = next((merged.get(k) for k in ("event_index", "event_idx", "event_i", "index") if _num(merged.get(k)) is not None), None)
    if idx is None and _num(ev.get("index")) is not None:
        idx = ev.get("index")
    if idx is None and isinstance(merged.get("event"), (int, float)) and not isinstance(merged.get("event"), bool):
        idx = merged["event"]
    return {"text": text,
            "cause": pick("likely_cause", "cause", "root_cause", "causes"),
            "operator_check": pick("operator_check", "what_to_check", "operator_checks", "checks", "check",
                                   "recommendation", "recommendations", "action"),
            "visible_in_footage": pick("visible_in_footage", "footage", "video_note", "visual"),
            "confidence": _num(pick("confidence")),
            "session": merged.get("session") or merged.get("session_seq") or merged.get("sequence_name"),
            "item": merged.get("item") if isinstance(merged.get("item"), str) else None,
            "event_index": int(_num(idx)) if _num(idx) is not None else None,
            "event_type": merged.get("event_type") or merged.get("anomaly_type") or ev.get("type"),
            "t_start": _num(merged.get("t_start") if merged.get("t_start") is not None else ev.get("t_start")),
            "t_end": _num(merged.get("t_end") if merged.get("t_end") is not None else ev.get("t_end")),
            "reasoning": merged.get("reasoning") if isinstance(merged.get("reasoning"), str) else None}


def _calibration_rows(cal: Any) -> list[dict]:
    """meta.calibration {signal: {range, unit, basis}} -> rows with a numeric range when there is one."""
    out = []
    if not isinstance(cal, dict):
        return out
    for sig, c in cal.items():
        c = c if isinstance(c, dict) else {"range": c}
        rng = c.get("range")
        lo = hi = None
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            lo, hi = _num(rng[0]), _num(rng[1])
        elif isinstance(rng, dict):
            lo, hi = _num(rng.get("min", rng.get("lo"))), _num(rng.get("max", rng.get("hi")))
        elif isinstance(rng, str):
            m = re.match(r"^\s*(-?[\d.,]+)\s*(?:-|–|to)\s*(-?[\d.,]+)", rng)
            if m:
                lo, hi = _num(m.group(1).replace(",", "")), _num(m.group(2).replace(",", ""))
        elif _num(rng) is not None:
            lo = hi = _num(rng)
        basis = c.get("basis") or c.get("source")
        info = signal_info(str(sig))
        out.append({"signal": sig, "label": info["label"], "lo": lo, "hi": hi,
                    "range_text": rng if isinstance(rng, str) else (f"{lo:g}–{hi:g}" if lo is not None and hi is not None and lo != hi
                                                                    else (f"{lo:g}" if lo is not None else None)),
                    "unit": c.get("unit") or info["unit"], "basis": basis,
                    "assumed": str(basis or "").strip().lower().startswith("assumed"),
                    "note": c.get("note") if isinstance(c.get("note"), str) else None,
                    **{k: c[k] for k in ("mean", "kwh_per_bale") if c.get(k) is not None}})
    return out


# ----------------------------------------------------------------------------------------------- mosaico
_STATUS_CACHE: dict[str, tuple[float, Any]] = {}


def _cached_status(key: str, ttl: float, fn: Callable[[], Any]) -> Any:
    hit = _STATUS_CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    v = fn()
    _STATUS_CACHE[key] = (time.time(), v)
    return v


def mosaico_status() -> dict:
    """Whether gin.mosaico.query is importable and mosaicod is reachable. Never raises."""
    def probe() -> dict:
        try:
            from gin.mosaico import query as q  # noqa: F401
            module = True
        except Exception:  # noqa: BLE001
            q, module = None, False
        host = os.environ.get("MOSAICO_HOST", "localhost")
        port = int(os.environ.get("MOSAICO_PORT", "6726"))
        if os.environ.get("MOSAICO_OFFLINE", "").lower() in ("1", "true", "yes"):
            return {"status": "offline", "module": module, "online": False,
                    "detail": "MOSAICO_OFFLINE=1: reading generated/ (the offline mirror of the Mosaico sequences)"}
        try:
            with socket.create_connection((host, port), timeout=0.3):
                online = True
        except OSError:
            online = False
        out = {"status": "ok" if online else "down", "module": module, "online": online,
               "detail": (f"mosaicod {host}:{port} connected" if online
                          else f"mosaicod {host}:{port} unreachable: reading generated/")}
        if online and q is not None:
            fn = next((getattr(q, n) for n in ("list_sequences", "sequences", "list_records") if hasattr(q, n)), None)
            if fn:
                try:
                    out["sequences"] = len(list(fn()))
                except Exception as e:  # noqa: BLE001
                    out["error"] = f"{type(e).__name__}: {e}"
        return out
    return _cached_status("mosaico", 30.0, probe)


# ----------------------------------------------------------------------------------------------- data layer
class GinData:
    """All reads go through here. Results are cached for `ttl` seconds; refresh() drops the cache."""

    def __init__(self, root: str | Path | None = None, ttl: float | None = None):
        self._root = Path(root) if root else None
        self.ttl = float(os.environ.get("GIN_COPILOT_TTL", "15")) if ttl is None else ttl
        self._cache: dict[str, tuple[float, Any]] = {}

    # ------------------------------------------------------------------ paths
    @property
    def root(self) -> Path:
        return (self._root or gconf.data_dir()).resolve()

    @property
    def generated(self) -> Path:
        return self.root / "generated"

    @property
    def curated(self) -> Path:
        return self.root / "curated"

    @property
    def cache_gin(self) -> Path:
        return self.root / "cache" / "gin"

    def refresh(self) -> None:
        self._cache.clear()

    def _memo(self, key: str, fn: Callable[[], Any]) -> Any:
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < self.ttl:
            return hit[1]
        v = fn()
        self._cache[key] = (time.time(), v)
        return v

    def url(self, p: Path | str | None) -> str | None:
        """/media/<path relative to GIN_DATA_DIR> for a file inside it, else None (never serve outside)."""
        if p is None:
            return None
        p = Path(p)
        if not p.is_absolute():
            p = self.root / p
        try:
            rel = p.absolute().relative_to(self.root)
        except ValueError:
            try:
                rel = p.resolve().relative_to(self.root)
            except (ValueError, OSError):
                return None
        if ".." in rel.parts or not p.exists():
            return None
        return "/media/" + quote(rel.as_posix(), safe="/")

    def localize(self, p: Any, *bases: Path) -> Path | None:
        """Find a file the contract files point at: absolute, relative to one of `bases` / the data dir, or an
        absolute path written on another machine (re-rooted at its generated|curated|cache|export|raw part)."""
        if not p or not isinstance(p, str):
            return None
        cand = Path(p)
        if cand.is_absolute() and cand.exists():
            return cand
        for b in (*bases, self.root, self.root / "cache", self.cache_gin, self.curated):
            q = b / p
            if q.exists():
                return q
        parts = p.replace("\\", "/").split("/")
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in ("generated", "curated", "cache", "export", "raw"):
                q = self.root.joinpath(*[x for x in parts[i:] if x])
                if q.exists():
                    return q
                break
        return None

    # ------------------------------------------------------------------ records (generated/)
    def records(self) -> list[dict]:
        def load() -> list[dict]:
            out = []
            if not self.generated.is_dir():
                return out
            for d in sorted(self.generated.iterdir()):
                m = _read_json(d / "meta.json") if d.is_dir() else None
                if isinstance(m, dict):
                    m.setdefault("sequence_name", d.name)
                    m["_dir"] = d
                    out.append(m)
            return out
        return self._memo("records", load)

    def by_kind(self, kind: str) -> list[dict]:
        return [r for r in self.records() if r.get("kind") == kind]

    def record(self, seq: str) -> dict | None:
        return next((r for r in self.records() if r.get("sequence_name") == seq), None)

    def kind_counts(self) -> dict:
        out: dict[str, int] = {}
        for r in self.records():
            out[r.get("kind") or "unknown"] = out.get(r.get("kind") or "unknown", 0) + 1
        return out

    # ------------------------------------------------------------------ curated/
    def manifest(self) -> list[dict]:
        def load() -> list[dict]:
            p = self.curated / "manifest.jsonl"
            rows = []
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
            return rows
        return self._memo("manifest", load)

    def curator_info(self) -> dict:
        rows = self.manifest()
        skipped = _read_json(self.curated / "curator_skipped_stages.json")
        models = sorted({str(r.get("caption_model")) for r in rows if r.get("caption_model")})
        by_type: dict[str, dict] = {}
        for r in rows:
            t = r.get("media_type") or "video"
            d = by_type.setdefault(t, {"total": 0, "kept": 0, "captioned": 0})
            d["total"] += 1
            d["kept"] += 1 if r.get("kept") else 0
            d["captioned"] += 1 if r.get("caption") else 0
        reasons: dict[str, int] = {}
        for r in rows:
            if not r.get("kept") and r.get("reject_reason"):
                reasons[str(r["reject_reason"])] = reasons.get(str(r["reject_reason"]), 0) + 1
        card = self.curated / "dataset_card.md"
        return {"available": bool(rows), "total": len(rows), "kept": sum(1 for r in rows if r.get("kept")),
                "by_media_type": by_type, "caption_models": models, "reject_reasons": reasons,
                "skipped_stages": skipped, "dataset_card": card.read_text(encoding="utf-8") if card.exists() else None,
                "path": "curated/manifest.jsonl"}

    def export_sidecar(self, clip_id: str) -> dict | None:
        p = self.root / "export" / f"{clip_id}.json"
        return _read_json(p) if p.exists() else None

    # ------------------------------------------------------------------ Cosmos results (cache/gin/)
    def cosmos_results(self) -> list[dict]:
        return self._memo("cosmos", self._load_cosmos)

    def _load_cosmos(self) -> list[dict]:
        entries: list[dict] = []
        rep = _read_json(self.cache_gin / "warm_report.json")
        if isinstance(rep, dict):
            for k in ("results", "items", "entries"):
                if isinstance(rep.get(k), list):
                    entries = list(rep[k])
                    break
            else:   # {task: [entries]} layout
                for task, v in rep.items():
                    if isinstance(v, list):
                        entries += [{"task": task, **e} for e in v if isinstance(e, dict)]
        elif isinstance(rep, list):
            entries = list(rep)
        seen = {str(e.get("path")) for e in entries if isinstance(e, dict) and e.get("path")}
        # results that are on disk but not (yet) in the report: cache/gin/<task>/*.json
        for task_dir in ("classify", "describe", "what_if", "whatif", "explain"):
            d = self.cache_gin / task_dir
            if d.is_dir():
                for p in sorted(d.glob("*.json")):
                    if p.name.endswith(".meta.json"):
                        continue
                    rel = str(p.relative_to(self.root))
                    if rel not in seen and str(p) not in seen and p.name not in {Path(s).name for s in seen}:
                        entries.append({"task": task_dir, "path": rel})
        manifest = {r.get("clip_id"): r for r in self.manifest() if r.get("clip_id")}
        out = []
        for e in entries:
            if isinstance(e, dict):
                n = self._norm_result(e, manifest)
                if n:
                    out.append(n)
        return out

    def _norm_result(self, e: dict, manifest: dict) -> dict | None:
        """One warm_report entry (gin.cosmos: item, kind, path, output, source, origin_source, real, placeholder,
        latency_ms, ...) -> the shape the UI uses. Also accepts {task, result} / per-result JSON files."""
        task = str(e.get("kind") or e.get("task") or e.get("fn") or e.get("type") or "").lower().replace("-", "_")
        variant = task
        task = {"whatif": "what_if", "generate": "what_if", "transfer": "what_if", "sim2real": "what_if",
                "reason": "describe", "classification": "classify", "description": "describe",
                "explanation": "explain", "explain_anomaly": "explain", "anomaly": "explain"}.get(task, task)
        path = self.localize(e.get("path"))
        body: dict = {}
        if isinstance(e.get("output"), dict):
            body = dict(e["output"])
        elif isinstance(e.get("result"), dict):
            body = dict(e["result"])
        elif path is not None and path.suffix == ".json":
            j = _read_json(path)
            body = j if isinstance(j, dict) else {"value": j}
        is_media = lambda c: c is not None and c.suffix.lower() in (".mp4", ".webm", ".png", ".jpg", ".jpeg")  # noqa: E731
        media = None
        if task not in ("classify", "describe", "explain"):     # for those, `path` is the INPUT frame / clip
            for cand in (path, self.localize(e.get("output")) if isinstance(e.get("output"), str) else None,
                         self.localize(body.get("path")), self.localize(body.get("video"))):
                if is_media(cand):
                    media = cand
                    break
        if not task:
            task = "what_if" if media is not None else ("classify" if "class" in body else "describe")
        if task not in TASKS:
            return None
        if media is not None:   # media sidecar <key>.meta.json (worldmodels cache layout)
            side = media.with_name(media.stem + ".meta.json")
            if side.exists():
                body = {**(_read_json(side) or {}), **body}
        merged = {**body, **{k: v for k, v in e.items() if k not in ("result", "output")}}
        clip_id = merged.get("clip_id") or e.get("item")
        man = manifest.get(clip_id) or {}
        seq = merged.get("sequence_name") or man.get("sequence_name")
        src = source_label({"source": e.get("source") or body.get("source"),
                            "origin_source": e.get("origin_source") or body.get("origin_source"),
                            "placeholder": e.get("placeholder") or body.get("placeholder")})
        if "real" in e and not src["placeholder"]:   # gin.cosmos decides what counts as a real model output
            src["is_model"] = bool(e["real"])
            if src["source"] == "cache" and not e["real"]:
                src["label"] = f"cache ({e.get('cache_match') or 'not exact'} match, not counted as Cosmos 3)"
        lat = _num(merged.get("latency_s"))
        if lat is None and _num(merged.get("latency_ms")) is not None:
            lat = round(_num(merged.get("latency_ms")) / 1000.0, 2)
        out = {"task": task, "variant": variant, "clip_id": clip_id, "sequence_name": seq, **src,
               "latency_s": lat, "model": merged.get("model"),
               "path": str(path.relative_to(self.root)) if path and _inside(path, self.root) else e.get("path"),
               "media_url": self.url(media) if media is not None else None,
               "media_type": (media.suffix.lower().lstrip(".") if media is not None else None),
               "prompt": merged.get("prompt") if isinstance(merged.get("prompt"), str) else None,
               "title": merged.get("title") or merged.get("name"), "job": merged.get("job"),
               "error": merged.get("error") or merged.get("parse_error")}
        has_output = bool(body) and (src["is_model"] or "real" not in e)
        if task == "classify":
            parsed = body.get("parsed") if isinstance(body.get("parsed"), dict) else body
            raw_cls = (parsed.get("class") or parsed.get("label") or parsed.get("pred_class")) if has_output else None
            out.update({"class": norm_class(raw_cls), "class_raw": raw_cls,
                        "confidence": _num(parsed.get("confidence")) if has_output else None,
                        "plastic_visible": parsed.get("plastic_visible") if has_output else None,
                        "notes": parsed.get("notes") if has_output else None,
                        "input_url": self.url(path) if is_media(path) else None,
                        "frame_key": self._frame_key(merged, man)})
        elif task == "explain":
            out.update(_explain_fields(body, merged, src["is_model"], "real" in e))
        elif task == "describe":
            parsed = body.get("parsed") if isinstance(body.get("parsed"), dict) else body
            if not has_output:
                parsed = {}
            out.update({"text": parsed.get("what_happens") or parsed.get("text") or parsed.get("description")
                        or parsed.get("answer"),
                        "step": parsed.get("step") or parsed.get("ginning_step"),
                        "equipment": parsed.get("equipment"),
                        "safety": parsed.get("safety_notes") or parsed.get("safety"), "era_note": parsed.get("era_note"),
                        "t0_s": _num(merged.get("t0_s") if merged.get("t0_s") is not None else man.get("t0_s")),
                        "t1_s": _num(merged.get("t1_s") if merged.get("t1_s") is not None else man.get("t1_s"))})
        else:
            frame = None
            for k in ("source_frame", "input_frame", "input_image", "image", "frame", "from_frame", "source_clip",
                      "input"):
                frame = self.localize(merged.get(k)) if isinstance(merged.get(k), str) else None
                if frame is not None:
                    break
            out.update({"source_frame_url": self.url(frame) if frame is not None else None,
                        "source_frame_type": frame.suffix.lower().lstrip(".") if frame is not None else None,
                        "source_frame": str(frame.relative_to(self.root)) if frame is not None and _inside(frame, self.root) else None,
                        "change": merged.get("change") or merged.get("title") or merged.get("what_if"),
                        "picked_by": merged.get("picked_by"), "data_source": merged.get("data_source"),
                        "frame_key": self._frame_key(merged, man) if seq and str(seq).startswith("CAM_") else None})
        return out

    def _frame_key(self, e: dict, man: dict) -> str | None:
        """The camera image a result belongs to, as the image-name stem (names are unique in the USDA set)."""
        if isinstance(e.get("image_name"), str):
            return _stem(e["image_name"])
        side = self.export_sidecar(str(e.get("clip_id") or e.get("item"))) if (e.get("clip_id") or e.get("item")) else None
        if side and side.get("image_name"):
            return _stem(side["image_name"])
        photos = e.get("photos") or man.get("photos") or (side or {}).get("photos")
        if isinstance(photos, list) and photos:
            return _stem(photos[0])
        cid = str(e.get("clip_id") or e.get("item") or "")
        m = re.match(r"^(CAM_\d{4}-\d\d-\d\d)_(\d{6})(?:_(\d+))?$", cid)
        if m:   # gin.mosaico export clip ids: <seq>_<hhmmss>[_k]
            return f"@{m.group(1)}@{m.group(2)}@{m.group(3) or 1}"
        return None

    def cosmos_summary(self) -> dict:
        rs = self.cosmos_results()
        out: dict[str, dict] = {}
        for t in TASKS:
            sub = [r for r in rs if r["task"] == t]
            by_src: dict[str, int] = {}
            for r in sub:
                by_src[r["source"]] = by_src.get(r["source"], 0) + 1
            out[t] = {"total": len(sub), "model": sum(1 for r in sub if r["is_model"]),
                      "placeholder": sum(1 for r in sub if r["placeholder"]), "by_source": by_src}
        return {"tasks": out, "report": (self.cache_gin / "warm_report.json").exists(),
                "eval": (self.cache_gin / "eval.json").exists()}

    def classify_index(self) -> dict[str, dict]:
        def build() -> dict[str, dict]:
            idx: dict[str, dict] = {}
            for r in self.cosmos_results():
                if r["task"] == "classify" and r.get("frame_key"):
                    idx[r["frame_key"]] = r
            return idx
        return self._memo("classify_index", build)

    # ------------------------------------------------------------------ gin camera
    def frames(self) -> list[dict]:
        """Every hand-labelled camera frame (also those whose image is not on disk: url None)."""
        return self._memo("frames", self._load_frames)

    def _load_frames(self) -> list[dict]:
        out: list[dict] = []
        try:
            import pandas as pd
        except ImportError:  # pragma: no cover
            return out
        for rec in sorted(self.by_kind("camera_day"), key=lambda r: str(r.get("sequence_name"))):
            d: Path = rec["_dir"]
            pq = d / "frames.parquet"
            if not pq.exists():
                continue
            try:
                df = pd.read_parquet(pq)
            except Exception as e:  # noqa: BLE001
                log.warning("cannot read %s: %s", pq, e)
                continue
            seq = rec.get("sequence_name")
            day = rec.get("date") or str(seq or "")[4:]
            dup: dict[str, int] = {}
            for row in df.to_dict("records"):
                img = row.get("image")
                img = str(img) if isinstance(img, str) and img else None
                name = row.get("image_name") if isinstance(row.get("image_name"), str) else (Path(img).name if img else None)
                t_ns = row.get("t_ns")
                ts = row.get("date_time") if isinstance(row.get("date_time"), str) else None
                if ts is None and _num(t_ns) is not None:
                    ts = pd.Timestamp(int(t_ns)).strftime("%Y-%m-%d %H:%M:%S")
                hhmmss = (ts or "")[11:19].replace(":", "")
                dup[hhmmss] = dup.get(hhmmss, 0) + 1
                out.append({
                    "id": _stem(name or img or f"{seq}_{len(out)}"), "image": name, "sequence_name": seq, "day": day,
                    "time": ts, "t_ns": int(t_ns) if _num(t_ns) is not None else None,
                    "url": self.url(d / img) if img else None,
                    "hand": norm_class(row.get("true_class")), "hand_raw": row.get("true_class"),
                    "usda": norm_class(row.get("pred_class")), "usda_raw": row.get("pred_class"),
                    "vit4_raw": row.get("vit4_class"), "vit2_raw": row.get("vit2_class"),
                    "_alt": f"@{seq}@{hhmmss}@{dup[hhmmss]}",
                })
        idx = self.classify_index()
        for f in out:
            c = idx.get(f["id"]) or idx.get(f.pop("_alt"))
            f.pop("_alt", None)
            f["cosmos"] = None if c is None else {k: c.get(k) for k in (
                "class", "class_raw", "confidence", "plastic_visible", "notes", "source", "origin", "placeholder",
                "is_model", "label", "latency_s", "clip_id")}
        return out

    def camera_summary(self) -> dict:
        frames = self.frames()
        days: dict[str, dict] = {}
        for f in frames:
            d = days.setdefault(f["day"], {"day": f["day"], "sequence_name": f["sequence_name"], "n": 0, "n_images": 0,
                                           **{c: 0 for c in CLASSES}})
            d["n"] += 1
            d["n_images"] += 1 if f["url"] else 0
            if f["hand"]:
                d[f["hand"]] += 1
        counts = {c: sum(1 for f in frames if f["hand"] == c) for c in CLASSES}
        img_counts = {c: sum(1 for f in frames if f["hand"] == c and f["url"]) for c in CLASSES}
        recs = self.by_kind("camera_day")
        return {"n_frames": len(frames), "n_images": sum(1 for f in frames if f["url"]), "n_days": len(days),
                "days": sorted(days.values(), key=lambda x: x["day"]),
                "counts": counts, "image_counts": img_counts, "with_cosmos": sum(1 for f in frames if f.get("cosmos")),
                "with_cosmos_model": sum(1 for f in frames if (f.get("cosmos") or {}).get("is_model")),
                "source_id": "usda_gin_camera", "records": len(recs)}

    def search_frames(self, cls: str | None = None, day: str | None = None, label: str = "hand",
                      disagree: str | None = None, cosmos_only: bool = False, limit: int = 60,
                      offset: int = 0, with_image: bool = True) -> dict:
        """Frames filtered by class (of the hand label, USDA model label or Cosmos label) and day.
        with_image keeps only frames whose image is on disk (labels of the others still count elsewhere)."""
        want = norm_class(cls) if cls else None
        if cls and not want:
            raise LookupError(f"unknown class '{cls}' (cotton, plastic, empty_tray, hand)")
        day = day.replace("CAM_", "") if day else day
        rows = []
        n_no_image = 0
        for f in self.frames():
            if day and f["day"] != day:
                continue
            lab = {"hand": f["hand"], "usda": f["usda"], "cosmos": (f.get("cosmos") or {}).get("class")}.get(label, f["hand"])
            if want and lab != want:
                continue
            if cosmos_only and not f.get("cosmos"):
                continue
            if disagree == "usda" and not (f["usda"] and f["hand"] and f["usda"] != f["hand"]):
                continue
            if disagree == "cosmos":
                c = (f.get("cosmos") or {}).get("class")
                if not (c and f["hand"] and c != f["hand"]):
                    continue
            if with_image and not f["url"]:
                n_no_image += 1
                continue
            rows.append(f)
        counts = {c: sum(1 for f in rows if f["hand"] == c) for c in CLASSES}
        return {"total": len(rows), "offset": offset, "frames": rows[offset: offset + max(0, limit)],
                "counts_by_hand_label": counts, "matching_without_image": n_no_image}

    def usda_confusion(self, frames: list[dict] | None = None) -> dict:
        """The USDA authors' own model (PRED_CLASS) vs the hand labels, computed from the loaded frames."""
        frames = self.frames() if frames is None else frames
        return confusion([(f["hand"], f["usda"]) for f in frames if f["hand"]])

    def eval(self) -> dict:
        """cache/gin/eval.json normalised, plus what can be computed honestly from the loaded frames."""
        p = self.cache_gin / "eval.json"
        raw = _read_json(p) if p.exists() else None
        frames = self.frames()
        live_usda = self.usda_confusion(frames)
        cos_frames = [f for f in frames if f.get("cosmos") and f["cosmos"].get("class") and f["hand"]]
        no_out: dict[str, int] = {}
        for f in frames:
            c = f.get("cosmos")
            if c and not c.get("class"):
                no_out[c["source"]] = no_out.get(c["source"], 0) + 1
        live_cosmos = confusion([(f["hand"], f["cosmos"]["class"]) for f in cos_frames]) if cos_frames else None
        by_src: dict[str, int] = {}
        for f in cos_frames:
            by_src[f["cosmos"]["source"]] = by_src.get(f["cosmos"]["source"], 0) + 1
        out: dict[str, Any] = {"available": isinstance(raw, dict), "path": "cache/gin/eval.json",
                               "usda_all_frames": live_usda,
                               "cosmos_live": live_cosmos, "cosmos_live_sources": by_src,
                               "cosmos_attempted_no_output": no_out,
                               "cosmos_live_model_share": (sum(1 for f in cos_frames if f["cosmos"]["is_model"]) / len(cos_frames))
                               if cos_frames else None}
        if not isinstance(raw, dict):
            out["reason"] = ("No cache/gin/eval.json yet: `gin.cosmos warm` has not classified the curated camera "
                             "frames, so there is no Cosmos 3 confusion matrix to show.")
            return out
        out.update(_norm_eval(raw))
        cm = (out.get("cosmos") or {}).get("confusion")
        if not cm or not cm.get("n"):
            out["available"] = False
            out["reason"] = (out.get("notes") or "cache/gin/eval.json has no real Cosmos 3 outputs to score (n = 0): "
                             "every classification so far was a fallback or failed.")
        return out

    # ------------------------------------------------------------------ videos
    def videos(self) -> list[dict]:
        man = [r for r in self.manifest() if (r.get("media_type") or "video") == "video"]
        rs = self.cosmos_results()
        out = []
        present = set()
        for rec in self.by_kind("video"):
            seq = rec.get("sequence_name")
            present.add(seq)
            d: Path = rec["_dir"]
            vid = next((d / n for n in ("video.mp4", "video.webm") if (d / n).exists()), None)
            clips = [r for r in man if r.get("sequence_name") == seq]
            clip_ids = {r.get("clip_id") for r in clips}
            mine = [r for r in rs if r.get("sequence_name") == seq or (r.get("clip_id") in clip_ids and r.get("clip_id"))]
            out.append({**_public_meta(rec), "video_url": self.url(vid) if vid else None,
                        "poster_url": self.url(d / "poster.jpg") if (d / "poster.jpg").exists() else None,
                        "source": source_card(rec.get("source_id")),
                        "clips": [{"clip_id": c.get("clip_id"), "t0_s": c.get("t0_s"), "t1_s": c.get("t1_s"),
                                   "kept": c.get("kept"), "reject_reason": c.get("reject_reason"),
                                   "caption": c.get("caption"), "caption_model": c.get("caption_model"),
                                   "url": self.url(self.curated / str(c.get("clip_uri"))) if c.get("clip_uri") else None,
                                   "quality": c.get("quality")} for c in clips],
                        "descriptions": [r for r in mine if r["task"] == "describe"],
                        "what_ifs": [r for r in mine if r["task"] == "what_if"]})
        return out

    def missing_videos(self) -> list[dict]:
        have = {r.get("sequence_name") for r in self.by_kind("video")}
        out = []
        for sid, items in gconf.VIDEO_FILES.items():
            for it in items:
                if it["seq"] not in have:
                    out.append({"sequence_name": it["seq"], "source_id": sid, "year": it.get("year"),
                                "scene": it.get("scene"), "source": source_card(sid)})
        return out

    def what_ifs(self) -> list[dict]:
        frames = {f["id"]: f for f in self.frames()}
        out = []
        for r in self.cosmos_results():
            if r["task"] != "what_if":
                continue
            r = dict(r)
            if not r.get("source_frame_url") and r.get("frame_key"):
                f = frames.get(_stem(r["frame_key"]))
                if f:
                    r["source_frame_url"] = f["url"]
            rec = self.record(r["sequence_name"]) if r.get("sequence_name") else None
            r["record"] = _public_meta(rec) if rec else None
            out.append(r)
        return out

    # ------------------------------------------------------------------ lint-cleaner lots
    def lint_lots(self) -> list[dict]:
        def load() -> list[dict]:
            out = []
            for rec in self.by_kind("lint_lot"):
                row = _public_meta(rec)
                lot = _read_json(rec["_dir"] / "lot.json") or {}
                before = lot.get("lint_before_cleaning") or {}
                row["uniformity_before"] = _num(_get(before, "hvi", "uniformityBC"))
                row["neps_before"] = _num(_get(before, "afis", "NepsBC"))
                out.append(row)
            return sorted(out, key=lambda r: (_num(r.get("lot")) or 0))
        return self._memo("lint", load)

    def lint_stats(self, by: str = "setup", metrics: list[str] | None = None, cultivar: str | None = None,
                   site: str | None = None, trt: int | None = None) -> dict:
        if by not in LINT_GROUPS:
            raise LookupError(f"group by one of {sorted(LINT_GROUPS)}")
        metrics = [m for m in (metrics or ["uniformity", "neps", "length_in"]) if m in LINT_METRICS] or ["uniformity"]
        lots = self.lint_lots()
        if cultivar:
            lots = [r for r in lots if str(r.get("cultivar", "")).lower() == cultivar.lower()]
        if site:
            lots = [r for r in lots if str(r.get("site", "")).lower() == site.lower()]
        if trt is not None:
            lots = [r for r in lots if _num(r.get("trt")) == float(trt)]
        key = LINT_GROUPS[by]
        groups: dict[Any, list[dict]] = {}
        for r in lots:
            groups.setdefault(r.get(key), []).append(r)
        out = []
        for k, rows in sorted(groups.items(), key=lambda kv: (_num(kv[0]) is None, _num(kv[0]) or 0, str(kv[0]))):
            g = {"key": k, "n_lots": len(rows),
                 "label": (f"T{int(_num(k))}" if key == "trt" and _num(k) is not None else str(k)),
                 "metrics": {m: describe_values([r.get(m) for r in rows]) for m in metrics}}
            if key == "trt":
                first = rows[0]
                g.update({"setup": first.get("setup"), "site": first.get("site"), "gin_type": first.get("gin_type")})
            out.append(g)
        return {"by": by, "metrics": {m: LINT_METRICS[m] for m in metrics}, "groups": out, "n_lots": len(lots),
                "filters": {k: v for k, v in (("cultivar", cultivar), ("site", site), ("trt", trt)) if v},
                "source": source_card("usda_lint_cleaner"),
                "note": ("Each value is one test lot; groups are the published design (7 gin + lint-cleaner setups x 4 "
                         "cultivars x 3 replicates). Setups 1-4 ran in New Mexico, 5-6 in Mississippi and 7 in Georgia, "
                         "so setup and site (and seed-cotton lot) are confounded across sites.")}

    # ------------------------------------------------------------------ plastic trials
    def plastic_runs(self) -> list[dict]:
        def load() -> list[dict]:
            out = []
            for rec in self.by_kind("plastic_run"):
                row = _public_meta(rec)
                run = _read_json(rec["_dir"] / "run.json") or {}
                row["trash_removed_lb_bale"] = _num(_first(run, "Trash Removed (lb/bale)", "trash_removed_lb_bale"))
                row["ginning_rate"] = _num(_first(run, "Ginning Rate (lb/hr-ft)", "ginning_rate"))
                row["moisture_wb_pct"] = _num(_first(run, "Cotton MCwb (%)", "moisture_wb_pct"))
                row["run"] = _num(_first(run, "TestRun", "run")) or _num(rec.get("run"))
                row["treatment"] = (f"{row.get('machine')} {row.get('airflow')}"
                                    if row.get("airflow") not in (None, "", ".") else str(row.get("machine")))
                out.append(row)
            return sorted(out, key=lambda r: str(r.get("sequence_name")))
        return self._memo("plastic", load)

    def plastic_stats(self, by: list[str] | str | None = None, machine: str | None = None,
                      plastic: str | None = None, size: str | None = None) -> dict:
        by = [by] if isinstance(by, str) else list(by or ["machine", "size"])
        bad = [b for b in by if b not in PLASTIC_GROUPS]
        if bad:
            raise LookupError(f"group by one of {list(PLASTIC_GROUPS)}")
        all_runs = self.plastic_runs()
        runs = all_runs
        if machine:
            runs = [r for r in runs if str(r.get("machine", "")).lower() == machine.lower()
                    or str(r.get("treatment", "")).lower() == machine.lower()]
        if plastic:
            runs = [r for r in runs if plastic.lower() in str(r.get("plastic", "")).lower()]
        if size:
            runs = [r for r in runs if _size_key(size) == _size_key(r.get("size"))]
        groups: dict[tuple, list[dict]] = {}
        for r in runs:
            groups.setdefault(tuple(r.get(b) for b in by), []).append(r)

        def order(kv):
            k = kv[0]
            o = []
            for b, v in zip(by, k):
                if b in ("machine", "treatment"):
                    o.append(treat_order(v))
                elif b == "airflow":
                    o.append((AIRFLOW_ORDER.index(str(v).lower()) if str(v).lower() in AIRFLOW_ORDER else 9, str(v)))
                elif b == "size":
                    o.append((SIZE_ORDER.index(_size_key(v)) if _size_key(v) in SIZE_ORDER else 9, 0, str(v)))
                else:
                    o.append((0, 0, str(v)))
            return o
        out = [{"key": dict(zip(by, k)), "n": len(rows), "pct_removed": describe_values([r.get("pct_removed") for r in rows], 1),
                "seed_cotton_lost_lb_bale": describe_values([r.get("seed_cotton_lost_lb_bale") for r in rows], 2)}
               for k, rows in sorted(groups.items(), key=order)]
        return {"by": by, "groups": out, "n_runs": len(runs), "n_runs_total": len(all_runs),
                "filters": {k: v for k, v in (("machine", machine), ("plastic", plastic), ("size", size)) if v},
                "loss": self.loss_caveat(), "source": source_card("usda_plastic_trials"),
                "machines": sorted({(r.get("machine"), r.get("machine_name")) for r in all_runs if r.get("machine")},
                                   key=lambda x: MACHINE_ORDER.index(x[0]) if x[0] in MACHINE_ORDER else 9)}

    def loss_caveat(self) -> dict:
        """Seed-cotton loss was only measured in a few runs: say how many and which conditions they cover."""
        runs = self.plastic_runs()
        measured = [r for r in runs if _num(r.get("seed_cotton_lost_lb_bale")) is not None]
        conds = sorted({f"{r.get('plastic')} {r.get('size')}" for r in measured})
        by_treat: dict[str, list] = {}
        for r in measured:
            by_treat.setdefault(r["treatment"], []).append(r["seed_cotton_lost_lb_bale"])
        per = [{"treatment": t, **describe_values(v, 2)} for t, v in
               sorted(by_treat.items(), key=lambda kv: treat_order(kv[0]))]
        text = (f"Seed-cotton loss (and trash removed, ginning rate, moisture) was measured in only {len(measured)} of "
                f"{len(runs)} runs" + (f", all with {', '.join(conds)} plastic" if conds and len(conds) <= 2 else "")
                + ". Loss numbers cannot be generalised to the other plastic types or sizes.") if runs else \
            "No plastic-trial runs loaded."
        return {"measured": len(measured), "total": len(runs), "conditions": conds, "by_treatment": per, "text": text}

    # ------------------------------------------------------------------ GinSim sessions (docs/GIN.md section 7)
    def _mosaico_sessions(self) -> dict[str, dict]:
        """gin.mosaico.query.sessions() rows by sequence name when that API exists and reads this data dir."""
        try:
            from gin.mosaico import query as q
        except Exception:  # noqa: BLE001
            return {}
        fn = getattr(q, "sessions", None)
        if fn is None:
            return {}
        try:
            if gconf.generated_dir().resolve() != self.generated.resolve():
                return {}
            return {str(r.get("sequence_name")): r for r in (fn() or []) if isinstance(r, dict) and r.get("sequence_name")}
        except Exception as e:  # noqa: BLE001
            log.debug("gin.mosaico.query.sessions failed: %s", e)
            return {}

    def session_records(self) -> list[dict]:
        """gin_session meta.json records (generated/SIM_*), merged with the Mosaico rows when available."""
        def load() -> list[dict]:
            recs = {str(r.get("sequence_name")): dict(r) for r in self.by_kind("gin_session")}
            for seq, row in self._mosaico_sessions().items():
                if seq in recs:
                    for k, v in row.items():
                        if k != "dir" and not k.endswith("_path"):     # absolute local paths stay server-side
                            recs[seq].setdefault(k, v)
                    recs[seq]["read_from"] = row.get("read_from") or "mosaico"
            return [recs[k] for k in sorted(recs)]
        return self._memo("sessions_meta", load)

    def _session_rec(self, seq: str) -> dict:
        rec = next((r for r in self.session_records() if r.get("sequence_name") == seq), None)
        if rec is None:
            raise LookupError(f"no GinSim session '{seq}'. Loaded: {', '.join(self.session_names()) or 'none'}")
        return rec

    def session_names(self) -> list[str]:
        return [str(r.get("sequence_name")) for r in self.session_records()]

    def resolve_session(self, ref: Any) -> str:
        """'SIM_03_VID_USDA1919', 'SIM_03', '3', 'session 3' -> the sequence name."""
        names = self.session_names()
        r = str(ref or "").strip()
        if r in names:
            return r
        up = r.upper().replace(" ", "_")
        hit = [n for n in names if n.upper().startswith(up + "_") or n.upper() == up]
        if len(hit) == 1:
            return hit[0]
        m = re.search(r"(\d+)", r)
        if m:
            k = int(m.group(1))
            hit = [n for n in names if re.match(rf"^SIM_0*{k}(_|$)", n)]
            if len(hit) == 1:
                return hit[0]
        raise LookupError(f"no GinSim session matches '{ref}'. Loaded: {', '.join(names) or 'none'}")

    def session_events(self, seq: str) -> list[dict]:
        rec = self._session_rec(seq)
        d: Path = rec["_dir"]

        def load() -> list[dict]:
            out = []
            p = d / "events.jsonl"
            if not p.exists():
                return out
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    out.append(e)
            return out
        return self._memo(f"events:{seq}", load)

    def session_signals_df(self, seq: str):
        rec = self._session_rec(seq)
        p = rec["_dir"] / "signals.parquet"
        if not p.exists():
            raise FileNotFoundError(f"{seq} has no signals.parquet")

        def load():
            import pandas as pd
            df = pd.read_parquet(p)
            if "t_s" not in df.columns:
                if "t_ns" in df.columns:
                    df["t_s"] = df["t_ns"].astype("float64") / 1e9
                else:
                    df["t_s"] = [i / 10.0 for i in range(len(df))]
            return df.sort_values("t_s").reset_index(drop=True)
        return self._memo(f"signals:{seq}", load)

    def signal_columns(self, df) -> list[str]:
        cols = [c for c in df.columns if c not in ("t_ns", "t_s") and str(df[c].dtype) != "object"]
        known = [c for c in SESSION_SIGNALS if c in cols]
        return known + [c for c in cols if c not in SESSION_SIGNALS]

    def session_signals(self, seq: str, hz: float = 10.0, t0: float | None = None, t1: float | None = None,
                        columns: list[str] | None = None) -> dict:
        """Signals decimated for the browser: analog columns by stride, 0/1 columns by window max (no lost blips)."""
        df = self.session_signals_df(seq)
        if t0 is not None:
            df = df[df["t_s"] >= t0]
        if t1 is not None:
            df = df[df["t_s"] <= t1]
        cols = [c for c in self.signal_columns(df) if not columns or c in columns]
        dt = float(df["t_s"].diff().median()) if len(df) > 1 else 0.1
        src_hz = 1.0 / dt if dt and dt > 0 else 10.0
        step = max(1, int(round(src_hz / max(hz, 1e-3))))
        idx = list(range(0, len(df), step))
        series: dict[str, list] = {}
        for c in cols:
            vals = df[c].tolist()
            info = signal_info(c)
            if info.get("binary") and step > 1:
                pooled = [max((v for v in vals[i:i + step] if v == v and v is not None), default=None) for i in idx]
                series[c] = [None if v is None else round(float(v), 3) for v in pooled]
            else:
                series[c] = [None if vals[i] is None or vals[i] != vals[i] else round(float(vals[i]), 4) for i in idx]
        ts = df["t_s"].tolist()
        long = {str(x.get("name")): x.get("unit") for x in (self._session_rec(seq).get("signals") or [])
                if isinstance(x, dict) and x.get("name")}
        info = {c: {**signal_info(c), "unit_long": long.get(c) or signal_info(c)["unit"]} for c in cols}
        return {"sequence_name": seq, "synthetic": True, "label": SIM_LABEL, "note": SIM_NOTE,
                "t": [round(float(ts[i]), 3) for i in idx], "series": series,
                "units": {c: info[c]["unit"] for c in cols}, "units_long": {c: info[c]["unit_long"] for c in cols},
                "info": info,
                "key_signals": [c for c in KEY_SIGNALS if c in series], "source_hz": round(src_hz, 3),
                "hz": round(src_hz / step, 3), "n_source_rows": len(df)}

    def _event_stats(self, seq: str, events: list[dict]) -> list[dict]:
        """Per event: min / max / mean of its signals inside the window, and the session mean outside all windows."""
        try:
            df = self.session_signals_df(seq)
        except Exception:  # noqa: BLE001 - no signals: events still list, without stats
            return [{} for _ in events]
        t = df["t_s"]
        outside = t == t
        for e in events:
            a, b = _num(e.get("t_start")), _num(e.get("t_end"))
            if a is not None and b is not None:
                outside &= ~((t >= a) & (t <= b))
        out = []
        for e in events:
            a, b = _num(e.get("t_start")), _num(e.get("t_end"))
            st: dict[str, dict] = {}
            sigs = [x for x in (e.get("signals") or []) if isinstance(x, str) and x in df.columns]
            if a is not None and b is not None and sigs:
                w = df[(t >= a) & (t <= b)]
                for c in sigs:
                    d = signal_info(c)["d"]
                    col = w[c].dropna()
                    base = df.loc[outside, c].dropna()
                    if col.empty:
                        continue
                    r = lambda x: None if x is None or x != x else round(float(x), d)  # noqa: E731
                    st[c] = {"min": r(col.min()), "max": r(col.max()), "mean": r(col.mean()),
                             "baseline_mean": r(base.mean()) if not base.empty else None,
                             "unit": signal_info(c)["unit"], "label": signal_info(c)["label"]}
            out.append(st)
        return out

    def explain_results(self) -> list[dict]:
        return [r for r in self.cosmos_results() if r["task"] == "explain"]

    def _explains_for(self, seq: str, events: list[dict]) -> dict[int, list[dict]]:
        """Cosmos `explain` results of this session, by event index (index field, item suffix or time match)."""
        out: dict[int, list[dict]] = {}
        def by_time(t0: float | None, typ: Any) -> int | None:
            if t0 is None:
                return None
            return next((i for i, e in enumerate(events) if _num(e.get("t_start")) is not None
                         and abs(_num(e.get("t_start")) - t0) < 0.051 + 0.5 * (typ is None)
                         and (not typ or typ == e.get("type"))), None)

        for r in self.explain_results():
            item = str(r.get("item") or r.get("clip_id") or "")
            sess = str(r.get("session") or r.get("sequence_name") or "")
            if sess != seq and not item.startswith(seq + "@") and not item.startswith(seq + "_"):
                continue
            # 1) explicit index  2) the event's start time (+ type)  3) gin.cosmos item "<seq>@<t0>-<t1>"
            # 4) "<seq>_ev<k>". Never a bare numeric suffix: curated clip ids look like "<seq>_001".
            idx = r.get("event_index")
            if idx is None:
                idx = by_time(r.get("t_start"), r.get("event_type"))
            m = re.match(r"^@(-?[\d.]+)-(-?[\d.]+)$", item[len(seq):]) if idx is None and item.startswith(seq) else None
            if m:
                idx = by_time(_num(m.group(1)), r.get("event_type"))
            if idx is None and item.startswith(seq):
                m = re.match(r"^[_#:/-](?:e|ev|event)[_-]?(\d+)$", item[len(seq):], flags=re.I)
                if m:
                    idx = int(m.group(1))
            if idx is None or not (0 <= int(idx) < len(events)):
                continue
            out.setdefault(int(idx), []).append(r)
        for v in out.values():   # real model output first, then cache, fallback, placeholder
            v.sort(key=lambda r: (not r.get("is_model"), bool(r.get("placeholder"))))
        return out

    def _camera_frame(self, rec: dict, ref: Any) -> dict | None:
        if not isinstance(ref, str) or not ref:
            return None
        d: Path = rec["_dir"]
        p = d / ref if not Path(ref).is_absolute() else Path(ref)
        if not p.exists():
            p = self.localize(ref, d) or p
        name = Path(ref).name
        info: dict[str, Any] = {"image": name, "url": self.url(p) if p.exists() else None, "path": ref,
                                "source": source_card("usda_gin_camera"),
                                "note": ("Real USDA gin-camera frame, hand label Plastic, attached by GinSim to illustrate "
                                         "the event: it was not captured at this gin at this moment.")}
        f = next((x for x in self.frames() if x["id"] == _stem(name)), None)
        if f:
            info.update({"hand": f["hand"], "usda": f["usda"], "usda_raw": f["usda_raw"], "day": f["day"],
                         "time": f["time"], "cosmos": f.get("cosmos")})
        else:
            info.setdefault("hand", "plastic")
        return info

    def _session_summary(self, rec: dict) -> dict:
        seq = str(rec.get("sequence_name"))
        d: Path = rec["_dir"]
        events = self.session_events(seq)
        types: dict[str, int] = {}
        for e in events:
            types[str(e.get("type"))] = types.get(str(e.get("type")), 0) + 1
        vid = d / "video.mp4"
        poster = d / str(rec.get("poster") or "poster.jpg")
        exp = self._explains_for(seq, events)
        vrec = self.record(str(rec.get("video_seq"))) if rec.get("video_seq") else None
        return {**{k: v for k, v in _public_meta(rec).items() if k not in ("calibration", "signals", "signal_stats", "files")},
                "synthetic": True, "label": SIM_LABEL,
                "video_url": self.url(vid) if vid.exists() else None,
                "poster_url": self.url(poster) if poster.is_file() else None,
                "video_note": rec.get("video_note") or DEFAULT_VIDEO_NOTE,
                "video_title": (vrec or {}).get("title"), "video_year": (vrec or {}).get("year"),
                "video_source": source_card(rec.get("video_source_id") or (vrec or {}).get("source_id")),
                "anomaly_counts": types, "n_events": len(events),
                "events_brief": [{"index": i, "type": e.get("type"), "label": anomaly_info(e.get("type"))["label"],
                                  "t_start": e.get("t_start"), "t_end": e.get("t_end"), "severity": e.get("severity")}
                                 for i, e in enumerate(events)],
                "n_explained": sum(1 for v in exp.values() if v), "n_explained_model": sum(1 for v in exp.values() if any(r["is_model"] for r in v)),
                "has_signals": (d / "signals.parquet").exists()}

    def sessions(self) -> list[dict]:
        return [self._session_summary(r) for r in self.session_records()]

    def session(self, seq: str) -> dict:
        rec = self._session_rec(seq)
        events = self.session_events(seq)
        stats = self._event_stats(seq, events)
        exps = self._explains_for(seq, events)
        evs = []
        for i, e in enumerate(events):
            ai = anomaly_info(e.get("type"))
            evs.append({**e, "index": i, "label": ai["label"], "color": ai["color"], "type_what": ai["what"],
                        "signal_stats": stats[i] if i < len(stats) else {}, "simulated": True,
                        "camera_frame_info": self._camera_frame(rec, e.get("camera_frame")),
                        "explanations": exps.get(i, [])})
        summ = self._session_summary(rec)
        cal = _calibration_rows(rec.get("calibration"))
        return {**summ, "events": evs, "calibration": cal, "source": source_card(rec.get("source_id") or "ginsim"),
                "honesty": {"signals": f"{SIM_LABEL}: {SIM_NOTE}", "video": summ["video_note"],
                            "camera_frames": "Camera frames at plastic events are real USDA gin-camera images (hand label "
                                             "Plastic), attached for illustration, not captured with these signals."},
                "explain_results": [r for v in exps.values() for r in v],
                "signals": [signal_info(c) for c in (self.signal_columns(self.session_signals_df(seq))
                                                    if summ["has_signals"] else [])]}

    def sim_step(self) -> dict:
        """The GinSim step for the How-it-works strip (between Mosaico and Curator), always labelled simulated."""
        ss = self.sessions()
        n_ev = sum(s["n_events"] for s in ss)
        n_exp = sum(s["n_explained"] for s in ss)
        n_model = sum(s["n_explained_model"] for s in ss)
        return {"id": "ginsim", "name": "GinSim", "simulated": True, "label": "SIMULATED",
                "status": "sim" if ss else "empty", "metric": f"{len(ss)} sessions" if ss else "no sessions",
                "detail": (f"{n_ev} anomalies · {sum(1 for s in ss if s.get('video_url'))} with real footage · "
                           f"{n_model}/{n_exp} explained by Cosmos 3" if ss else
                           "gin.sim has not written generated/SIM_* yet"),
                "source": "gin.sim -> generated/SIM_* (synthetic: true; footage cut from the real VID_* records)"}

    # ------------------------------------------------------------------ sources & pipeline
    def sources(self) -> list[dict]:
        recs = self.records()
        raw = self.root / "raw"
        out = []
        for sid in gconf.SOURCES:
            c = source_card(sid)
            mine = [r for r in recs if r.get("source_id") == sid]
            c.update({"records": len(mine), "raw_present": (raw / sid).is_dir() and any((raw / sid).iterdir()),
                      "kinds": sorted({r.get("kind") for r in mine if r.get("kind")})})
            out.append(c)
        return out

    def pipeline(self, llm: dict | None = None) -> list[dict]:
        """The 5 steps with live counts, each naming where its numbers come from."""
        kc = self.kind_counts()
        recs = self.records()
        srcs = [s for s in self.sources() if not s.get("synthetic")]
        loaded = [s for s in srcs if s["records"]]
        raw = [s for s in srcs if s["raw_present"]]
        mos = mosaico_status()
        cur = self.curator_info()
        cs = self.cosmos_summary()
        ev = _read_json(self.cache_gin / "eval.json") if (self.cache_gin / "eval.json").exists() else None
        model_total = sum(t["model"] for t in cs["tasks"].values())
        any_total = sum(t["total"] for t in cs["tasks"].values())
        cam = self.camera_summary()
        steps = [
            {"id": "data", "name": "Real data", "status": "ok" if recs else "empty",
             "metric": f"{len(loaded)}/{len(srcs)} sources",
             "detail": " · ".join(_plural(n, w) for n, w in ((cam["n_frames"], "camera frame"), (kc.get("lint_lot", 0), "lint lot"),
                                                              (kc.get("plastic_run", 0), "plastic run"), (kc.get("video", 0), "video"))),
             "source": f"gin.fetch -> raw/ ({len(raw)} sources downloaded); USDA-ARS, USDA NRCS, Internet Archive",
             "items": [{"id": s["id"], "title": s["short"], "records": s["records"], "raw": s["raw_present"],
                        "license": s["license"], "internal_only": s["internal_only"]} for s in srcs]},
            {"id": "mosaico", "name": "Mosaico", "status": "ok" if mos["online"] else ("offline" if recs else "empty"),
             "metric": f"{mos.get('sequences', len(recs))} sequences",
             "detail": " · ".join(f"{v} {k}" for k, v in sorted(kc.items())) or "no records yet",
             "source": mos["detail"] + ("" if mos["module"] else " (gin.mosaico.query not importable)")},
            {"id": "curator", "name": "Cosmos Curator", "status": "ok" if cur["available"] else "empty",
             "metric": f"{cur['kept']}/{cur['total']} kept" if cur["available"] else "no manifest",
             "detail": (" · ".join(f"{v['kept']}/{v['total']} {k}" for k, v in cur["by_media_type"].items())
                        + (f" · captions: {', '.join(m + (' (template, not a VLM)' if 'template' in m else '') for m in cur['caption_models'])}"
                           if cur["caption_models"] else ""))
             if cur["available"] else "gin.curate has not written curated/manifest.jsonl yet",
             "source": "curated/manifest.jsonl" + (" · some Curator stages skipped" if cur["skipped_stages"] else "")},
            {"id": "cosmos", "name": "Cosmos 3", "status": ("ok" if model_total else ("warn" if any_total else "empty")),
             "metric": f"{model_total} model results" if any_total else "no results",
             "detail": (" · ".join(f"{t['total']} {k.replace('_', '-')}" for k, t in cs["tasks"].items() if t["total"])
                        + (f" · eval accuracy {_fmt_pct(_norm_eval(ev).get('cosmos', {}).get('accuracy'))}"
                           if isinstance(ev, dict) and _norm_eval(ev).get("cosmos", {}).get("accuracy") is not None else ""))
             if any_total else "gin.cosmos warm has not written cache/gin/ yet",
             "source": "cache/gin/warm_report.json · " + (", ".join(
                 f"{n} {s}" for s, n in _merge_sources(cs).items()) or "no results"),
             "by_source": _merge_sources(cs)},
            {"id": "copilot", "name": "Copilot", "status": "ok", "metric": (llm or {}).get("backend", "scripted"),
             "detail": (llm or {}).get("label", ""), "source": "Claude with tools over these files"
                                                               if (llm or {}).get("backend") == "claude"
                                                               else "scripted answers computed from these files (no LLM)"},
        ]
        return steps


# ----------------------------------------------------------------------------------------------- helpers
def _plural(n: int, w: str) -> str:
    return f"{n} {w}{'' if n == 1 else 's'}"


def _inside(p: Path, root: Path) -> bool:
    try:
        p.absolute().relative_to(root)
        return True
    except ValueError:
        return False


def _basename(v: Any) -> str | None:
    return Path(str(v).replace("\\", "/")).name if v else None


def _stem(v: Any) -> str:
    s = Path(str(v).replace("\\", "/")).name
    return re.sub(r"\.(png|jpe?g|webp)$", "", s, flags=re.I)


def _get(d: dict, *ks: str) -> Any:
    for k in ks:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _first(d: dict, *ks: str) -> Any:
    for k in ks:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return None


def _size_key(v: Any) -> str:
    return str(v or "").strip().lower()


def _fmt_pct(v: Any) -> str:
    v = _num(v)
    return "n/a" if v is None else f"{100 * v:.1f} %" if v <= 1 else f"{v:.1f} %"


def _merge_sources(cs: dict) -> dict:
    out: dict[str, int] = {}
    for t in cs["tasks"].values():
        for s, n in t["by_source"].items():
            out[s] = out.get(s, 0) + n
    return out


def _public_meta(rec: dict | None) -> dict:
    return {k: v for k, v in (rec or {}).items() if not k.startswith("_")}


def source_card(sid: str | None) -> dict:
    s = gconf.SOURCES.get(sid or "")
    if not s:
        return {"id": sid, "title": sid or "unknown source", "short": sid or "unknown", "license": None,
                "internal_only": False, "attribution": None}
    short = {"usda_gin_camera": "USDA gin-stream camera images", "usda_lint_cleaner": "USDA lint-cleaner trials",
             "usda_plastic_trials": "USDA plastic-removal trials", "usda_film_1919": "USDA film (1919)",
             "usda_nrcs_harvest_2020": "USDA NRCS harvest clips (2020)",
             "hoefler_film_1948": "Hoefler film (1948)",
             "ginsim": "GinSim (simulated signals)"}.get(sid, s["title"])
    return {"id": sid, "short": short, **s, "attribution": gconf.attribution(sid)}


def confusion(pairs: list[tuple[str | None, str | None]]) -> dict:
    """Confusion matrix rows = hand label, cols = predicted + 'none' (not determined). n counts every pair."""
    cols = CLASSES + ["none"]
    m = {t: {c: 0 for c in cols} for t in CLASSES}
    n = 0
    for t, p in pairs:
        if t not in m:
            continue
        m[t][p if p in CLASSES else "none"] += 1
        n += 1
    correct = sum(m[c][c] for c in CLASSES)
    decided = sum(m[t][c] for t in CLASSES for c in CLASSES)
    return {"classes": CLASSES, "cols": cols, "matrix": [[m[t][c] for c in cols] for t in CLASSES], "n": n,
            "accuracy": round(correct / n, 4) if n else None,
            "accuracy_decided": round(correct / decided, 4) if decided else None,
            "not_determined": sum(m[t]["none"] for t in CLASSES),
            "per_class": {c: {"n": sum(m[c].values()), "recall": round(m[c][c] / sum(m[c].values()), 4)
                              if sum(m[c].values()) else None} for c in CLASSES}}


def _matrix_from(obj: Any, classes: list[str] | None) -> dict | None:
    """list-of-lists (+ classes), {labels, matrix} (gin.cosmos) or {true: {pred: n}} -> confusion() shape."""
    if isinstance(obj, dict) and isinstance(obj.get("matrix"), list):
        return _matrix_from(obj["matrix"], obj.get("labels") or classes)
    if isinstance(obj, dict) and any(isinstance(v, dict) for v in obj.values()):
        pairs = []
        for t, row in obj.items():
            for p, k in (row or {}).items():
                pairs += [(norm_class(t), norm_class(p))] * int(_num(k) or 0)
        return confusion(pairs)
    if isinstance(obj, list) and obj and all(isinstance(r, list) for r in obj):
        labs = [norm_class(c) for c in (classes or CLASSES)]
        pairs = []
        for i, row in enumerate(obj):
            for j, k in enumerate(row):
                t = labs[i] if i < len(labs) else None
                p = labs[j] if j < len(labs) else None
                pairs += [(t, p)] * int(_num(k) or 0)
        return confusion(pairs)
    return None


def _norm_eval(raw: dict) -> dict:
    """Tolerant reader of cache/gin/eval.json: finds the Cosmos block and the USDA-model block."""
    classes = raw.get("classes") or raw.get("labels")
    out: dict[str, Any] = {"n": raw.get("n") or raw.get("n_frames"), "classes_raw": classes,
                           "generated_at": raw.get("generated_at") or raw.get("created") or raw.get("time"),
                           "notes": raw.get("notes") or raw.get("note")}

    def block(b: Any) -> dict | None:
        if not isinstance(b, dict):
            return None
        mat = None
        for k in ("confusion", "confusion_matrix", "matrix", "cm"):
            if k in b:
                mat = _matrix_from(b[k], b.get("classes") or b.get("labels") or classes)
                break
        res = {"accuracy": _num(b.get("accuracy") if b.get("accuracy") is not None else b.get("acc")),
               "n": b.get("n") or (mat or {}).get("n"), "confusion": mat,
               "sources": (b.get("counted_sources") or b.get("sources") or b.get("by_source")
                           or ({b["source"]: b.get("n")} if b.get("source") else None)),
               "excluded_sources": b.get("excluded_sources"), "n_excluded": b.get("n_excluded_not_model_output"),
               "n_unparseable": b.get("n_unparseable_real_outputs"), "n_selected": b.get("n_frames_selected"),
               "plastic_detection": b.get("plastic_detection"), "per_class_raw": b.get("per_class"),
               "model": b.get("model") or b.get("name") or (", ".join(b["models"]) if isinstance(b.get("models"), list) else None)}
        if res["accuracy"] is None and mat:
            res["accuracy"] = mat["accuracy"]
        return res

    cos = usda = None
    for k, v in raw.items():
        kl = k.lower()
        if not isinstance(v, dict):
            continue
        if cos is None and ("cosmos" in kl or kl in ("reasoner", "model")):
            cos = block(v)
        elif usda is None and any(s in kl for s in ("usda", "author", "pred", "vit", "baseline")):
            usda = block(v)
    if isinstance(raw.get("models"), dict):
        for k, v in raw["models"].items():
            kl = k.lower()
            if cos is None and "cosmos" in kl:
                cos = block(v)
            elif usda is None and any(s in kl for s in ("usda", "author", "pred", "vit")):
                usda = block(v)
    if cos is None and any(k in raw for k in ("confusion", "confusion_matrix", "matrix")):
        cos = block(raw)
    out["cosmos"] = cos or {}
    out["usda"] = usda or {}
    if out["n"] is None:
        out["n"] = (cos or {}).get("n")
    return out
