"""GinSim: simulated gin sensor streams for illustration, paired with REAL archival footage (docs/GIN.md section 7).

    python -m gin.sim [--sessions 8] [--seconds 90] [--seed 7] [--offline]

No public gin sensor recording exists, so GinSim generates physically coherent 10 Hz streams for a saw-gin plant
and pairs each session with an excerpt of a real film / clip already built by ``gin.mosaico ingest``. The signals
were NOT recorded with that footage (``meta.video_note`` says so); every record carries ``synthetic: true`` and
``source_id: "ginsim"``.

Each session: ``generated/SIM_<nn>_<video seq>/`` with ``meta.json``, ``signals.parquet``, ``events.jsonl``
(ground-truth anomaly windows), ``video.mp4`` (H.264 cut of the real footage, same length as the session),
``poster.jpg`` and ``camera_frames/`` (real USDA gin-camera frames hand-labelled Plastic, hard links, for
``plastic_contamination`` events). Without ``--offline`` the new sessions are also pushed to mosaicod (skipped
with a warning when it is unreachable; ``gin.mosaico ingest`` pushes them too).

Process model (one saw-gin plant, signals coupled; values outside the USDA calibration are labelled ``assumed``)
  * Seed cotton arrives at the wagon/module moisture ``m_in``; the tower dryer removes ``K_DRY`` %-points per degF
    above 120 degF; the moisture meter before the gin stand reads it through a first-order lag (tau 4 s); lint
    moisture follows ~6 s later at 0.78 x seed-cotton moisture.
  * Gin-stand motor load = idle load (saws turning empty, assumed 30 %) + cotton on the stand x running load, where
    the running load is 62-70 % across feeder speeds 41-66 % (USDA ``sgload`` / ``sgfrsped``) and rises 2.2 %-points
    per %-point of moisture (assumed). Saw speed 684 rpm (``ginspeed``) with induction-motor slip (0.2 rpm per % load).
  * Lint flow follows the feeder (plant rate assumed 25 bales/h at 55 % feeder, 480 lb bales), drops with wet cotton;
    the bale counter integrates it. Plant power = 50 % fans + 25 % gin stands (x load) + 25 % cleaners/press
    (x lint flow), scaled so the nominal point uses 39.5 kWh per bale (USDA-ARS 2009 energy audit, saw gins).
  * Lint-cleaner current = no-load 18 A + 14 A at nominal lint flow (assumed); fan static pressure 12.5-13.5 in. w.c.
    empty + 1 in. w.c. at nominal flow (assumed).

Anomalies (``ANOMALY_TYPES``): gin_stand_choke, high_moisture, over_drying, plastic_contamination, idle_running,
lint_cleaner_overload. Each changes its signals so the plots show it; every type appears at least once when
``--sessions`` >= 6.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from gin.config import SOURCES, attribution, generated_dir

log = logging.getLogger("gin.sim")

HZ = 10
SIM_VERSION = "ginsim-v1"
SOURCE_ID = "ginsim"

SIGNALS: dict[str, str] = {            # column -> unit (the unit is also in the column name)
    "gin_stand_load_pct": "% of full load",
    "saw_rpm": "rpm",
    "feeder_speed_pct": "% of full speed",
    "seed_cotton_moisture_pct": "% (before the gin stand)",
    "lint_moisture_pct": "% (after lint cleaning)",
    "dryer_air_temp_f": "degF",
    "lint_cleaner_rpm": "rpm",
    "lint_cleaner_amps": "A",
    "fan_static_inwc": "in. w.c.",
    "plant_power_kw": "kW",
    "lint_flow_lb_min": "lb/min",
    "bale_count": "bales (cumulative)",
    "plastic_detected": "0/1",
    "air_knife_fired": "0/1",
}
COLUMNS = ["t_ns", *SIGNALS]

ANOMALY_TYPES = ("gin_stand_choke", "high_moisture", "over_drying", "plastic_contamination", "idle_running",
                 "lint_cleaner_overload")
ANOMALY_SIGNALS: dict[str, list[str]] = {
    "gin_stand_choke": ["gin_stand_load_pct", "saw_rpm", "feeder_speed_pct", "lint_flow_lb_min"],
    "high_moisture": ["seed_cotton_moisture_pct", "lint_moisture_pct", "dryer_air_temp_f", "gin_stand_load_pct",
                      "lint_flow_lb_min"],
    "over_drying": ["seed_cotton_moisture_pct", "lint_moisture_pct", "dryer_air_temp_f"],
    "plastic_contamination": ["plastic_detected", "air_knife_fired"],
    "idle_running": ["lint_flow_lb_min", "gin_stand_load_pct", "plant_power_kw", "lint_cleaner_amps", "bale_count"],
    "lint_cleaner_overload": ["lint_cleaner_amps", "lint_cleaner_rpm", "plant_power_kw"],
}
ANOMALY_DURATION_S: dict[str, tuple[float, float]] = {
    "gin_stand_choke": (13.0, 20.0), "high_moisture": (34.0, 48.0), "over_drying": (30.0, 42.0),
    "plastic_contamination": (4.0, 8.0), "idle_running": (15.0, 26.0), "lint_cleaner_overload": (5.0, 9.0),
}
CONFLICTS = {("high_moisture", "over_drying"), ("over_drying", "high_moisture")}

# ------------------------------------------------------------------ calibration (docs/GIN.md section 7)
LOAD_RANGE = (62.0, 70.0)          # sgload, % of full load (saw gin, n=9)
SAW_RPM = 684.0                    # ginspeed of the saw gin (median of the saw-gin lots)
FEEDER_RANGE = (41.0, 66.0)        # sgfrsped, % of full speed
LC_RPM_RANGE = (640.0, 1103.0)     # lcspeed
SC_MOIST_RANGE = (4.1, 10.6)       # ovrmois, mean 6.6
SC_MOIST_MEAN = 6.6
LINT_MOIST_RANGE = (3.2, 9.4)      # premois
TURNOUT_RANGE = (30.0, 44.0)       # turnout
KWH_PER_BALE = 39.5                # USDA-ARS 2009 energy audit, saw gins
# assumed (no public source)
IDLE_LOAD = 30.0                   # gin stand running empty
RATE_BPH_AT_55 = 25.0              # plant ginning rate at 55 % feeder speed
BALE_LB = 480.0
K_DRY = 0.022                      # %-points of moisture removed per degF above 120 degF
DRYER_NORMAL = (190.0, 235.0)
LC_NOLOAD_A, LC_LOAD_A = 18.0, 14.0
FAN_EMPTY = (12.5, 13.5)

CALIBRATION: dict[str, dict] = {
    "gin_stand_load_pct": {"range": [62.0, 70.0], "unit": "% of full load",
                           "basis": "USDA lint-cleaner trials: sgload (saw gin, n=9)",
                           "note": "normal running range; idle 30 % (saws turning empty) and the coupling to feeder "
                                   "speed and moisture are assumed"},
    "saw_rpm": {"range": [684.0, 684.0], "unit": "rpm", "basis": "USDA lint-cleaner trials: ginspeed",
                "note": "saw-gin speed ~684 rpm (median of the saw-gin lots); slip vs load assumed"},
    "feeder_speed_pct": {"range": [41.0, 66.0], "unit": "% of full speed", "basis": "USDA lint-cleaner trials: sgfrsped"},
    "lint_cleaner_rpm": {"range": [640.0, 1103.0], "unit": "rpm", "basis": "USDA lint-cleaner trials: lcspeed"},
    "seed_cotton_moisture_pct": {"range": [4.1, 10.6], "unit": "%", "mean": 6.6,
                                 "basis": "USDA lint-cleaner trials: ovrmois (before the gin)"},
    "lint_moisture_pct": {"range": [3.2, 9.4], "unit": "%", "basis": "USDA lint-cleaner trials: premois"},
    "turnout_pct": {"range": [30.0, 44.0], "unit": "% (session parameter, not a column)",
                    "basis": "USDA lint-cleaner trials: turnout"},
    "plant_power_kw": {"range": None, "unit": "kW", "kwh_per_bale": 39.5,
                       "basis": "USDA-ARS 2009 energy audit",
                       "note": "39.5 kWh per bale average for saw gins at the nominal rate; split 50 % fans / 25 % gin "
                               "stands / 25 % cleaners and press is assumed"},
    "lint_flow_lb_min": {"range": None, "unit": "lb/min", "basis": "assumed",
                         "note": "plant rate 25 bales/h at 55 % feeder speed, 480 lb bales"},
    "bale_count": {"range": None, "unit": "bales", "basis": "assumed", "note": "integral of lint flow / 480 lb"},
    "dryer_air_temp_f": {"range": [190.0, 235.0], "unit": "degF", "basis": "assumed",
                         "note": "normal tower-dryer air temperature; no public source in this demo"},
    "fan_static_inwc": {"range": [12.5, 14.5], "unit": "in. w.c.", "basis": "assumed",
                        "note": "conveying-fan static pressure; no public source in this demo"},
    "lint_cleaner_amps": {"range": [18.0, 34.0], "unit": "A", "basis": "assumed",
                          "note": "no-load 18 A + 14 A at nominal lint flow"},
    "plastic_detected": {"range": [0, 1], "unit": "0/1", "basis": "assumed",
                         "note": "camera detection pulses; the attached frames are REAL USDA gin-camera images"},
    "air_knife_fired": {"range": [0, 1], "unit": "0/1", "basis": "assumed", "note": "fires ~0.2 s after a detection"},
}

# ------------------------------------------------------------------ footage windows (chosen by looking at the films)
# Each window is a contiguous span of the real video record that shows gin machinery or plant activity, with no
# title card, intertitle or archive slate in it (checked on frame contact sheets, 0.5-6 s steps, 2026-12-07;
# intertitle boundaries found where >85 % of pixels are dark and confirmed by eye). Sessions take up to --seconds
# from a window; a window used twice is cut from its other end.
FOOTAGE_WINDOWS: dict[str, list[dict]] = {
    "VID_HOEFLER1948": [
        {"id": "hoefler_gin_plant", "t0": 299.0, "t1": 442.5, "step": "gin_feeding/ginning/bale_press",
         "shows": "1948 gin plant: trailers of seed cotton queued in the gin yard, a tractor pulls one under the suction "
                  "shed, a worker swings the suction telescope into the cotton, seed cotton feeding the gin stands "
                  "(saw gin, '80 SAWS'), lint inside the condenser, the bale press, a bale tagged and the bale yard"},
    ],
    "VID_USDA1919": [
        {"id": "usda1919_lint_flue", "t0": 194.0, "t1": 274.0, "step": "ginning/lint_cleaning",
         "shows": "1919 gin stand interior: saw cylinder and ribs, lint brush, lint flue and air-blast nozzle "
                  "(labelled with signs), a worker at the gin saws, lint conveyed toward the press"},
        {"id": "usda1919_loading", "t0": 382.0, "t1": 491.5, "step": "gin_feeding/warehouse",
         "shows": "1919 gin platform: a farmer's wagon at the gin loading seed cotton back and a bale rolled down "
                  "the skids, the wagon pulls away"},
        {"id": "usda1919_bale_press", "t0": 295.5, "t1": 376.0, "step": "bale_press",
         "shows": "1919 baling: workers tramp lint into the press box, the press closes, the bale is tied and "
                  "rolled out"},
        {"id": "usda1919_gin_yard", "t0": 49.5, "t1": 117.0, "step": "gin_feeding",
         "shows": "1919 gin yard: horse-drawn wagons of seed cotton queue at the gin, a wagon is weighed and "
                  "unloaded through the suction conveyor into the gin"},
    ],
}
# NRCS 2020 module-builder clips (used for "module feeding" sessions when gin.fetch downloaded them)
NRCS_MODULE_SEQS = ("VID_NRCS_1119", "VID_NRCS_1127", "VID_NRCS_2035", "VID_NRCS_1077", "VID_NRCS_1313")
FILM_ORDER = ("VID_HOEFLER1948", "VID_USDA1919")


# ------------------------------------------------------------------ small numeric helpers
def seed_for(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts, default=str).encode()).digest()[:8], "little")


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def window_env(t: np.ndarray, a: float, b: float, ramp: float) -> np.ndarray:
    """0..1 envelope on [a, b] with smooth ramps of ``ramp`` seconds inside the window."""
    ramp = max(1e-3, min(ramp, (b - a) / 2))
    return smoothstep((t - a) / ramp) * smoothstep((b - t) / ramp)


def lag(x: np.ndarray, tau_s: float, hz: float = HZ) -> np.ndarray:
    """First-order lag (exponential smoothing), starting at x[0]."""
    if tau_s <= 0:
        return x.copy()
    a = math.exp(-1.0 / (tau_s * hz))
    y = np.empty_like(x, dtype=float)
    acc = float(x[0])
    for i, v in enumerate(x):
        acc = a * acc + (1 - a) * float(v)
        y[i] = acc
    return y


def delay(x: np.ndarray, seconds: float, hz: float = HZ) -> np.ndarray:
    n = int(round(seconds * hz))
    if n <= 0:
        return x.copy()
    return np.concatenate([np.full(n, x[0]), x[:-n]])


def smooth_noise(rng: np.random.Generator, n: int, sigma: float, corner_hz: float = 0.5) -> np.ndarray:
    """Low-pass filtered gaussian noise with standard deviation ``sigma``."""
    if sigma <= 0:
        return np.zeros(n)
    tau = 1.0 / (2 * math.pi * corner_hz)
    warm = int(5 * tau * HZ)                       # settle the filter first (no start-up transient)
    y = lag(rng.normal(0, 1, n + warm), tau)[warm:]
    s = y.std()
    return y / s * sigma if s > 0 else y


# ------------------------------------------------------------------ inputs: footage + real Plastic frames
@dataclass
class Footage:
    video_seq: str
    window_id: str
    t0: float                 # offset into the video record
    duration: float
    shows: str
    step: str
    video_path: Path
    meta: dict                # the video record's meta.json


def video_records(gen: Path) -> dict[str, dict]:
    out = {}
    for d in sorted(gen.glob("VID_*")):
        mp = d / "meta.json"
        if mp.is_file() and (d / "video.mp4").is_file():
            try:
                m = json.loads(mp.read_text())
            except json.JSONDecodeError:
                continue
            if m.get("kind") == "video":
                out[m["sequence_name"]] = m
    return out


def available_windows(gen: Path, log_fn=log.warning) -> list[tuple[str, dict]]:
    """Footage windows of the video records that exist, interleaved films first, then NRCS module clips."""
    vids = video_records(gen)
    per_film = []
    for seq in FILM_ORDER:
        if seq not in vids:
            log_fn(f"gin.sim: {seq} not in {gen} (run python -m gin.fetch && python -m gin.mosaico ingest) - "
                   "its footage windows are skipped")
            continue
        dur = float(vids[seq].get("duration_s") or 0)
        ws = [w for w in FOOTAGE_WINDOWS[seq] if w["t1"] <= dur + 0.05]
        per_film.append([(seq, w) for w in ws])
    order: list[tuple[str, dict]] = []
    for k in range(max((len(f) for f in per_film), default=0)):
        for f in per_film:
            if k < len(f):
                order.append(f[k])
    for seq in NRCS_MODULE_SEQS:
        if seq in vids and (vids[seq].get("duration_s") or 0) >= 20:
            dur = float(vids[seq]["duration_s"])
            order.append((seq, {"id": f"{seq.lower()}_module", "t0": 0.5, "t1": round(dur - 0.5, 3),
                                "step": "module_building",
                                "shows": f"2020 module building (the step before the gin): {vids[seq].get('scene')}",
                                "module_feeding": True}))
    return order


def plan_footage(n: int, seconds: float, gen: Path) -> list[Footage]:
    wins = available_windows(gen)
    if not wins:
        return []
    vids = video_records(gen)
    uses: dict[str, int] = {}
    out = []
    for i in range(n):
        seq, w = wins[i % len(wins)]
        k = uses.get(w["id"], 0)
        uses[w["id"]] = k + 1
        span = w["t1"] - w["t0"]
        dur = round(min(float(seconds), span), 1)
        room = span - dur
        off = 0.0 if k % 2 == 0 else room          # a reused window is cut from its other end
        out.append(Footage(seq, w["id"], round(w["t0"] + off, 2), dur, w["shows"], w["step"],
                           gen / seq / "video.mp4", vids[seq]))
    return out


def plastic_frames(gen: Path) -> list[dict]:
    """Real USDA gin-camera frames hand-labelled Plastic, with the image on disk (from the camera_day records)."""
    out = []
    for d in sorted(gen.glob("CAM_*")):
        fp = d / "frames.parquet"
        if not fp.is_file():
            continue
        df = pd.read_parquet(fp)
        df = df[(df["true_class"] == "Plastic") & df["image"].notna()]
        for r in df.itertuples():
            p = d / r.image
            if p.is_file():
                out.append({"sequence_name": d.name, "image": r.image, "image_name": r.image_name,
                            "date_time": getattr(r, "date_time", None), "path": p})
    out.sort(key=lambda r: (r["sequence_name"], r["image"]))
    return out


# ------------------------------------------------------------------ anomaly plan
def plan_anomalies(n_sessions: int, rng: np.random.Generator) -> list[list[str]]:
    """1-3 anomaly types per session; every type at least once when n_sessions >= len(ANOMALY_TYPES)."""
    primaries = []
    while len(primaries) < n_sessions:
        primaries += list(rng.permutation(ANOMALY_TYPES))
    plans = []
    for i in range(n_sessions):
        k = int(rng.choice([1, 2, 3], p=[0.3, 0.45, 0.25]))
        types = [str(primaries[i])]
        pool = [t for t in ANOMALY_TYPES if t not in types and (types[0], t) not in CONFLICTS]
        for t in rng.permutation(pool):
            if len(types) >= k:
                break
            if all((x, t) not in CONFLICTS for x in types):
                types.append(str(t))
        plans.append(types)
    return plans


def place_windows(types: list[str], duration: float, rng: np.random.Generator,
                  gap: float = 3.0) -> list[tuple[str, float, float]]:
    """Non-overlapping [a, b] windows inside the session (long anomalies placed first). Drops what does not fit."""
    placed: list[tuple[str, float, float]] = []
    for t in sorted(types, key=lambda x: -ANOMALY_DURATION_S[x][1]):
        lo, hi = ANOMALY_DURATION_S[t]
        for _ in range(300):
            d = float(rng.uniform(lo, hi))
            if d > duration - 2 * gap:
                d = duration - 2 * gap
            if d < lo * 0.6:
                break
            a = float(rng.uniform(gap, duration - gap - d))
            b = a + d
            if all(b + gap <= pa or a >= pb + gap for _, pa, pb in placed):
                placed.append((t, round(a, 1), round(b, 1)))
                break
    if not placed:                       # short session: nothing fitted -> the shortest planned (or any short) type
        for t in sorted(types, key=lambda x: ANOMALY_DURATION_S[x][0]) + ["plastic_contamination",
                                                                          "lint_cleaner_overload"]:
            lo, _ = ANOMALY_DURATION_S[t]
            if lo <= duration - 2 * gap:
                a = float(rng.uniform(gap, duration - gap - lo))
                placed.append((t, round(a, 1), round(a + lo, 1)))
                break
    return sorted(placed, key=lambda x: x[1])


# ------------------------------------------------------------------ the simulator
@dataclass
class SessionParams:
    feeder_sp: float
    lc_rpm_sp: float
    turnout_pct: float
    m_target: float
    dryer_t0: float
    fan_empty: float
    bale_start: int
    bale_frac0: float
    rate_bph: float
    flow_nom: float
    power_nom_kw: float


def draw_params(rng: np.random.Generator) -> SessionParams:
    feeder = round(float(rng.uniform(46.0, 60.0)), 1)
    rate = RATE_BPH_AT_55 * feeder / 55.0
    flow_nom = rate * BALE_LB / 60.0
    return SessionParams(
        feeder_sp=feeder, lc_rpm_sp=float(round(rng.uniform(700.0, 1050.0) / 5) * 5),
        turnout_pct=round(float(rng.uniform(33.0, 41.0)), 1),
        m_target=round(float(np.clip(rng.normal(SC_MOIST_MEAN, 0.4), 5.9, 7.3)), 2),
        dryer_t0=round(float(rng.uniform(*DRYER_NORMAL)), 1), fan_empty=round(float(rng.uniform(*FAN_EMPTY)), 2),
        bale_start=int(rng.integers(40, 400)), bale_frac0=float(rng.uniform(0.0, 1.0)), rate_bph=round(rate, 2),
        flow_nom=flow_nom, power_nom_kw=KWH_PER_BALE * rate)


def running_load(feeder: np.ndarray | float, m: np.ndarray | float) -> np.ndarray | float:
    """Gin-stand load with cotton on the stand: 62-70 % over feeder 41-66 % (sgload/sgfrsped), +2.2 per % moisture."""
    return LOAD_RANGE[0] + (np.asarray(feeder) - FEEDER_RANGE[0]) * (LOAD_RANGE[1] - LOAD_RANGE[0]) / (
        FEEDER_RANGE[1] - FEEDER_RANGE[0]) + 2.2 * (np.asarray(m) - SC_MOIST_MEAN)


def simulate_signals(duration: float, p: SessionParams, windows: list[tuple[str, float, float]],
                     rng: np.random.Generator) -> tuple[pd.DataFrame, list[dict]]:
    """10 Hz signals + per-event details (times, peaks) for the planned anomaly windows."""
    n = int(round(duration * HZ))
    t = np.arange(n) / HZ
    details: list[dict] = []

    # ---- moisture chain: incoming moisture, dryer, meter lag
    dryer = p.dryer_t0 + smooth_noise(rng, n, 1.6, 0.05)
    m_in = p.m_target + K_DRY * (p.dryer_t0 - 120.0) + smooth_noise(rng, n, 0.12, 0.02)
    for typ, a, b in windows:
        if typ == "high_moisture":
            peak = float(rng.uniform(9.1, 9.8))
            dT = float(rng.uniform(40.0, 60.0))                       # dryer controller responds (but cannot keep up)
            env = window_env(t, a, b, 6.0)
            m_in = m_in + env * (peak - p.m_target + K_DRY * dT)
            dryer = dryer + lag(env, 5.0) * dT
            details.append({"type": typ, "a": a, "b": b, "target_peak": peak, "dryer_rise_f": dT})
        elif typ == "over_drying":
            low = float(rng.uniform(3.75, 4.25))
            dT = (p.m_target - low) / K_DRY
            env = window_env(t, a, b, 5.0)
            dryer = dryer + env * dT
            details.append({"type": typ, "a": a, "b": b, "target_low": low, "dryer_rise_f": dT})
    m_sc = lag(m_in - K_DRY * (dryer - 120.0), 4.0) + rng.normal(0, 0.03, n)
    lint_m = 0.78 * delay(m_sc, 6.0) + 0.25 + rng.normal(0, 0.03, n)

    # ---- cotton presence (idle running = saws and feeder turn, no seed cotton arrives)
    presence = np.ones(n)
    for typ, a, b in windows:
        if typ == "idle_running":
            presence = presence * (1 - window_env(t, a, b, 2.0))
            details.append({"type": typ, "a": a, "b": b})
    feeder = p.feeder_sp + smooth_noise(rng, n, 0.25, 0.2)
    on_stand = lag(delay(presence, 1.0), 0.8)
    at_lint = lag(delay(presence, 3.0), 0.8)

    load = IDLE_LOAD + (running_load(feeder, m_sc) - IDLE_LOAD) * on_stand + smooth_noise(rng, n, 0.5, 0.5)
    rpm_sag = np.zeros(n)
    flow_gate = np.ones(n)

    # ---- gin stand choke: load climbs past ~95 %, saw rpm sags, feeder trips, lint stops, restart
    for typ, a, b in windows:
        if typ != "gin_stand_choke":
            continue
        peak = float(rng.uniform(97.0, 104.0))
        tr = float(rng.uniform(4.0, 6.0))
        hold = float(rng.uniform(2.0, 3.5))
        restart = min(4.0, (b - a) - tr - hold - 2.0)
        sag_max = float(rng.uniform(35.0, 60.0))
        i_a = int(a * HZ)
        base = float(np.mean(load[max(0, i_a - 20):i_a + 1]))
        t1, t2, t3 = a + tr, a + tr + hold, b - restart
        tgt = np.full(n, np.nan)
        m1 = (t >= a) & (t < t1)
        tgt[m1] = base + (peak - base) * smoothstep((t[m1] - a) / tr)
        m2 = (t >= t1) & (t < t2)
        tgt[m2] = peak - 2.0 * (t[m2] - t1) / hold
        m3 = (t >= t2) & (t < t3)
        tgt[m3] = IDLE_LOAD + (peak - 2.0 - IDLE_LOAD) * np.exp(-(t[m3] - t2) / 1.5)
        m4 = (t >= t3) & (t <= b)
        tgt[m4] = IDLE_LOAD + (base - IDLE_LOAD) * smoothstep((t[m4] - t3) / max(restart - 0.5, 0.5))
        win = ~np.isnan(tgt)
        load[win] = tgt[win] + rng.normal(0, 0.4, int(win.sum()))
        trip = float(t[np.argmax(win & (load >= 95.0))]) if np.any(win & (load >= 95.0)) else t1
        # feeder trips to 0 within 0.5 s, restarts (ramps back) after the roll is cleared
        f_mult = np.ones(n)
        f_mult[(t >= trip) & (t < t3)] = 0.0
        md = (t >= trip) & (t < trip + 0.5)
        f_mult[md] = 1 - (t[md] - trip) / 0.5
        mu = (t >= t3) & (t <= b)
        f_mult[mu] = smoothstep((t[mu] - t3) / max(restart - 0.5, 0.5))
        feeder = feeder * f_mult
        rpm_sag += sag_max * np.clip(np.nan_to_num((load - base) / (peak - base)), 0, 1) * win
        g = np.ones(n)
        m_pack = (t >= a) & (t < trip)
        g[m_pack] = 1 - 0.7 * (t[m_pack] - a) / max(trip - a, 0.1)
        g[(t >= trip) & (t < t3 + 2.0)] = 0.0
        mr = (t >= t3 + 2.0) & (t <= b + 1.0)
        g[mr] = smoothstep((t[mr] - t3 - 2.0) / max(b + 1.0 - t3 - 2.0, 0.5))
        flow_gate = flow_gate * lag(g, 0.4)
        details.append({"type": typ, "a": a, "b": b, "trip_s": round(trip, 1), "restart_s": round(t3, 1),
                        "target_peak": peak})

    saw_rpm = SAW_RPM + 0.2 * (66.0 - load) - rpm_sag + rng.normal(0, 0.35, n)
    feeder = np.clip(feeder, 0.0, 100.0)

    # ---- lint flow, bale counter
    wet_penalty = 1.0 - 0.07 * np.clip(m_sc - 7.2, 0.0, None)
    flow = p.flow_nom * (np.clip(feeder, 0, None) / p.feeder_sp) * at_lint * wet_penalty * flow_gate
    flow = np.clip(flow * (1 + smooth_noise(rng, n, 0.015, 0.3)), 0.0, None)
    lint_lb = np.cumsum(flow) / (60.0 * HZ)
    bale_count = p.bale_start + np.floor(p.bale_frac0 + lint_lb / BALE_LB).astype(int)

    # ---- lint cleaner
    lc_amps = LC_NOLOAD_A + LC_LOAD_A * flow / p.flow_nom + smooth_noise(rng, n, 0.35, 0.5)
    lc_rpm = p.lc_rpm_sp - 0.05 * (lc_amps - (LC_NOLOAD_A + LC_LOAD_A)) + smooth_noise(rng, n, 1.2, 0.3)
    for typ, a, b in windows:
        if typ != "lint_cleaner_overload":
            continue
        ratio = float(rng.uniform(1.5, 1.9))
        sag = float(rng.uniform(0.03, 0.06))
        env = window_env(t, a, b, 1.0)
        nominal = LC_NOLOAD_A + LC_LOAD_A
        lc_amps = lc_amps + env * nominal * (ratio - 1)
        lc_rpm = lc_rpm - env * p.lc_rpm_sp * sag
        details.append({"type": typ, "a": a, "b": b, "ratio": ratio, "rpm_sag_frac": sag})

    # ---- fans, plant power
    fan = p.fan_empty + 1.0 * flow / p.flow_nom + rng.normal(0, 0.03, n)
    load_nom = float(running_load(p.feeder_sp, p.m_target))
    power = p.power_nom_kw * (0.50 + 0.25 * load / load_nom + 0.25 * flow / p.flow_nom)
    power = power + 0.68 * (lc_amps - (LC_NOLOAD_A + LC_LOAD_A * flow / p.flow_nom))   # extra lint-cleaner kW
    power = power * (1 + rng.normal(0, 0.004, n))

    # ---- plastic: camera detection pulses + air knife 0.2 s later
    plastic = np.zeros(n, dtype=np.int8)
    knife = np.zeros(n, dtype=np.int8)
    for typ, a, b in windows:
        if typ != "plastic_contamination":
            continue
        k = int(rng.integers(1, 4))
        span = max(b - a - 2.0, 0.6)
        starts = sorted(float(a + 0.5 + span * (j + rng.uniform(0.1, 0.7)) / k) for j in range(k))
        dets = []
        for s0 in starts:
            dur = float(rng.uniform(0.3, 0.6))
            i0, i1 = int(round(s0 * HZ)), int(round((s0 + dur) * HZ))
            plastic[i0:max(i1, i0 + 1)] = 1
            j0 = i0 + 2
            knife[j0:j0 + 3] = 1
            dets.append({"t_detect_s": round(s0, 1), "detect_s": round(dur, 1), "t_air_knife_s": round(j0 / HZ, 1)})
        details.append({"type": typ, "a": a, "b": b, "detections": dets})

    df = pd.DataFrame({
        "t_ns": (np.arange(n) * (1_000_000_000 // HZ)).astype("int64"),
        "gin_stand_load_pct": np.round(load, 1),
        "saw_rpm": np.round(saw_rpm, 1),
        "feeder_speed_pct": np.round(feeder, 1),
        "seed_cotton_moisture_pct": np.round(m_sc, 2),
        "lint_moisture_pct": np.round(lint_m, 2),
        "dryer_air_temp_f": np.round(dryer, 1),
        "lint_cleaner_rpm": np.round(lc_rpm, 1),
        "lint_cleaner_amps": np.round(lc_amps, 1),
        "fan_static_inwc": np.round(fan, 2),
        "plant_power_kw": np.round(power, 1),
        "lint_flow_lb_min": np.round(flow, 1),
        "bale_count": bale_count.astype("int64"),
        "plastic_detected": plastic,
        "air_knife_fired": knife,
    })
    return df[COLUMNS], sorted(details, key=lambda d: d["a"])


# ------------------------------------------------------------------ events (ground truth)
def _sev(x: float, med: float, high: float, reverse: bool = False) -> str:
    if reverse:
        return "high" if x <= high else "med" if x <= med else "low"
    return "high" if x >= high else "med" if x >= med else "low"


def build_events(df: pd.DataFrame, details: list[dict], p: SessionParams, frames: list[dict]) -> list[dict]:
    """Ground-truth event rows ``{type, t_start, t_end, severity, signals, note, peak, synthetic, camera_frame?}``;
    the numbers in the note are read back from the generated signals."""
    t = df["t_ns"].to_numpy() / 1e9
    out = []
    fi = 0
    for d in details:
        typ, a, b = d["type"], d["a"], d["b"]
        w = (t >= a) & (t <= b)
        pre = (t >= max(0, a - 10)) & (t < a)
        pre = pre if pre.any() else ~w
        col = lambda c: df[c].to_numpy()  # noqa: E731
        ev: dict[str, Any] = {"type": typ, "t_start": round(a, 1), "t_end": round(b, 1), "severity": "low",
                              "signals": list(ANOMALY_SIGNALS[typ]), "note": "", "peak": {}, "synthetic": True}
        if typ == "gin_stand_choke":
            pk, rmin = float(col("gin_stand_load_pct")[w].max()), float(col("saw_rpm")[w].min())
            base = float(col("gin_stand_load_pct")[pre].mean())
            ev["severity"] = _sev(pk, 98.0, 101.5)
            ev["peak"] = {"gin_stand_load_pct": pk, "saw_rpm_min": rmin, "feeder_speed_pct_min":
                          float(col("feeder_speed_pct")[w].min()), "lint_flow_lb_min_min": float(col("lint_flow_lb_min")[w].min())}
            ev["note"] = (f"SIMULATED gin-stand choke: load climbed from {base:.0f} % to {pk:.0f} % of full load, saw speed "
                          f"sagged to {rmin:.0f} rpm, the feeder tripped to 0 % at {d['trip_s']:.1f} s and restarted at "
                          f"{d['restart_s']:.1f} s; lint flow stopped while the seed roll was cleared.")
            ev["trip_s"], ev["restart_s"] = d["trip_s"], d["restart_s"]
        elif typ == "high_moisture":
            pk = float(col("seed_cotton_moisture_pct")[w].max())
            above = float((col("seed_cotton_moisture_pct")[w] > 8.5).sum() / HZ)
            ld = float(col("gin_stand_load_pct")[w].max())
            fl = float(col("lint_flow_lb_min")[w].min())
            flow0 = float(col("lint_flow_lb_min")[pre].mean())
            ev["severity"] = _sev(pk, 9.3, 9.6)
            ev["peak"] = {"seed_cotton_moisture_pct": pk, "seconds_above_8_5": above,
                          "dryer_air_temp_f": float(col("dryer_air_temp_f")[w].max()), "gin_stand_load_pct": ld,
                          "lint_flow_lb_min_min": fl}
            ev["note"] = (f"SIMULATED wet seed cotton: moisture before the gin rose to {pk:.1f} % (> 8.5 % for {above:.0f} s) "
                          f"although the dryer went up to {ev['peak']['dryer_air_temp_f']:.0f} degF; gin-stand load rose to "
                          f"{ld:.0f} % and lint flow fell from {flow0:.0f} to {fl:.0f} lb/min.")
        elif typ == "over_drying":
            lo = float(col("seed_cotton_moisture_pct")[w].min())
            below = float((col("seed_cotton_moisture_pct")[w] < 4.5).sum() / HZ)
            tmax = float(col("dryer_air_temp_f")[w].max())
            ev["severity"] = _sev(lo, 4.2, 3.9, reverse=True)
            ev["peak"] = {"seed_cotton_moisture_pct_min": lo, "seconds_below_4_5": below, "dryer_air_temp_f": tmax,
                          "lint_moisture_pct_min": float(col("lint_moisture_pct")[w].min())}
            ev["note"] = (f"SIMULATED over-drying: dryer air at {tmax:.0f} degF drove seed-cotton moisture down to {lo:.1f} % "
                          f"(< 4.5 % for {below:.0f} s), lint moisture {ev['peak']['lint_moisture_pct_min']:.1f} %: risk of "
                          "static electricity, fiber breakage and short fibers.")
        elif typ == "plastic_contamination":
            dets = d.get("detections") or []
            a2 = min(x["t_detect_s"] for x in dets) - 0.5 if dets else a
            b2 = max(x["t_air_knife_s"] for x in dets) + 0.8 if dets else b
            ev["t_start"], ev["t_end"] = round(max(0.0, a2), 1), round(b2, 1)
            ev["severity"] = {1: "low", 2: "med"}.get(len(dets), "high")
            ev["peak"] = {"detections": len(dets), "air_knife_fires": len(dets)}
            ev["detections"] = dets
            ev["note"] = (f"SIMULATED plastic contamination: the gin-stream camera flagged plastic {len(dets)} time(s); the "
                          "air knife fired ~0.2 s after each detection. The attached camera frame is a REAL USDA gin-camera "
                          "image hand-labelled Plastic (not from this footage).")
            if frames:
                fr = frames[fi % len(frames)]
                fi += 1
                ev["camera_frame"] = f"camera_frames/{fr['sequence_name']}_{Path(fr['image']).name}"
                ev["camera_frame_source"] = {"source_id": "usda_gin_camera", "sequence_name": fr["sequence_name"],
                                             "image": fr["image"], "image_name": fr["image_name"],
                                             "captured_at": fr.get("date_time"), "true_class": "Plastic",
                                             "attribution": attribution("usda_gin_camera")}
                ev["_frame_path"] = str(fr["path"])
        elif typ == "idle_running":
            flow0 = float(col("lint_flow_lb_min")[pre].mean())
            fl = float(col("lint_flow_lb_min")[w].min())
            pw = float(col("plant_power_kw")[w].min())
            pw0 = float(col("plant_power_kw")[pre].mean())
            zero_s = float((col("lint_flow_lb_min")[w] < 0.05 * p.flow_nom).sum() / HZ)
            ev["severity"] = _sev(zero_s, 10.0, 18.0)
            ev["peak"] = {"lint_flow_lb_min_min": fl, "seconds_without_lint": zero_s, "plant_power_kw_min": pw,
                          "gin_stand_load_pct_min": float(col("gin_stand_load_pct")[w].min())}
            ev["note"] = (f"SIMULATED idle running: no seed cotton arrived for ~{zero_s:.0f} s while saws, feeder and fans kept "
                          f"turning; lint flow fell from {flow0:.0f} to {fl:.0f} lb/min but plant power only from {pw0:.0f} "
                          f"to {pw:.0f} kW ({pw / pw0:.0%}): energy spent without ginning.")
        elif typ == "lint_cleaner_overload":
            amps = float(col("lint_cleaner_amps")[w].max())
            a0 = float(col("lint_cleaner_amps")[pre].mean())
            ev["severity"] = _sev(amps / a0, 1.6, 1.8)
            ev["peak"] = {"lint_cleaner_amps": amps, "lint_cleaner_rpm_min": float(col("lint_cleaner_rpm")[w].min()),
                          "baseline_amps": round(a0, 1)}
            ev["note"] = (f"SIMULATED lint-cleaner overload: motor current spiked from {a0:.0f} A to {amps:.0f} A "
                          f"({amps / a0:.1f}x) and the saw slowed to {ev['peak']['lint_cleaner_rpm_min']:.0f} rpm "
                          f"(setpoint {p.lc_rpm_sp:.0f} rpm).")
        ev["peak"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ev["peak"].items()}
        out.append(ev)
    return out


# ------------------------------------------------------------------ media
def cut_video(src: Path, dst: Path, t0: float, dur: float, crf: int = 22) -> None:
    """H.264 excerpt [t0, t0+dur) of a real video (cut, not re-timed), yuv420p, faststart, no audio."""
    part = dst.with_name(dst.stem + ".part.mp4")
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
           "-map", "0:v:0", "-an", "-sn", "-dn", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or not part.exists():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg cut failed for {src}: {r.stderr[-400:]}")
    os.replace(part, dst)


def make_poster(video: Path, dst: Path, t: float) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                    "-q:v", "3", str(dst)], capture_output=True)


def video_note(f: Footage) -> str:
    src = SOURCES[f.meta["source_id"]]
    yr = f.meta.get("year")
    return (f"Archival footage: {f.t0:.1f}-{f.t0 + f.duration:.1f} s of \"{f.meta.get('title') or src['title']}\""
            f"{f' ({yr})' if yr else ''}, {src['license']}{', internal use only' if src['internal_only'] else ''}. "
            "It was NOT recorded with these signals: the sensor streams are simulated by GinSim for illustration and "
            "only share the time axis with this excerpt.")


# ------------------------------------------------------------------ build
def signal_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for c in SIGNALS:
        s = df[c].astype(float)
        out[c] = {"mean": round(float(s.mean()), 3), "std": round(float(s.std()), 3), "min": round(float(s.min()), 3),
                  "max": round(float(s.max()), 3)}
    return out


def session_meta(seq: str, idx: int, f: Footage, p: SessionParams, events: list[dict], seed: int,
                 video_info: dict) -> dict:
    from gin.mosaico.ingest import base_meta
    vsrc = SOURCES[f.meta["source_id"]]
    types = [e["type"] for e in events]
    feeding = "module feeding" if "module" in f.window_id else "saw-gin plant"
    meta = base_meta(seq, "gin_session", SOURCE_ID,
                     f"GinSim session {idx:02d} (SIMULATED signals) with archival footage: "
                     f"{f.meta.get('title') or vsrc['title']}, {f.t0:.0f}-{f.t0 + f.duration:.0f} s",
                     0, None, "relative: session time from 0 s (simulated); the video excerpt starts at the same 0")
    meta.update({
        "synthetic": True, "simulator": SIM_VERSION, "seed": seed, "hz": HZ,
        "internal_only": bool(vsrc["internal_only"]),       # the excerpt inherits the footage licence flag
        "duration_s": f.duration, "n_samples": int(round(f.duration * HZ)),
        "video_seq": f.video_seq, "video_t0_s": f.t0, "video_t1_s": round(f.t0 + f.duration, 2),
        "video_source_id": f.meta["source_id"], "video_source_license": vsrc["license"],
        "video_source": {"id": f.meta["source_id"], "title": vsrc["title"], "license": vsrc["license"],
                         "internal_only": bool(vsrc["internal_only"]), "attribution": attribution(f.meta["source_id"])},
        "video_note": video_note(f), "footage_window": f.window_id, "footage_shows": f.shows, "footage_step": f.step,
        "year": f.meta.get("year"), "color": f.meta.get("color"),
        "video": "video.mp4", "poster": "poster.jpg", "fps": video_info.get("fps"), "width": video_info.get("width"),
        "height": video_info.get("height"), "video_duration_s": video_info.get("duration_s"),
        "scenario": (f"{feeding.capitalize()} at {p.feeder_sp:.0f} % feeder speed, {p.rate_bph:.0f} bales/h, dryer "
                     f"{p.dryer_t0:.0f} degF; simulated anomalies: {', '.join(types) or 'none'}."),
        "anomaly_types": types, "n_anomalies": len(events),
        "session_params": {"feeder_setpoint_pct": p.feeder_sp, "lint_cleaner_rpm_setpoint": p.lc_rpm_sp,
                           "turnout_pct": p.turnout_pct, "seed_cotton_moisture_target_pct": p.m_target,
                           "dryer_setpoint_f": p.dryer_t0, "plant_rate_bph": p.rate_bph,
                           "nominal_lint_flow_lb_min": round(p.flow_nom, 1),
                           "nominal_plant_power_kw": round(p.power_nom_kw, 1), "bale_count_start": p.bale_start},
        "signals": [{"name": c, "unit": u} for c, u in SIGNALS.items()],
        "calibration": CALIBRATION,
        "files": {"signals": "signals.parquet", "events": "events.jsonl", "video": "video.mp4",
                  "camera_frames": "camera_frames/"},
    })
    return meta


def write_session(gen: Path, idx: int, f: Footage, types: list[str], seed: int, frames: list[dict]) -> str:
    from gin.mosaico.ingest import ffprobe, link_or_copy, write_json
    seq = f"SIM_{idx:02d}_{f.video_seq}"
    d = gen / seq
    rng = np.random.default_rng(seed_for(seed, idx, f.video_seq, f.window_id))
    p = draw_params(rng)
    windows = place_windows(types, f.duration, rng)
    df, details = simulate_signals(f.duration, p, windows, rng)
    fr = [frames[i] for i in rng.permutation(len(frames))] if frames else []
    events = build_events(df, details, p, fr)
    d.mkdir(parents=True, exist_ok=True)
    # media: re-cut only when the excerpt changed
    old = {}
    if (d / "meta.json").is_file():
        try:
            old = json.loads((d / "meta.json").read_text())
        except json.JSONDecodeError:
            old = {}
    video = d / "video.mp4"
    same = (old.get("video_seq") == f.video_seq and old.get("video_t0_s") == f.t0 and old.get("duration_s") == f.duration
            and video.is_file() and video.stat().st_mtime >= f.video_path.stat().st_mtime)
    if not same:
        cut_video(f.video_path, video, f.t0, f.duration)
    info = ffprobe(video)
    if not same or not (d / "poster.jpg").is_file():
        make_poster(video, d / "poster.jpg", f.duration / 2)
    # real Plastic frames (hard links)
    cf = d / "camera_frames"
    if cf.exists():
        shutil.rmtree(cf)
    for ev in events:
        src = ev.pop("_frame_path", None)
        if src and ev.get("camera_frame"):
            link_or_copy(Path(src), d / ev["camera_frame"])
    df.to_parquet(d / "signals.parquet", index=False)
    with open(d / "events.jsonl", "w") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
    meta = session_meta(seq, idx, f, p, events, seed, info)
    meta["signal_stats"] = signal_stats(df)
    write_json(d / "meta.json", meta)
    return seq


def remove_stale(gen: Path, keep: set[str]) -> list[str]:
    gone = []
    for d in sorted(gen.glob("SIM_*")):
        mp = d / "meta.json"
        try:
            kind = json.loads(mp.read_text()).get("kind") if mp.is_file() else "gin_session"
        except json.JSONDecodeError:
            kind = "gin_session"
        if kind == "gin_session" and d.name not in keep:
            shutil.rmtree(d)
            gone.append(d.name)
    return gone


def simulate(n_sessions: int = 8, seconds: float = 90.0, seed: int = 7, gen: Optional[Path] = None,
             clean: bool = True) -> list[str]:
    """Write ``n_sessions`` gin_session records to generated/. Returns their sequence names ([] when no footage)."""
    gen = Path(gen or generated_dir())
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found (needed to cut the footage)")
    footage = plan_footage(n_sessions, seconds, gen)
    if not footage:
        log.warning("gin.sim: no video records with footage windows in %s - nothing simulated "
                    "(run python -m gin.fetch && python -m gin.mosaico ingest)", gen)
        return []
    frames = plastic_frames(gen)
    if not frames:
        log.warning("gin.sim: no real Plastic gin-camera frames in %s (camera_day records) - plastic events will have "
                    "no camera_frame", gen)
    rng = np.random.default_rng(seed)
    plans = plan_anomalies(len(footage), rng)
    seqs = []
    for i, (f, types) in enumerate(zip(footage, plans), start=1):
        t = time.time()
        seq = write_session(gen, i, f, types, seed, frames)
        seqs.append(seq)
        ev = [json.loads(x) for x in (gen / seq / "events.jsonl").read_text().splitlines() if x.strip()]
        log.info("  %s  %5.1f s  footage %s %.1f-%.1f s  anomalies: %s  (%.1fs)", seq, f.duration, f.video_seq, f.t0,
                 f.t0 + f.duration, ", ".join(f"{e['type']} {e['t_start']:.0f}-{e['t_end']:.0f}s/{e['severity']}"
                                             for e in ev), time.time() - t)
    if clean:
        gone = remove_stale(gen, set(seqs))
        if gone:
            log.info("  removed stale sessions: %s", ", ".join(gone))
    return seqs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gin.sim", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=90.0, help="session length (capped by the footage window)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--offline", action="store_true", help="only write generated/ (do not push to mosaicod)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("mosaicolabs").setLevel(logging.WARNING)
    t = time.time()
    seqs = simulate(a.sessions, a.seconds, a.seed)
    if not seqs:
        print("gin.sim: no sessions written (video records missing)", file=sys.stderr)
        return 0
    types = {}
    for s in seqs:
        for e in (generated_dir() / s / "events.jsonl").read_text().splitlines():
            if e.strip():
                k = json.loads(e)["type"]
                types[k] = types.get(k, 0) + 1
    print(f"done: {len(seqs)} SIMULATED gin sessions in {generated_dir()} ({sum(types.values())} anomalies: {types}) "
          f"in {time.time() - t:.1f}s")
    from mosaico_io.common import _env_offline
    if a.offline or _env_offline():
        return 0
    from gin.mosaico.ingest import push_sessions
    return push_sessions(seqs)


if __name__ == "__main__":
    sys.exit(main())
