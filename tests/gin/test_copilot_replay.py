"""Gin Copilot replay of GinSim sessions (docs/GIN.md section 7): data layer, API, honesty labels, chat.

The fixture session is built here: its SIGNALS are deterministic synthetic test values (meta `fixture: true`,
clearly flagged, never shipped), its FOOTAGE is a 10 s excerpt cut from the real VID_USDA1919 record when that
file is on disk (else the video tests skip), and its plastic event carries a REAL USDA gin-camera Plastic frame
when the raw images are on disk. The Cosmos `explain` cache entries are test inputs for the reader (shape of
gin.cosmos warm_report.json), not model output.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

import pytest

ROOT = Path(__file__).resolve().parents[2]
REAL_VIDEO = ROOT / "gin" / "data" / "generated" / "VID_USDA1919" / "video.mp4"
PLASTIC_DIRS = [ROOT / "gin" / "data" / "raw" / "usda_gin_camera" / "final_dataSet" / "Plastic",
                Path("/tmp/claude-0/vit/final_dataSet/Plastic")]
HAS_FFMPEG = shutil.which("ffmpeg") is not None
HAS_VIDEO = REAL_VIDEO.exists() and HAS_FFMPEG
PLASTIC_FRAME = next((p for d in PLASTIC_DIRS if d.is_dir() for p in sorted(d.glob("*.png"))), None)
FIXTURE_NOTE = ("TEST FIXTURE: deterministic synthetic signals written by tests/gin/test_copilot_replay.py "
                "(not GinSim output, not data)")


def _signals(duration: float, choke: tuple[float, float], plastic: tuple[float, float] | None,
             idle: tuple[float, float] | None = None):
    """10 Hz deterministic synthetic test signals (no randomness) with a choke and a plastic window."""
    import pandas as pd
    n = int(round(duration * 10)) + 1
    rows = []
    bales = 0.0
    for i in range(n):
        t = i / 10.0
        w = math.sin(t / 3.0)
        r = {"t_ns": int(round(t * 1e9)), "gin_stand_load_pct": 66 + 2 * w, "saw_rpm": 684 + 4 * w,
             "feeder_speed_pct": 55 + 3 * w, "seed_cotton_moisture_pct": 6.6 + 0.2 * w, "lint_moisture_pct": 5.0 + 0.1 * w,
             "dryer_air_temp_f": 230 + 3 * w, "lint_cleaner_rpm": 900 + 5 * w, "lint_cleaner_amps": 30 + w,
             "fan_static_inwc": 12.0 + 0.1 * w, "plant_power_kw": 420 + 10 * w, "lint_flow_lb_min": 9.0 + 0.3 * w,
             "plastic_detected": 0, "air_knife_fired": 0}
        if choke[0] <= t <= choke[1]:
            f = (t - choke[0]) / max(choke[1] - choke[0], 1e-6)
            r.update(gin_stand_load_pct=80 + 18 * min(1.0, 2 * f), saw_rpm=684 - 70 * min(1.0, 2 * f),
                     feeder_speed_pct=0.0, lint_flow_lb_min=3.0)
        if plastic and plastic[0] <= t <= plastic[1]:
            r["plastic_detected"] = 1
            r["air_knife_fired"] = 1 if t >= plastic[0] + 0.2 else 0
        if idle and idle[0] <= t <= idle[1]:
            r.update(lint_flow_lb_min=0.0, feeder_speed_pct=0.0, gin_stand_load_pct=18.0)
        bales += r["lint_flow_lb_min"] / 60.0 / 10.0 / 500.0
        r["bale_count"] = int(bales)
        rows.append(r)
    return pd.DataFrame(rows)


def build_session(root: Path, seq: str, duration: float = 10.0, video_t0: float = 200.0, with_video: bool = True,
                  plastic: bool = True, idle: bool = False) -> Path:
    """generated/<seq>/ in the gin_session layout of docs/GIN.md section 7, flagged as a test fixture."""
    d = root / "generated" / seq
    d.mkdir(parents=True, exist_ok=True)
    choke = (round(duration * 0.3, 1), round(duration * 0.5, 1))
    pw = (round(duration * 0.7, 1), round(duration * 0.75, 1)) if plastic else None
    iw = (round(duration * 0.82, 1), round(duration * 0.95, 1)) if idle else None
    _signals(duration, choke, pw, iw).to_parquet(d / "signals.parquet", index=False)
    events = [{"type": "gin_stand_choke", "t_start": choke[0], "t_end": choke[1], "severity": "high",
               "signals": ["gin_stand_load_pct", "saw_rpm", "feeder_speed_pct", "lint_flow_lb_min"],
               "note": "Fixture: load climbs past 95 %, saw rpm sags, feeder stops."}]
    if pw:
        ev = {"type": "plastic_contamination", "t_start": pw[0], "t_end": pw[1], "severity": "med",
              "signals": ["plastic_detected", "air_knife_fired"], "note": "Fixture: camera detects plastic, air knife fires."}
        if PLASTIC_FRAME is not None:
            (d / "camera_frames").mkdir(exist_ok=True)
            shutil.copy2(PLASTIC_FRAME, d / "camera_frames" / PLASTIC_FRAME.name)
            ev["camera_frame"] = f"camera_frames/{PLASTIC_FRAME.name}"
        events.append(ev)
    if iw:
        events.append({"type": "idle_running", "t_start": iw[0], "t_end": iw[1], "severity": "low",
                       "signals": ["lint_flow_lb_min", "plant_power_kw"], "note": "Fixture: saws turn with no cotton."})
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    has_video = False
    if with_video and HAS_VIDEO:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(video_t0), "-t", str(duration), "-i", str(REAL_VIDEO),
                        "-an", "-vf", "scale=480:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(d / "video.mp4")], check=True, timeout=180)
        has_video = True
    meta = {"sequence_name": seq, "kind": "gin_session", "source_id": "ginsim",
            "source_license": "synthetic (generated by this repo)", "internal_only": False,
            "title": f"Fixture session {seq}", "t0_ns": 0, "date": "2026-12-07", "synthetic": True,
            "fixture": True, "fixture_note": FIXTURE_NOTE, "duration_s": duration,
            "video_seq": "VID_USDA1919" if has_video else None, "video_t0_s": video_t0 if has_video else None,
            "video_source_id": "usda_film_1919" if has_video else None,
            "video_note": ("Real archival footage (USDA film, 1919), not recorded with these signals." if has_video else None),
            "scenario": "TEST FIXTURE: a gin-stand choke, then a plastic piece" + (", then idle running" if idle else ""),
            "anomaly_types": sorted({e["type"] for e in events}), "n_anomalies": len(events),
            "calibration": {"gin_stand_load_pct": {"range": [62, 70], "unit": "% of full load",
                                                   "basis": "USDA lint-cleaner trials: sgload"},
                            "saw_rpm": {"range": [684, 684], "unit": "rpm", "basis": "USDA lint-cleaner trials: ginspeed"},
                            "dryer_air_temp_f": {"range": "200-260", "unit": "°F", "basis": "assumed"}}}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def write_explain_cache(root: Path, seq: str) -> None:
    """warm_report.json entries in the gin.cosmos explain shape (item "<seq>@<t0>-<t1>", event dict, curated clip_id;
    test inputs for the reader, NOT model results). The clip ids end in digits on purpose: they must not be read as
    event indexes."""
    rep = {"results": [
        {"item": f"{seq}@3.0-5.0", "kind": "explain", "sequence_name": seq, "clip_id": f"{seq}_001",
         "event": {"type": "gin_stand_choke", "t_start": 3.0, "t_end": 5.0, "severity": "high"},
         "path": f"curated/clips/{seq}_001.mp4", "source": "cosmos3-local", "real": True, "latency_ms": 2100,
         "output": {"what_happened": "TEST INPUT: the stand chokes as seed cotton backs up.",
                    "likely_cause": "TEST INPUT: feed rate above what the stand can gin.",
                    "operator_checks": ["TEST INPUT: check the feeder and the seed roll."], "confidence": 0.7}},
        {"item": f"{seq}@7.0-7.5", "kind": "explain", "sequence_name": seq, "clip_id": f"{seq}_000",
         "event": {"type": "plastic_contamination", "t_start": 7.0, "t_end": 7.5, "severity": "med"},
         "path": f"curated/clips/{seq}_000.mp4", "source": "heuristic-fallback", "real": False, "latency_ms": 1,
         "output": None},
        {"item": f"{seq}@99.0-99.5", "kind": "explain", "sequence_name": seq, "clip_id": f"{seq}_000",
         "event": {"type": "over_drying", "t_start": 99.0, "t_end": 99.5}, "source": "cosmos3-local", "real": True,
         "output": {"what_happened": "TEST INPUT: matches no event, must be dropped."}},
    ]}
    (root / "cache" / "gin").mkdir(parents=True, exist_ok=True)
    (root / "cache" / "gin" / "warm_report.json").write_text(json.dumps(rep))


SEQ = "SIM_01_VID_USDA1919"
SEQ2 = "SIM_02_VID_USDA1919"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("ginsim") / "data"
    build_session(root, SEQ, duration=10.0)
    build_session(root, SEQ2, duration=12.0, with_video=False, plastic=False, idle=True)
    write_explain_cache(root, SEQ)
    return root


@pytest.fixture
def data(tree, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tree))
    monkeypatch.setenv("MOSAICO_OFFLINE", "1")
    from gin.copilot.data import GinData
    return GinData(tree, ttl=0)


@pytest.fixture
def client(tree, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tree))
    monkeypatch.setenv("MOSAICO_OFFLINE", "1")
    monkeypatch.setenv("COPILOT_SCRIPT_DELAY", "0")
    from fastapi.testclient import TestClient
    from gin.copilot.app import create_app
    from gin.copilot.data import GinData
    return TestClient(create_app(GinData(tree, ttl=0), backend="scripted"))


def chat(client, text: str) -> tuple[str, list[dict]]:
    r = client.post("/api/chat", json={"message": text})
    assert r.status_code == 200
    evs = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    return "".join(e.get("delta", "") for e in evs if e.get("type") == "text"), evs


# ============================================================================ data layer
def test_sessions_list_and_detail(data):
    ss = {s["sequence_name"]: s for s in data.sessions()}
    assert set(ss) == {SEQ, SEQ2}
    s = ss[SEQ]
    assert s["synthetic"] is True and s["label"] == "SIMULATED SIGNALS" and s["fixture"] is True
    assert s["anomaly_counts"]["gin_stand_choke"] == 1 and s["n_events"] == 2
    assert ss[SEQ2]["video_url"] is None and "not recorded with these signals" in ss[SEQ2]["video_note"]
    d = data.session(SEQ)
    assert [e["index"] for e in d["events"]] == [0, 1]
    choke = d["events"][0]
    st = choke["signal_stats"]["gin_stand_load_pct"]
    assert st["max"] == pytest.approx(98.0, abs=0.01) and st["baseline_mean"] < 70      # from the fixture signals
    assert choke["signal_stats"]["feeder_speed_pct"]["max"] == 0.0
    assert choke["explanations"][0]["is_model"] and choke["explanations"][0]["source"] == "cosmos3-local"
    assert choke["explanations"][0]["operator_check"] == ["TEST INPUT: check the feeder and the seed roll."]
    assert choke["explanations"][0]["cause"].startswith("TEST INPUT: feed rate")
    assert len(choke["explanations"]) == 1                                 # clip id "_001" is not event #1
    pl = d["events"][1]
    fb = pl["explanations"][0]
    assert not fb["is_model"] and "not Cosmos 3" in fb["label"] and fb["text"] is None and len(pl["explanations"]) == 1
    cal = {c["signal"]: c for c in d["calibration"]}
    assert (cal["gin_stand_load_pct"]["lo"], cal["gin_stand_load_pct"]["hi"]) == (62, 70)
    assert cal["dryer_air_temp_f"]["assumed"] and (cal["dryer_air_temp_f"]["lo"], cal["dryer_air_temp_f"]["hi"]) == (200, 260)
    assert "SIMULATED SIGNALS" in d["honesty"]["signals"] and d["honesty"]["video"]
    assert data.resolve_session("1") == SEQ and data.resolve_session("SIM_02") == SEQ2
    with pytest.raises(LookupError):
        data.resolve_session("SIM_09")
    # explain results never leak into the other Cosmos task counts, and are counted under their own task
    cs = data.cosmos_summary()["tasks"]
    assert cs["explain"] == {"total": 3, "model": 2, "placeholder": 0,
                             "by_source": {"cosmos3-local": 2, "heuristic-fallback": 1}}
    assert data.sessions()[0]["n_explained"] == 2 and data.sessions()[0]["n_explained_model"] == 1
    assert cs["classify"]["total"] == 0


@pytest.mark.skipif(PLASTIC_FRAME is None, reason="real USDA plastic frames not on disk")
def test_plastic_event_shows_the_real_camera_frame(data, client):
    pl = data.session(SEQ)["events"][1]
    f = pl["camera_frame_info"]
    assert f["url"] == f"/media/generated/{SEQ}/camera_frames/{quote(PLASTIC_FRAME.name)}"
    assert "Real USDA gin-camera frame" in f["note"] and f["source"]["id"] == "usda_gin_camera"
    r = client.get(f["url"])
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_signals_decimated_with_units(data, client):
    full = data.session_signals(SEQ, hz=10)
    assert full["synthetic"] is True and full["label"] == "SIMULATED SIGNALS"
    assert len(full["t"]) == 101 and full["t"][0] == 0.0 and full["t"][-1] == 10.0
    assert full["units"]["saw_rpm"] == "rpm" and full["units"]["gin_stand_load_pct"] == "% FL"
    assert full["key_signals"] == ["gin_stand_load_pct", "saw_rpm", "seed_cotton_moisture_pct", "lint_flow_lb_min",
                                   "plant_power_kw", "lint_cleaner_amps"]
    r = client.get(f"/api/sessions/{SEQ}/signals", params={"hz": 1}).json()
    assert len(r["t"]) == 11 and r["hz"] == 1.0 and r["source_hz"] == 10.0
    # a 0/1 blip shorter than the decimation step survives (window max, not stride)
    assert max(full["series"]["plastic_detected"]) == 1 and max(r["series"]["plastic_detected"]) == 1
    sub = client.get(f"/api/sessions/{SEQ}/signals", params={"t0": 2, "t1": 4, "col": ["saw_rpm"]}).json()
    assert list(sub["series"]) == ["saw_rpm"] and sub["t"][0] == 2.0 and sub["t"][-1] == 4.0
    assert client.get("/api/sessions/SIM_99/signals").status_code == 404


def test_session_endpoints(client):
    r = client.get("/api/sessions").json()
    assert r["synthetic"] is True and r["label"] == "SIMULATED SIGNALS" and len(r["sessions"]) == 2
    assert "gin_stand_choke" in r["anomaly_types"] and r["source"]["license"] == "synthetic (generated by this repo)"
    d = client.get(f"/api/sessions/{SEQ}").json()
    assert d["events"][0]["label"] == "Gin-stand choke" and d["calibration"]
    assert client.get("/api/sessions/NOPE").status_code == 404
    flow = client.get("/api/flow").json()
    assert [s["id"] for s in flow["steps"]] == ["data", "mosaico", "curator", "cosmos", "copilot"]
    sim = flow["sim_step"]
    assert sim["simulated"] and sim["label"] == "SIMULATED" and sim["metric"] == "2 sessions" and sim["status"] == "sim"
    assert client.get("/api/health").json()["sim_step"]["id"] == "ginsim"
    data_step = next(s for s in flow["steps"] if s["id"] == "data")
    assert "ginsim" not in {i["id"] for i in data_step["items"]}          # "Real data" lists real sources only


@pytest.mark.skipif(not HAS_VIDEO, reason="real VID_USDA1919 footage or ffmpeg not available")
def test_real_footage_excerpt_is_served_with_ranges(client):
    d = client.get(f"/api/sessions/{SEQ}").json()
    assert d["video_url"] == f"/media/generated/{SEQ}/video.mp4" and d["video_seq"] == "VID_USDA1919"
    assert "not recorded with these signals" in d["video_note"] and d["video_source"]["id"] == "usda_film_1919"
    r = client.get(d["video_url"], headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100 and r.headers["content-type"] == "video/mp4"
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                          str(Path(client.app.state.data.root) / "generated" / SEQ / "video.mp4")],
                         capture_output=True, text=True, check=True)
    assert float(out.stdout) == pytest.approx(10.0, abs=0.3)               # same length as the session


def test_honesty_labels_in_the_ui(client):
    html = client.get("/").text
    assert 'data-tab="replay"' in html and "Gin replay" in html and "SIMULATED SIGNALS" in html
    assert html.index('data-tab="replay"') < html.index('data-tab="camera"')           # headline tab, before the others
    assert "/vendor/uPlot.iife.min.js" in html and client.get("/vendor/uPlot.iife.min.js").status_code == 200
    js = client.get("/static/app.js").text
    for s in ("SIMULATED SIGNALS", "video_note", "camera_frame_info", "REAL ARCHIVAL FOOTAGE", "ginsim"):
        assert s in js, s


def test_empty_states_without_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("COPILOT_SCRIPT_DELAY", "0")
    from fastapi.testclient import TestClient
    from gin.copilot.app import create_app
    c = TestClient(create_app(backend="scripted"))
    r = c.get("/api/sessions")
    assert r.status_code == 200 and r.json()["sessions"] == []
    assert c.get("/api/sessions/SIM_01").status_code == 404
    assert c.get("/api/flow").json()["sim_step"]["status"] == "empty"
    text, _ = chat(c, "Which sessions had plastic contamination?")
    assert "No GinSim sessions" in text
    text, _ = chat(c, "Show the gin-stand choke and what caused it")
    assert "No GinSim sessions" in text


# ============================================================================ chat
def test_demo_prompts_and_tools(client, data):
    demo = [d["label"] for d in client.get("/api/suggestions").json()["demo"]]
    assert demo[:2] == ["Show the gin-stand choke and what caused it", "Which sessions had plastic contamination?"]
    from gin.copilot.agent import TOOL_NAMES, Toolbox
    assert {"list_sessions", "session_anomalies", "explain_anomaly", "show_session"} <= set(TOOL_NAMES)
    tb = Toolbox(data)
    r = tb.call("list_sessions", {})
    assert not r.get("is_error") and r["result"]["simulated"] is True and len(r["result"]["sessions"]) == 2
    r = tb.call("session_anomalies", {"type": "idle_running"})
    assert [e["sequence_name"] for e in r["result"]["events"]] == [SEQ2]
    r = tb.call("explain_anomaly", {"seq": "SIM_01", "event": 0})
    assert r["result"]["explanations"][0]["source"] == "cosmos3-local" and r["result"]["simulated"] is True
    assert tb.call("explain_anomaly", {"seq": SEQ, "event": 7})["is_error"]
    r = tb.call("show_session", {"seq": SEQ, "t": 3.5})
    assert r["ui"] == [{"action": "show", "tab": "replay", "sequence": SEQ, "t": 3.5}]


def test_scripted_choke_answer(client, data):
    text, evs = chat(client, "Show the gin-stand choke and what caused it")
    assert "simulated" in text.lower() and SEQ in text
    st = data.session(SEQ)["events"][0]["signal_stats"]["gin_stand_load_pct"]
    assert f"{st['max']:.1f}" in text                                       # numbers come from the session signals
    assert "cosmos3-local" in text and "seed roll" in text                  # the cached explanation, with its source
    assert any(e.get("type") == "ui" and e.get("tab") == "replay" and e.get("sequence") == SEQ for e in evs)
    assert any(e.get("type") == "card" and e["card"]["type"] == "event" for e in evs)


def test_scripted_plastic_sessions_answer(client):
    text, evs = chat(client, "Which sessions had plastic contamination?")
    assert SEQ in text and SEQ2 not in text and "simulated" in text.lower()
    assert "heuristic-fallback" in text or "not Cosmos 3" in text
    if PLASTIC_FRAME is not None:
        assert "real USDA" in text
    # the USDA plastic-trial statistics are not mixed into the simulated answer
    assert "GLCC" not in text and "runs" not in text
