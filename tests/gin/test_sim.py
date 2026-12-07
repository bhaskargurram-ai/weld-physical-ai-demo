"""GinSim (docs/GIN.md section 7): simulated gin sensor streams paired with REAL archival footage. No network.

* Signal-level tests run the simulator directly (no media).
* Session tests write real sessions into a temporary GIN_DATA_DIR whose video / camera_day records are symlinks to
  the real records in ``gin/data/generated`` (the downloaded 1919 USDA film and the hand-labelled Plastic gin-camera
  frames). They are skipped when those records are not present (never replaced by synthetic media).
* The Cosmos Reasoner is mocked by replacing ``gin.cosmos._call`` (canned answers / a replay fallback).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gin import sim  # noqa: E402

REAL_GEN = ROOT / "gin" / "data" / "generated"


def _real_film() -> Path | None:
    d = REAL_GEN / "VID_USDA1919"
    return d if (d / "video.mp4").is_file() and (d / "meta.json").is_file() else None


def _real_plastic_days(n: int = 3) -> list[Path]:
    out = []
    for d in sorted(REAL_GEN.glob("CAM_*")):
        if (d / "frames" / "Plastic").is_dir() and any((d / "frames" / "Plastic").iterdir()):
            out.append(d)
        if len(out) >= n:
            break
    return out


need_media = pytest.mark.skipif(_real_film() is None or not _real_plastic_days(),
                                reason="real 1919 film record / Plastic gin-camera frames not in gin/data/generated")


def _sim(types_windows, duration=90.0, seed=11):
    rng = np.random.default_rng(seed)
    p = sim.draw_params(rng)
    df, details = sim.simulate_signals(duration, p, types_windows, rng)
    return df, details, p


def _t(df):
    return df["t_ns"].to_numpy() / 1e9


# ----------------------------------------------------------------------------- signal model
def test_signals_are_deterministic_and_complete():
    w = [("gin_stand_choke", 20.0, 36.0), ("plastic_contamination", 50.0, 56.0)]
    a, da, _ = _sim(w, seed=5)
    b, db, _ = _sim(w, seed=5)
    c, _, _ = _sim(w, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert da == db
    assert not a.equals(c)
    assert list(a.columns) == sim.COLUMNS
    assert len(a) == 900 and a["t_ns"].iloc[1] == 100_000_000          # 10 Hz from 0
    assert not a.isna().any().any()
    assert set(a["plastic_detected"].unique()) <= {0, 1} and set(a["air_knife_fired"].unique()) <= {0, 1}
    assert a["bale_count"].is_monotonic_increasing


def test_plan_covers_every_anomaly_type_and_is_deterministic():
    for seed in (1, 7, 42):
        p1 = sim.plan_anomalies(8, np.random.default_rng(seed))
        p2 = sim.plan_anomalies(8, np.random.default_rng(seed))
        assert p1 == p2
        assert {t for ts in p1 for t in ts} == set(sim.ANOMALY_TYPES)
        assert all(1 <= len(ts) <= 3 for ts in p1)
        assert not any({"high_moisture", "over_drying"} <= set(ts) for ts in p1)
    rng = np.random.default_rng(3)
    for _ in range(20):
        ws = sim.place_windows(list(sim.ANOMALY_TYPES[:3]), 90.0, rng)
        assert ws and all(3.0 <= a < b <= 87.0 for _, a, b in ws)
        assert all(ws[i][2] + 3.0 <= ws[i + 1][1] for i in range(len(ws) - 1))      # no overlap
    assert sim.place_windows(["high_moisture"], 25.0, rng)                          # short session still gets one


@pytest.mark.parametrize("typ", sim.ANOMALY_TYPES)
def test_every_anomaly_type_visibly_changes_its_signals(typ):
    a, b = {"plastic_contamination": (40.0, 47.0), "lint_cleaner_overload": (40.0, 48.0),
            "gin_stand_choke": (40.0, 57.0), "idle_running": (40.0, 62.0)}.get(typ, (30.0, 70.0))
    df, details, p = _sim([(typ, a, b)], seed=21)
    t = _t(df)
    w = (t >= a) & (t <= b)
    pre = (t >= a - 15) & (t < a)
    col = lambda c: df[c].to_numpy(float)  # noqa: E731
    base = lambda c: col(c)[pre].mean()  # noqa: E731
    if typ == "gin_stand_choke":
        assert col("gin_stand_load_pct")[w].max() > 95.0
        assert col("saw_rpm")[w].min() < sim.SAW_RPM - 25
        assert col("feeder_speed_pct")[w].min() == 0.0 and col("feeder_speed_pct")[t > b + 1].min() > 40
        assert col("lint_flow_lb_min")[w].min() < 0.05 * base("lint_flow_lb_min")
        trip = details[0]["trip_s"]
        assert col("gin_stand_load_pct")[(t >= trip - 0.05) & (t <= trip + 0.05)].max() >= 95.0   # trips at > 95 %
    elif typ == "high_moisture":
        m = col("seed_cotton_moisture_pct")
        assert m[w].max() > 8.5 and (m[w] > 8.5).sum() / sim.HZ > 15
        assert col("gin_stand_load_pct")[w].mean() > base("gin_stand_load_pct") + 2
        assert col("lint_flow_lb_min")[w].min() < 0.92 * base("lint_flow_lb_min")
        assert col("dryer_air_temp_f")[w].max() > base("dryer_air_temp_f") + 25
    elif typ == "over_drying":
        assert col("seed_cotton_moisture_pct")[w].min() < 4.5
        assert col("dryer_air_temp_f")[w].max() > 300
        assert col("lint_moisture_pct")[w].min() < base("lint_moisture_pct") - 1
    elif typ == "plastic_contamination":
        pdet, knife = col("plastic_detected"), col("air_knife_fired")
        assert pdet[w].sum() > 0 and pdet[~w].sum() == 0 and knife[~w].sum() == 0
        first_det = t[np.argmax(pdet > 0)]
        first_knife = t[np.argmax(knife > 0)]
        assert 0.1 <= first_knife - first_det <= 0.3                       # air knife ~0.2 s after the detection
        assert len(details[0]["detections"]) == int((np.diff(np.r_[0, pdet]) > 0).sum())
    elif typ == "idle_running":
        mid = (t >= a + 8) & (t <= b - 3)
        assert col("lint_flow_lb_min")[mid].max() < 0.05 * base("lint_flow_lb_min")
        assert col("plant_power_kw")[mid].mean() > 0.5 * base("plant_power_kw")      # power without lint flow
        assert col("gin_stand_load_pct")[mid].mean() < 35
        assert col("feeder_speed_pct")[mid].mean() > 40                              # feeder turns, runs empty
        assert col("bale_count")[mid].max() - col("bale_count")[mid].min() <= 1
    elif typ == "lint_cleaner_overload":
        assert col("lint_cleaner_amps")[w].max() > 1.4 * base("lint_cleaner_amps")
        assert col("lint_cleaner_rpm")[w].min() < base("lint_cleaner_rpm") * 0.98
    # before the window the same signals sit in their normal band
    early = t < a - 8
    assert 60.0 < col("gin_stand_load_pct")[early].min() and col("gin_stand_load_pct")[early].max() < 72.0
    assert 4.5 < col("seed_cotton_moisture_pct")[early].min() and col("seed_cotton_moisture_pct")[early].max() < 8.5
    assert col("plastic_detected")[early].sum() == 0 and col("lint_flow_lb_min")[early].min() > 0.8 * base("lint_flow_lb_min")


def test_baseline_stays_in_calibrated_ranges():
    for seed in range(6):
        df, _, p = _sim([], seed=100 + seed)
        assert sim.FEEDER_RANGE[0] <= p.feeder_sp <= sim.FEEDER_RANGE[1]
        assert sim.LC_RPM_RANGE[0] <= p.lc_rpm_sp <= sim.LC_RPM_RANGE[1]
        assert sim.TURNOUT_RANGE[0] <= p.turnout_pct <= sim.TURNOUT_RANGE[1]
        load = df["gin_stand_load_pct"]
        assert 62.0 - 2.0 <= load.min() and load.max() <= 70.0 + 2.0
        assert abs(df["saw_rpm"].mean() - 684.0) < 3 and df["saw_rpm"].between(674, 694).all()
        assert df["feeder_speed_pct"].between(41.0, 66.0).all()
        assert df["lint_cleaner_rpm"].between(640.0, 1103.0).all()
        assert df["seed_cotton_moisture_pct"].between(4.1, 10.6).all()
        assert df["lint_moisture_pct"].between(3.2, 9.4).all()
        assert df["dryer_air_temp_f"].between(185.0, 240.0).all()
        assert df["fan_static_inwc"].between(12.3, 14.7).all()
        # energy: nominal plant power / rate = 39.5 kWh per bale (USDA-ARS 2009 energy audit)
        kwh_per_bale = df["plant_power_kw"].mean() / p.rate_bph
        assert abs(kwh_per_bale - 39.5) / 39.5 < 0.06
        rate = df["lint_flow_lb_min"].mean() * 60 / 480
        assert abs(rate - p.rate_bph) / p.rate_bph < 0.08


def test_calibration_basis_labels():
    cal = sim.CALIBRATION
    for c in sim.SIGNALS:
        assert c in cal, c
    allowed = ("USDA lint-cleaner trials: ", "USDA-ARS 2009 energy audit", "assumed")
    assert all(any(v["basis"].startswith(a) for a in allowed) for v in cal.values())
    assert cal["gin_stand_load_pct"]["basis"].endswith("sgload (saw gin, n=9)") and cal["gin_stand_load_pct"]["range"] == [62.0, 70.0]
    assert "ginspeed" in cal["saw_rpm"]["basis"] and cal["saw_rpm"]["range"] == [684.0, 684.0]
    assert "sgfrsped" in cal["feeder_speed_pct"]["basis"] and cal["feeder_speed_pct"]["range"] == [41.0, 66.0]
    assert "lcspeed" in cal["lint_cleaner_rpm"]["basis"] and cal["lint_cleaner_rpm"]["range"] == [640.0, 1103.0]
    assert "ovrmois" in cal["seed_cotton_moisture_pct"]["basis"] and cal["seed_cotton_moisture_pct"]["mean"] == 6.6
    assert "premois" in cal["lint_moisture_pct"]["basis"] and cal["lint_moisture_pct"]["range"] == [3.2, 9.4]
    assert "turnout" in cal["turnout_pct"]["basis"] and cal["turnout_pct"]["range"] == [30.0, 44.0]
    assert cal["plant_power_kw"]["basis"] == "USDA-ARS 2009 energy audit" and cal["plant_power_kw"]["kwh_per_bale"] == 39.5
    for c in ("dryer_air_temp_f", "fan_static_inwc"):
        assert cal[c]["basis"] == "assumed"


def test_calibration_matches_the_real_lint_cleaner_table():
    """The USDA ranges in CALIBRATION are the min/max of the real table (tests/gin/fixtures copy)."""
    import csv
    from gin.mosaico.ingest import num
    rows = list(csv.DictReader(open(Path(__file__).parent / "fixtures" / "LengthUniformity.csv")))

    def rng(col):
        v = [num(r[col]) for r in rows if isinstance(num(r.get(col)), (int, float))]
        return min(v), max(v), sum(v) / len(v)
    assert tuple(map(float, rng("sgload")[:2])) == (62.0, 70.0)
    assert tuple(map(float, rng("sgfrsped")[:2])) == (41.0, 66.0)
    assert tuple(map(float, rng("lcspeed")[:2])) == (640.0, 1103.0)
    lo, hi, mean = rng("ovrmois")
    assert round(lo, 1) == 4.1 and round(hi, 1) == 10.6 and round(mean, 1) == 6.6
    lo, hi, _ = rng("premois")
    assert round(lo, 1) == 3.2 and round(hi, 1) == 9.4
    lo, hi, _ = rng("turnout")
    assert round(lo) == 30 and round(hi) == 44
    saw = sorted(num(r["ginspeed"]) for r in rows if isinstance(num(r.get("ginspeed")), (int, float))
                 and num(r["ginspeed"]) > 300)
    assert saw[len(saw) // 2] == 684


def test_explanation_parser_and_prompt_honesty():
    from gin.prompts import GinParseError, explain_messages, parse_explanation
    ok = parse_explanation('<think>trend</think>```json\n{"what_happened": "Load rose to 101 %", "likely_cause": "seed roll '
                           'choke", "operator_checks": ["clear the roll", "check feeder"], "confidence": 80, '
                           '"note": "signals are simulated"}\n```')
    assert ok["confidence"] == 0.8 and ok["operator_checks"] == ["clear the roll", "check feeder"]
    assert ok["reasoning"] == "trend" and ok["warnings"] == []
    part = parse_explanation('{"likely_cause": "wet cotton", "checks": "dryer setpoint"}')
    assert part["operator_checks"] == ["dryer setpoint"] and "missing confidence" in part["warnings"]
    for bad in ("no json here", '{"confidence": 0.9}', '{"what_happened": "", "likely_cause": ""}'):
        with pytest.raises(GinParseError):
            parse_explanation(bad)
    df, details, p = _sim([("gin_stand_choke", 30.0, 46.0)], seed=4)
    from gin.cosmos import window_summary
    evs = [{"type": "gin_stand_choke", "t_start": 30.0, "t_end": 46.0}]
    s = window_summary(df, evs, evs[0])
    assert s["synthetic"] and s["signals"]["gin_stand_load_pct"]["window_max"] > 95
    assert s["baseline_window"].startswith("mean of the 15 s before")
    assert set(s["signals"]) == set(__import__("gin.cosmos", fromlist=["x"]).SUMMARY_SIGNALS)   # same for every type
    msgs = explain_messages(s, {"title": "Cotton Ginning and Marketing (1919)", "year": 1919, "shows": "gin saws"})
    text = json.dumps(msgs)
    assert "SIMULATED" in text and "NOT recorded" in text and "archival" in text.lower()
    assert "gin_stand_choke" not in text                                   # the ground-truth label is not given


# ----------------------------------------------------------------------------- sessions on real footage
@pytest.fixture(scope="module")
def sim_data(tmp_path_factory):
    if _real_film() is None or not _real_plastic_days():
        pytest.skip("real 1919 film record / Plastic gin-camera frames not in gin/data/generated")
    root = tmp_path_factory.mktemp("ginsim")
    gen = root / "generated"
    gen.mkdir()
    os.symlink(_real_film(), gen / "VID_USDA1919")
    for d in _real_plastic_days():
        os.symlink(d, gen / d.name)
    old = os.environ.get("GIN_DATA_DIR"), os.environ.get("MOSAICO_OFFLINE")
    os.environ["GIN_DATA_DIR"], os.environ["MOSAICO_OFFLINE"] = str(root), "1"
    from gin.mosaico import query
    query.clear_cache()
    seqs = sim.simulate(n_sessions=3, seconds=30.0, seed=3, gen=gen)
    yield root, gen, seqs
    for k, v in zip(("GIN_DATA_DIR", "MOSAICO_OFFLINE"), old):
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@need_media
def test_sessions_written_with_synthetic_flags_and_real_media(sim_data):
    root, gen, seqs = sim_data
    assert seqs == ["SIM_01_VID_USDA1919", "SIM_02_VID_USDA1919", "SIM_03_VID_USDA1919"]
    windows = {w["id"]: w for w in sim.FOOTAGE_WINDOWS["VID_USDA1919"]}
    for seq in seqs:
        d = gen / seq
        m = json.loads((d / "meta.json").read_text())
        assert m["kind"] == "gin_session" and m["synthetic"] is True and m["source_id"] == "ginsim"
        assert m["source_license"] == "synthetic (generated by this repo)" and m["source"]["id"] == "ginsim"
        assert m["video_seq"] == "VID_USDA1919" and m["video_source_id"] == "usda_film_1919"
        assert "NOT recorded with these signals" in m["video_note"] and "Archival footage" in m["video_note"]
        w = windows[m["footage_window"]]
        assert w["t0"] <= m["video_t0_s"] and m["video_t0_s"] + m["duration_s"] <= w["t1"] + 1e-6   # inside a window
        assert m["duration_s"] == 30.0 and abs(m["video_duration_s"] - 30.0) < 0.2           # same length, not re-timed
        assert m["calibration"] == json.loads(json.dumps(sim.CALIBRATION))
        assert 1 <= m["n_anomalies"] <= 3 and len(m["anomaly_types"]) == m["n_anomalies"]
        sig = pd.read_parquet(d / "signals.parquet")
        assert list(sig.columns) == sim.COLUMNS and len(sig) == 300
        evs = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()]
        assert [e["type"] for e in evs] == m["anomaly_types"]
        for e in evs:
            assert e["synthetic"] is True and e["note"].startswith("SIMULATED")
            assert {"type", "t_start", "t_end", "severity", "signals", "note"} <= set(e)
            assert e["severity"] in ("low", "med", "high") and 0 <= e["t_start"] < e["t_end"] <= 30.0
            if e["type"] == "plastic_contamination":
                fp = d / e["camera_frame"]
                assert fp.is_file() and e["camera_frame_source"]["true_class"] == "Plastic"
                src = REAL_GEN / e["camera_frame_source"]["sequence_name"] / e["camera_frame_source"]["image"]
                assert fp.read_bytes() == src.read_bytes()                  # the REAL labelled frame
                assert "/Plastic/" in e["camera_frame_source"]["image"]


@need_media
def test_session_simulation_is_deterministic(sim_data, tmp_path):
    root, gen, seqs = sim_data
    before = {s: (pd.read_parquet(gen / s / "signals.parquet"), (gen / s / "events.jsonl").read_text(),
                  json.loads((gen / s / "meta.json").read_text())) for s in seqs}
    again = sim.simulate(n_sessions=3, seconds=30.0, seed=3, gen=gen)
    assert again == seqs
    for s in seqs:
        pd.testing.assert_frame_equal(before[s][0], pd.read_parquet(gen / s / "signals.parquet"))
        assert before[s][1] == (gen / s / "events.jsonl").read_text()
        assert before[s][2] == json.loads((gen / s / "meta.json").read_text())


@need_media
def test_queries_offline(sim_data):
    from gin.mosaico import query
    query.clear_cache()
    ss = query.sessions()
    assert [s["sequence_name"] for s in ss] == sim_data[2] and all(s["synthetic"] for s in ss)
    g = query.get_session(ss[0]["sequence_name"])
    assert list(g["signals"].columns)[:2] == ["t_ns", "t_s"] and len(g["signals"]) == 300
    assert set(query.SIM_SIGNAL_COLS) <= set(g["signals"].columns)
    assert g["video_path"] and Path(g["video_path"]).is_file() and g["meta"]["synthetic"] is True
    ev = query.session_events()
    assert len(ev) == sum(s["n_anomalies"] for s in ss) and ev["synthetic"].all()
    one = query.session_events(type=ev["type"].iloc[0])
    assert set(one["type"]) == {ev["type"].iloc[0]}
    pl = ev[ev["type"] == "plastic_contamination"]
    for r in pl.to_dict("records"):
        assert query.session_camera_frame_bytes(r["sequence_name"], r)[:8] == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(KeyError):
        query.get_session("VID_USDA1919")
    assert "gin_session" not in {v["kind"] for v in query.videos()}


@need_media
def test_export_sidecars_curate_captions_and_flags(sim_data, tmp_path):
    from curate.common import discover_inputs
    from gin import curate as gcur
    from gin.mosaico.export import export_sessions
    root, gen, seqs = sim_data
    out = tmp_path / "export"
    out.mkdir()
    res = export_sessions(out)
    assert [r["clip_id"] for r in res] == seqs
    inputs = {i.clip_id: i for i in discover_inputs(out)}
    assert set(inputs) == set(seqs)
    for cid, inp in inputs.items():
        sc = inp.sidecar
        assert not inp.is_image and inp.video.is_file() and inp.sequence_name == cid
        assert sc["kind"] == "gin_session" and sc["media_type"] == "video"
        assert sc["synthetic_signals"] is True and sc["synthetic"] is True and sc["source"]["id"] == "ginsim"
        assert sc["source"]["synthetic"] is True and sc["source"]["internal_only"] is False      # 1919 film is PD
        assert set(sc["signal_stats"]) == set(sim.SIGNALS)
        assert all({"mean", "std", "min", "max"} == set(v) for v in sc["signal_stats"].values())
        assert sc["events"] and all(e["synthetic"] and "t_start" in e and "t_end" in e for e in sc["events"])
        assert sc["t0_s"] == 0.0 and sc["t1_s"] == 30.0 and "NOT recorded" in sc["video_note"]
    rows = gcur.run_lite(out, tmp_path / "curated", workers=2)
    assert rows and all(r["kind"] == "gin_session" for r in rows)
    for r in rows:
        assert "simulated sensor signals" in r["caption"] and "archival footage" in r["caption"]
        assert r["caption_model"] == gcur.TEMPLATE_MODEL and r["labels"]["synthetic_signals"] is True
        evs = [e for e in inputs[r["sequence_name"]].sidecar["events"]
               if e["t_end"] >= r["t0_s"] and e["t_start"] <= r["t1_s"]]
        assert [e["type"] for e in r["labels"]["events_in_clip"]] == [e["type"] for e in evs]
        if evs:
            assert "Simulated anomaly windows overlapping this clip: " + evs[0]["type"] in r["caption"]
        else:
            assert "No simulated anomaly window overlaps this clip." in r["caption"]
    card = (tmp_path / "curated" / "dataset_card.md").read_text()
    assert "SIMULATED SIGNALS" in card and "nothing is simulated" not in card.split("SIMULATED SIGNALS")[0]


@need_media
def test_warm_explain_results_and_honesty(sim_data, tmp_path, monkeypatch):
    from gin import cosmos as gcos
    root, gen, seqs = sim_data
    curated = tmp_path / "curated"
    curated.mkdir()
    rows = []
    for seq in seqs:                      # one kept 30 s clip per session (the session's real excerpt)
        rows.append({"clip_id": f"{seq}_000", "media_type": "video", "clip_uri": str(gen / seq / "video.mp4"),
                     "sequence_name": seq, "kind": "gin_session", "t0_s": 0.0, "t1_s": 30.0, "kept": True,
                     "labels": {"synthetic_signals": True}, "source": {"id": "ginsim"}})
    (curated / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    sent: list = []
    answer = ('{"what_happened": "Gin-stand load rose far above baseline", "likely_cause": "seed roll choke", '
              '"operator_checks": ["clear the seed roll", "check feeder interlock"], "confidence": 0.7, '
              '"note": "signals are simulated"}')

    def fake_call(messages, path, media, think):
        sent.append(messages)
        if len(sent) == 1:
            return {"text": answer, "reasoning": "", "source": "cosmos3-local", "latency_ms": 12, "model": "m"}
        return {"text": "[Cosmos Reasoner offline - replay mode] No cached answer", "reasoning": "",
                "source": "heuristic-fallback", "latency_ms": 1, "error": "backend down"}
    monkeypatch.setattr(gcos, "_call", fake_call)
    logs: list[str] = []
    rep = gcos.warm(curated, do_classify=False, do_describe=False, do_generate=False, do_transfer=False,
                    limit_explain=16, log=logs.append)
    ex = [r for r in rep["results"] if r["kind"] == "explain"]
    n_events = sum(json.loads((gen / s / "meta.json").read_text())["n_anomalies"] for s in seqs)
    assert len(ex) == n_events and len(sent) == n_events
    real = [r for r in ex if r["real"]]
    assert len(real) == 1 and real[0]["output"]["likely_cause"] == "seed roll choke"
    assert real[0]["source"] == "cosmos3-local" and real[0]["raw_text"]
    for r in ex:
        assert r["synthetic_signals"] is True and r["data_source"] == "ginsim"
        assert r["ground_truth"]["type"] == r["event"]["type"] and "simulated" in r["ground_truth"]["source"]
        assert r["clip_id"].startswith(r["sequence_name"]) and r["signal_summary"]["synthetic"]
        evs = [json.loads(x) for x in (gen / r["session"] / "events.jsonl").read_text().splitlines()]
        assert evs[r["event_index"]]["t_start"] == r["t_start"] == r["event"]["t_start"]
        assert r["item"] == f"{r['session']}@{r['t_start']:.1f}-{r['t_end']:.1f}" and r["event_type"] == r["event"]["type"]
        if not r["real"]:
            assert r["output"] is None and r["raw_text"] is None and r["source"] == "heuristic-fallback"
    assert rep["counts"]["explain"] == {"cosmos3-local": 1, "heuristic-fallback": n_events - 1}
    saved = json.loads(gcos.report_path().read_text())
    assert sum(r["kind"] == "explain" for r in saved["results"]) == n_events
    for msgs, r in zip(sent, ex):
        text = json.dumps(msgs)
        assert "SIMULATED" in text and "NOT recorded" in text and r["event"]["type"] not in text
    assert any("no model output (heuristic-fallback" in m for m in logs)
    # --limit-explain + round-robin over types
    sent.clear()
    rep2 = gcos.warm(curated, do_classify=False, do_describe=False, do_generate=False, do_transfer=False,
                     limit_explain=2, log=logs.append)
    ex2 = [r for r in rep2["results"] if r["kind"] == "explain"]
    types = {r["event"]["type"] for r in ex}
    assert len(ex2) == min(2, n_events) and len({r["event"]["type"] for r in ex2}) == min(2, len(types))
