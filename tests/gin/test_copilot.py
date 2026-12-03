"""Gin Copilot (gin.copilot): data layer, API, scripted answers, Claude loop (mocked), media path safety.

The fixture tree is built by gin.copilot.fixture from REAL files: the USDA lint-cleaner and plastic-trial CSVs
(tests/gin/fixtures, else /tmp/claude-0/gin) and real gin-camera PNGs + image_dataset.csv
(/tmp/claude-0/vit/final_dataSet). The Cosmos cache entries written below are test inputs for the reader (shapes
from gin.cosmos), clearly not data: they never leave the test's tmp dir.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

HERE = Path(__file__).parent / "fixtures"
TMP = Path("/tmp/claude-0")


def _first(*paths: Path) -> Path | None:
    return next((p for p in paths if p.exists()), None)


LINT = _first(HERE / "LengthUniformity.csv", TMP / "gin" / "lint.csv")
LINT_COLS = _first(HERE / "ColumnDescriptions.txt", TMP / "gin" / "lint_cols.txt")
PLASTIC = _first(HERE / "PlasticExtraction_0.csv", TMP / "gin" / "plastic.csv")
IMAGES = _first(TMP / "vit" / "final_dataSet")
HAS_IMAGES = IMAGES is not None and (IMAGES / "image_dataset.csv").exists() and any((IMAGES / "Cotton").glob("*.png"))

pytestmark = pytest.mark.skipif(LINT is None or PLASTIC is None, reason="real USDA CSVs not available")


def collect(agen):
    async def run():
        return [e async for e in agen]
    return asyncio.run(run())


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """generated/ from the real CSVs (+ real camera frames when available)."""
    from gin.copilot import fixture
    root = tmp_path_factory.mktemp("gin") / "data"
    fixture.build_lint(root, LINT, LINT_COLS)
    fixture.build_plastic(root, PLASTIC)
    if HAS_IMAGES:
        fixture.build_camera(root, IMAGES, max_frames=12, all_labels=True)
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


def lint_df() -> pd.DataFrame:
    return pd.read_csv(LINT, na_values=".")


def plastic_df() -> pd.DataFrame:
    return pd.read_csv(PLASTIC, na_values=".")


def chat(client, text: str) -> tuple[str, list[dict]]:
    r = client.post("/api/chat", json={"message": text})
    assert r.status_code == 200
    evs = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    return "".join(e.get("delta", "") for e in evs if e.get("type") == "text"), evs


# ============================================================================ data layer
def test_lint_stats_match_the_csv(data):
    df = lint_df()
    r = data.lint_stats(by="setup", metrics=["uniformity", "neps", "length_in"])
    assert r["n_lots"] == len(df) == 84
    want = df.groupby("trt")["uniformity"].agg(["mean", "count"])
    for g in r["groups"]:
        assert g["n_lots"] == int(want.loc[g["key"], "count"]) == 12
        assert g["metrics"]["uniformity"]["mean"] == pytest.approx(want.loc[g["key"], "mean"], abs=1e-3)
        assert g["setup"]                                       # setup text parsed from the column descriptions
    neps = df.groupby("cultivar")["Neps"].mean()
    for g in data.lint_stats(by="cultivar", metrics=["neps"])["groups"]:
        assert g["metrics"]["neps"]["mean"] == pytest.approx(neps[g["key"]], abs=1e-3)
    with pytest.raises(LookupError):
        data.lint_stats(by="color")


def test_plastic_stats_and_loss_caveat(data):
    df = plastic_df()
    r = data.plastic_stats(by=["machine", "size"])
    assert r["n_runs"] == len(df) == 135
    want = df.groupby(["Machine", "Size"])["% Removed"].agg(["mean", "count"])
    for g in r["groups"]:
        k = (g["key"]["machine"], g["key"]["size"])
        assert g["n"] == want.loc[k, "count"]
        assert g["pct_removed"]["mean"] == pytest.approx(want.loc[k, "mean"], abs=0.05)
    assert [g["key"]["machine"] for g in r["groups"]][:1] == ["GLCC"]
    loss = r["loss"]
    measured = df[df["Seed Cotton Removed (lb/bale)"].notna()]
    assert loss["measured"] == len(measured) == 15 and loss["total"] == 135
    assert loss["conditions"] == sorted({f"{p} {s}" for p, s in zip(measured["Plastic"], measured["Size"])})
    assert "15 of 135" in loss["text"]
    high = next(t for t in loss["by_treatment"] if t["treatment"] == "GLCC High")
    assert high["mean"] == pytest.approx(measured[measured["Treatment"] == "GLCC High"]["Seed Cotton Removed (lb/bale)"].mean(), abs=0.01)
    assert [t["treatment"] for t in loss["by_treatment"]][:3] == ["GLCC Low", "GLCC Med", "GLCC High"]


@pytest.mark.skipif(not HAS_IMAGES, reason="real gin-camera PNGs not available")
def test_camera_frames_and_usda_baseline(data):
    s = data.camera_summary()
    csv = pd.read_csv(IMAGES / "image_dataset.csv")
    assert s["n_frames"] == len(csv) and s["n_images"] == 12
    assert s["counts"]["plastic"] == int((csv["TRUE_CLASS"] == "Plastic").sum())
    r = data.search_frames(cls="cotton", limit=5)
    assert r["total"] == 12 and all(f["url"].startswith("/media/generated/CAM_") for f in r["frames"])
    plastic = data.search_frames(cls="plastic")
    assert plastic["total"] == 0 and plastic["matching_without_image"] == s["counts"]["plastic"]
    cm = data.usda_confusion()
    decided = csv[csv["PRED_CLASS"] != "ND"]
    agree = sum(t.upper().replace("-", "_") == p for t, p in zip(decided["TRUE_CLASS"], decided["PRED_CLASS"]))
    assert cm["n"] == len(csv) and cm["not_determined"] == int((csv["PRED_CLASS"] == "ND").sum())
    assert cm["accuracy"] == pytest.approx(agree / len(csv), abs=1e-4)


def test_partial_data_is_empty_not_an_error(data):
    assert data.manifest() == [] and data.cosmos_results() == []
    ev = data.eval()
    assert ev["available"] is False and "eval.json" in ev["reason"]
    assert data.videos() == [] and len(data.missing_videos()) == 12
    steps = {s["id"]: s for s in data.pipeline()}
    assert steps["curator"]["status"] == "empty" and steps["cosmos"]["status"] == "empty"


# ============================================================================ Cosmos cache reader
@pytest.fixture
def cosmos_tree(tree, tmp_path, monkeypatch):
    """A copy of the tree with a gin.cosmos-shaped warm_report / eval and curated manifest (test inputs)."""
    root = tmp_path / "data"
    shutil.copytree(tree, root, symlinks=True)
    if HAS_IMAGES:
        cam = next(p for p in (root / "generated").iterdir() if p.name.startswith("CAM_") and (p / "frames").exists())
        img = next((cam / "frames").rglob("*.png"))
        frames = pd.read_parquet(cam / "frames.parquet")
        name = frames[frames["image"] == img.relative_to(cam).as_posix()]["image_name"].iloc[0]
        hhmmss = name.split("_")[-1].split(".")[0].replace(":", "")
    else:
        cam, name, hhmmss = None, "img_2023-11-02_10:28:50.png", "102850"
    seq = cam.name if cam else "CAM_2023-11-02"
    clips = root / "curated" / "clips"
    clips.mkdir(parents=True)
    (clips / f"{seq}_{hhmmss}.jpg").write_bytes(b"\xff\xd8test")
    man = [{"clip_id": f"{seq}_{hhmmss}", "media_type": "image", "clip_uri": f"clips/{seq}_{hhmmss}.jpg",
            "sequence_name": seq, "kept": True, "caption": "t", "caption_model": "gin_template",
            "labels": {"true_class": "cotton"}}]
    (root / "curated" / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man))
    ph = root / "cache" / "worldmodels" / "placeholders" / "abc.mp4"
    ph.parent.mkdir(parents=True)
    ph.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    other = "/workspace/elsewhere/gin/data/"   # absolute paths written on another machine are re-rooted
    rep = {"results": [
        {"item": f"{seq}_{hhmmss}", "kind": "classify", "path": f"{other}curated/clips/{seq}_{hhmmss}.jpg",
         "output": {"class": "cotton", "confidence": 0.9, "plastic_visible": False, "notes": "n"},
         "source": "cosmos3-local", "real": True, "latency_ms": 1500, "true_class": "cotton"},
        {"item": "CAM_2099-01-01_000000", "kind": "classify", "path": "x.jpg", "output": None,
         "source": "heuristic-fallback", "real": False, "latency_ms": 1},
        {"item": "VID_X_000", "kind": "describe", "path": "y.mp4", "output": {"step": "ginning", "what_happens": "w"},
         "source": "cache", "origin_source": "nim", "real": True, "sequence_name": "VID_X"},
        {"item": "VID_X_001", "kind": "describe", "path": "y.mp4", "output": None, "source": "cache",
         "origin_source": "cosmos3-local", "cache_match": "nearest", "real": False, "sequence_name": "VID_X"},
        {"item": f"{seq}_{hhmmss}", "kind": "what_if", "job": "plastic_strip_in_stream", "title": "A plastic strip",
         "path": f"{other}cache/worldmodels/placeholders/abc.mp4", "output": None, "source": "heuristic-fallback",
         "placeholder": True, "real": False, "image": f"{other}curated/clips/{seq}_{hhmmss}.jpg", "prompt": "p"},
    ]}
    (root / "cache" / "gin").mkdir(parents=True)
    (root / "cache" / "gin" / "warm_report.json").write_text(json.dumps(rep))
    ev = {"classes": ["cotton", "plastic", "empty_tray", "hand"],
          "cosmos_reasoner": {"n": 1, "accuracy": 1.0, "counted_sources": {"cosmos3-local": 1},
                              "excluded_sources": {"heuristic-fallback": 1},
                              "confusion": {"labels": ["cotton", "plastic", "empty_tray", "hand"],
                                            "matrix": [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]}},
          "usda_model_same_frames": {"n": 1, "accuracy": 1.0, "confusion": {"labels": ["cotton", "plastic", "empty_tray", "hand"],
                                                                            "matrix": [[1, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4]}}}
    (root / "cache" / "gin" / "eval.json").write_text(json.dumps(ev))
    monkeypatch.setenv("GIN_DATA_DIR", str(root))
    from gin.copilot.data import GinData
    return GinData(root, ttl=0)


def test_cosmos_sources_are_never_promoted(cosmos_tree):
    rs = cosmos_tree.cosmos_results()
    by = {(r["task"], r["clip_id"]): r for r in rs}
    real = [r for r in rs if r["task"] == "classify" and r["source"] == "cosmos3-local"][0]
    assert real["is_model"] and real["class"] == "cotton" and real["latency_s"] == 1.5
    heur = by[("classify", "CAM_2099-01-01_000000")]
    assert not heur["is_model"] and heur["class"] is None and "not Cosmos 3" in heur["label"]
    assert by[("describe", "VID_X_000")]["is_model"] and by[("describe", "VID_X_000")]["label"] == "cache of nim"
    nearest = by[("describe", "VID_X_001")]
    assert not nearest["is_model"] and "not counted" in nearest["label"] and nearest["text"] is None
    wi = [r for r in rs if r["task"] == "what_if"][0]
    assert wi["placeholder"] and not wi["is_model"] and wi["source"] == "placeholder"
    assert wi["media_url"].startswith("/media/cache/worldmodels/placeholders/") and wi["source_frame_url"]
    s = cosmos_tree.cosmos_summary()["tasks"]
    assert s["classify"] == {"total": 2, "model": 1, "placeholder": 0, "by_source": {"cosmos3-local": 1, "heuristic-fallback": 1}}
    assert s["what_if"]["model"] == 0 and s["what_if"]["placeholder"] == 1


@pytest.mark.skipif(not HAS_IMAGES, reason="real gin-camera PNGs not available")
def test_classification_lands_on_its_frame_and_eval_is_read(cosmos_tree):
    tagged = [f for f in cosmos_tree.frames() if f.get("cosmos")]
    assert len(tagged) == 1 and tagged[0]["cosmos"]["class"] == "cotton" and tagged[0]["url"]
    ev = cosmos_tree.eval()
    assert ev["available"] and ev["cosmos"]["accuracy"] == 1.0 and ev["cosmos"]["confusion"]["n"] == 1
    assert ev["cosmos"]["sources"] == {"cosmos3-local": 1} and ev["usda"]["confusion"]["n"] == 1


def test_eval_with_no_real_outputs_is_an_empty_state(cosmos_tree):
    p = cosmos_tree.cache_gin / "eval.json"
    p.write_text(json.dumps({"cosmos_reasoner": {"n": 0, "accuracy": None, "confusion": {"labels": ["cotton"], "matrix": [[0]]}},
                             "note": "No real Cosmos Reasoner outputs yet"}))
    ev = cosmos_tree.eval()
    assert ev["available"] is False and "No real Cosmos" in ev["reason"]


# ============================================================================ API
def test_endpoints(client):
    h = client.get("/api/health").json()
    assert [s["id"] for s in h["steps"]] == ["data", "mosaico", "curator", "cosmos", "copilot"]
    assert h["kinds"]["lint_lot"] == 84 and h["llm"]["backend"] == "scripted"
    for url in ("/api/flow", "/api/sources", "/api/camera", "/api/camera/eval", "/api/videos", "/api/suggestions",
                "/api/trials/lint", "/api/trials/plastic", "/api/tools"):
        assert client.get(url).status_code == 200, url
    lint = client.get("/api/trials/lint", params={"by": "cultivar", "metric": ["neps"]}).json()
    assert {g["key"] for g in lint["groups"]} == {"DG3385", "FM1830", "PHY444", "NG4545"}
    pl = client.get("/api/trials/plastic", params={"by": ["treatment"], "plastic": "Multi-ply"}).json()
    assert pl["n_runs"] == 45 and pl["groups"][0]["key"] == {"treatment": "GLCC Low"}
    assert client.get("/api/trials/lint", params={"by": "nope"}).status_code == 400
    assert client.get("/api/camera", params={"cls": "banana"}).status_code == 400
    src = {s["id"]: s for s in client.get("/api/sources").json()["sources"]}
    assert src["hoefler_film_1948"]["internal_only"] is True and src["hoefler_film_1948"]["license"] == "CC BY-NC-ND 4.0"
    assert "Pelletier" in src["usda_gin_camera"]["attribution"]
    r = client.get("/")
    assert r.status_code == 200 and "Gin Copilot" in r.text
    assert client.get("/static/app.js").headers["content-type"].startswith("text/javascript")


@pytest.mark.skipif(not HAS_IMAGES, reason="real gin-camera PNGs not available")
def test_media_serves_frames(client):
    f = client.get("/api/camera", params={"limit": 1}).json()["frames"][0]
    r = client.get(f["url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert client.head(f["url"]).status_code == 200


def test_media_path_traversal_is_blocked(client, tree, tmp_path):
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"\x89PNGsecret")
    link = tree / "generated" / "evil.png"
    if not link.exists():
        os.symlink(outside, link)
    (tree / "generated" / "notes.py").write_text("x = 1")
    for bad in ("/media/../../etc/passwd", "/media/%2e%2e/%2e%2e/etc/passwd", "/media/generated/..%2F..%2Fetc%2Fpasswd",
                "/media//etc/passwd", "/media/%2Fetc%2Fpasswd", "/media/generated/evil.png", "/media/generated/notes.py",
                "/media/generated/LOT_001_T2_DG3385/../../../../etc/hosts", "/media/.hidden.png", "/media/C:%5Cwin.ini",
                f"/media/{outside}"):
        r = client.get(bad)
        assert r.status_code == 404, bad
        assert b"secret" not in r.content
    from gin.copilot.app import safe_media_path
    assert safe_media_path(tree, "generated/evil.png") is None
    assert safe_media_path(tree, "generated/LOT_001_T2_DG3385/meta.json") is not None


def test_empty_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("COPILOT_SCRIPT_DELAY", "0")
    from fastapi.testclient import TestClient
    from gin.copilot.app import create_app
    c = TestClient(create_app(backend="scripted"))
    for url in ("/api/health", "/api/flow", "/api/camera", "/api/camera/eval", "/api/videos", "/api/trials/lint",
                "/api/trials/plastic", "/api/sources", "/api/suggestions"):
        assert c.get(url).status_code == 200, url
    assert c.get("/api/suggestions").json()["demo"] == []
    text, _ = chat(c, "hello")
    assert "No GinWorld records" in text
    text, _ = chat(c, "Which lint-cleaner setup gave the best length uniformity?")
    assert "no" in text.lower() and "uniformity" in text.lower()


# ============================================================================ scripted chat
def test_scripted_answers_are_computed_from_the_data(client):
    df = lint_df()
    best_trt = int(df.groupby("trt")["uniformity"].mean().idxmax())
    text, evs = chat(client, "Which lint-cleaner setup gave the best length uniformity?")
    assert f"**T{best_trt}" in text and f"{df[df.trt == best_trt]['uniformity'].mean():.1f}" in text
    assert "n = 12" in text
    assert any(e.get("type") == "ui" and e.get("tab") == "trials" for e in evs)

    nep = df.groupby("cultivar")["Neps"].mean()
    text, _ = chat(client, "Does cultivar matter for neps?")
    assert f"**{nep.idxmin()}**" in text and f"{nep.min():.0f}" in text

    text, evs = chat(client, "How much seed cotton does the GLCC lose with the plastic?")
    pdf = plastic_df()
    m = pdf[pdf["Seed Cotton Removed (lb/bale)"].notna()]
    assert f"{len(m)} of {len(pdf)} runs" in text
    assert f"{m[m.Treatment == 'GLCC High']['Seed Cotton Removed (lb/bale)'].mean():.2f}" in text
    assert "does not show" in text

    text, evs = chat(client, "Which machine removes the most plastic, and at what size?")
    top = pdf.groupby(["Machine", "Size"])["% Removed"].mean().idxmax()
    assert f"{top[0]} × {top[1]}" in text
    assert any(e.get("type") == "card" and e["card"]["type"] == "note" and "15 of 135" in e["card"]["text"] for e in evs)

    text, _ = chat(client, "What if module wrap tears into the cotton?")
    assert "No Cosmos 3 what-if has been generated yet" in text


@pytest.mark.skipif(not HAS_IMAGES, reason="real gin-camera PNGs not available")
def test_scripted_camera_answers(client):
    text, evs = chat(client, "How well does Cosmos 3 spot plastic on the gin camera, vs the USDA model?")
    assert "no Cosmos 3 evaluation yet" in text
    csv = pd.read_csv(IMAGES / "image_dataset.csv")
    assert f"all {len(csv)} loaded frames" in text
    cards = [e["card"] for e in evs if e.get("type") == "card"]
    assert [c["type"] for c in cards] == ["matrix"] and "USDA" in cards[0]["title"]   # no empty Cosmos matrix
    text, evs = chat(client, "Show me plastic frames from the gin camera")
    assert "none of their images is on disk" in text
    text, evs = chat(client, "Show me cotton frames from the gin camera")
    assert any(e.get("type") == "card" and e["card"]["type"] == "frames" for e in evs)


def test_scripted_with_cosmos_cache(cosmos_tree, monkeypatch):
    monkeypatch.setenv("COPILOT_SCRIPT_DELAY", "0")
    from fastapi.testclient import TestClient
    from gin.copilot.app import create_app
    c = TestClient(create_app(cosmos_tree, backend="scripted"))
    text, _ = chat(c, "What if a plastic strip gets into the gin stream?")
    assert "0 generated by Cosmos 3" in text and "placeholder" in text
    assert "not a model result" in text
    if HAS_IMAGES:
        text, _ = chat(c, "How well does Cosmos 3 spot plastic on the gin camera, vs the USDA model?")
        assert "100.0 % accuracy on n = 1 frames" in text


# ============================================================================ Claude backend (mocked client)
class FakeStream:
    def __init__(self, events, final):
        self.events, self.final = events, final

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        async def gen():
            for e in self.events:
                yield e
        return gen()

    async def get_final_message(self):
        return self.final


class FakeClaude:
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kw):
        self.calls.append(json.loads(json.dumps(kw, default=lambda o: getattr(o, "__dict__", str(o)))))
        events, final = self.turns.pop(0)
        return FakeStream(events, final)


def test_claude_tool_loop(data):
    from gin.copilot.agent import TOOL_SPECS, ClaudeAgent, Session, Toolbox
    tool = lambda i, n, inp: SimpleNamespace(type="tool_use", id=i, name=n, input=inp)  # noqa: E731
    text = lambda t: SimpleNamespace(type="text", text=t)  # noqa: E731
    fake = FakeClaude([
        ([SimpleNamespace(type="thinking", thinking="Group by setup."), text("Checking. ")],
         SimpleNamespace(stop_reason="tool_use", content=[text("Checking. "), tool("t1", "lint_stats", {"by": "setup", "metrics": ["uniformity"]}),
                                                          tool("t2", "plastic_stats", {"by": ["colour"]})])),
        ([text("T7 is highest.")], SimpleNamespace(stop_reason="end_turn", content=[text("T7 is highest.")])),
    ])
    s = Session()
    ev = collect(ClaudeAgent(Toolbox(data), client=fake).run(s, "best setup?"))
    assert ev[0]["type"] == "thinking" and ev[-1]["type"] == "done"
    assert any(e["type"] == "card" and e["card"]["type"] == "table" for e in ev)
    first = fake.calls[0]
    assert first["model"] == "claude-opus-5-5" and first["thinking"]["type"] == "adaptive"
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert all(t["eager_input_streaming"] for t in first["tools"])
    assert {t["name"] for t in first["tools"]} == {t["name"] for t in TOOL_SPECS}
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"} and "84 lint lots" in first["system"][1]["text"]
    results = {r["tool_use_id"]: r for r in fake.calls[1]["messages"][-1]["content"]}
    assert '"n_lots": 84' in results["t1"]["content"] and '"values"' not in results["t1"]["content"]
    assert results["t2"]["is_error"] is True and "INVALID_INPUT" in results["t2"]["content"]
    assert len(s.claude_messages) == 4


def test_claude_errors_roll_back(data):
    from gin.copilot.agent import ClaudeAgent, Session, Toolbox

    class Boom(FakeClaude):
        def _stream(self, **kw):
            raise RuntimeError("network down")
    s = Session()
    ev = collect(ClaudeAgent(Toolbox(data), client=Boom([])).run(s, "x"))
    assert ev[-1]["type"] == "error" and "network down" in ev[-1]["message"] and s.claude_messages == []
    ev = collect(ClaudeAgent(Toolbox(data), client=FakeClaude([([], SimpleNamespace(stop_reason="refusal", content=[]))])).run(Session(), "x"))
    assert "declined" in "".join(e.get("delta", "") for e in ev if e["type"] == "text")


def test_backend_choice(monkeypatch, data):
    from gin.copilot.agent import ClaudeAgent, ScriptedAgent, Toolbox, make_agent
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("COPILOT_LLM", raising=False)
    assert isinstance(make_agent(Toolbox(data)), ScriptedAgent)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert isinstance(make_agent(Toolbox(data)), ClaudeAgent)
    monkeypatch.setenv("COPILOT_LLM", "scripted")
    assert isinstance(make_agent(Toolbox(data)), ScriptedAgent)
