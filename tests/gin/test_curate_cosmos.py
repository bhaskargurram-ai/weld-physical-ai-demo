"""gin.curate + gin.cosmos on REAL files (docs/GIN.md sections 4-5).

Fixture data:
  * gin-camera frames: real USDA-ARS PNGs + their real labels from ``image_dataset.csv`` (Zenodo 12104349),
    from ``GIN_TEST_CAMERA_DIR``, ``gin/data/raw/usda_gin_camera/final_dataSet`` or
    ``/tmp/claude-0/vit/final_dataSet``; one of them (img_2023-11-07_11:20:19.png) is truncated in the archive.
  * film: two 6 s excerpts of the 1919 USDA film (archive.org 33-2.mp4): 0-6 s (NARA slate "RG 33-2") and
    200-206 s (a worker at the gin saws). Cut with ffmpeg from ``GIN_TEST_VIDEO``,
    ``gin/data/raw/usda_film_1919/usda_1919.mp4`` or cached in ``<tmp>/gin-test-media/``.
Tests that need data which is not present are skipped (never replaced by synthetic media).
The Cosmos Reasoner / Generator are mocked through ``worldmodels.http.set_transport`` (canned OpenAI answers).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlparse

import httpx
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gin import config as gcfg  # noqa: E402
from gin import cosmos as gcos  # noqa: E402
from gin import curate as gcur  # noqa: E402
from gin import prompts as gp  # noqa: E402
from worldmodels import config as wconfig  # noqa: E402
from worldmodels import reason  # noqa: E402
from worldmodels.http import set_transport  # noqa: E402

CORRUPT_PNG = "img_2023-11-07_11:20:19.png"
MEDIA_CACHE = Path(tempfile.gettempdir()) / "gin-test-media"


# ----------------------------------------------------------------------------- real data discovery
def _camera_root() -> Path | None:
    for c in (os.environ.get("GIN_TEST_CAMERA_DIR"), gcfg.REPO_ROOT / "gin/data/raw/usda_gin_camera/final_dataSet",
              "/tmp/claude-0/vit/final_dataSet"):
        if c and (Path(c) / "image_dataset.csv").exists() and (Path(c) / "Cotton").is_dir():
            return Path(c)
    return None


def _film_excerpt(start_s: int) -> Path | None:
    """6 s H.264 excerpt of the real 1919 film starting at ``start_s`` (cut once, cached outside the repo)."""
    out = MEDIA_CACHE / f"usda_1919_{start_s}s_6s.mp4"
    if out.exists() and out.stat().st_size > 0:
        return out
    for c in (os.environ.get("GIN_TEST_VIDEO"), gcfg.REPO_ROOT / "gin/data/raw/usda_film_1919/usda_1919.mp4"):
        if c and Path(c).exists() and shutil.which("ffmpeg"):
            out.parent.mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start_s), "-i", str(c),
                                "-t", "6", "-map", "0:v:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                                "-pix_fmt", "yuv420p", "-an", str(out)], capture_output=True)
            if r.returncode == 0 and out.exists():
                return out
    return None


CAMERA = _camera_root()
FILM_SAWS = _film_excerpt(200)
FILM_SLATE = _film_excerpt(0)
need_camera = pytest.mark.skipif(CAMERA is None, reason="real USDA gin-camera frames not available")
need_film = pytest.mark.skipif(FILM_SAWS is None or FILM_SLATE is None, reason="real 1919 film not available")


def _source(sid: str) -> dict:
    s = gcfg.SOURCES[sid]
    return {"id": sid, **{k: s[k] for k in ("title", "authors", "url", "doi", "license", "internal_only")},
            "attribution": gcfg.attribution(sid)}


def _cotton_rows(n: int) -> list[dict]:
    """First ``n`` readable Cotton frames + the truncated one, with their real CSV rows (joined on folder AND
    name: IMAGE_NAME alone is not unique in image_dataset.csv)."""
    rows = {r["IMAGE_NAME"]: r for r in csv.DictReader(open(CAMERA / "image_dataset.csv"))
            if r["TRUE_CLASS"] == "Cotton"}
    names = sorted(p.name for p in (CAMERA / "Cotton").glob("*.png") if p.name != CORRUPT_PNG)[:n]
    if (CAMERA / "Cotton" / CORRUPT_PNG).exists():
        names.append(CORRUPT_PNG)
    return [rows[nm] for nm in names if nm in rows]


def build_export(root: Path, n_images: int = 4, film: bool = True) -> Path:
    """Export dir in the docs/GIN.md section-3 format from real files."""
    exp = root / "export"
    (exp / "frames").mkdir(parents=True)
    if CAMERA is not None:
        for k, r in enumerate(_cotton_rows(n_images)):
            cid = f"CAM_{r['DATE_TIME'][:10]}_{k:04d}"
            shutil.copy(CAMERA / "Cotton" / r["IMAGE_NAME"], exp / "frames" / f"{cid}.png")
            (exp / f"{cid}.json").write_text(json.dumps({
                "clip_id": cid, "sequence_name": f"CAM_{r['DATE_TIME'][:10]}", "kind": "camera_day",
                "media_type": "image", "t0_s": 0.0, "t1_s": 0.0, "source": _source("usda_gin_camera"),
                "labels": {"true_class": r["TRUE_CLASS"], "usda_model_class": r["PRED_CLASS"]},
                "captured_at": r["DATE_TIME"], "photos": [f"frames/{cid}.png"]}))
    if film and FILM_SAWS is not None:
        scene = gcfg.VIDEO_FILES["usda_film_1919"][0]["scene"]
        for cid, src, t0 in (("VID_USDA1919_T200", FILM_SAWS, 200.0), ("VID_USDA1919_T000", FILM_SLATE, 0.0)):
            shutil.copy(src, exp / f"{cid}.mp4")
            (exp / f"{cid}.json").write_text(json.dumps({
                "clip_id": cid, "sequence_name": "VID_USDA1919", "kind": "video", "media_type": "video",
                "t0_s": t0, "t1_s": t0 + 6.0, "source": _source("usda_film_1919"), "labels": {}, "scene": scene}))
    return exp


@pytest.fixture(scope="module")
def curated_lite(tmp_path_factory):
    if CAMERA is None or FILM_SAWS is None:
        pytest.skip("real gin-camera frames and 1919 film needed")
    root = tmp_path_factory.mktemp("gin")
    exp = build_export(root)
    rows = gcur.run_lite(exp, root / "curated", workers=2)
    return root / "curated", rows


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tmp_path / "gindata"))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))      # restored after use_gin_data_dir() changes it
    for k in ("COSMOS_BACKEND", "COSMOS_REASONER_BACKEND", "COSMOS_GENERATOR_BACKEND", "NVIDIA_API_KEY",
              "NGC_API_KEY", "COSMOS_CACHE", "COSMOS_CACHE_DIR", "COSMOS_REASONER_MODEL", "COSMOS_FRAMEWORK_DIR",
              "COSMOS_TRANSFER_BACKEND", "COSMOS_FALLBACK"):
        monkeypatch.delenv(k, raising=False)
    wconfig.clear_probe_cache()
    reason._MODEL_MEMO.clear()
    yield tmp_path
    set_transport(None)
    wconfig.clear_probe_cache()


# ----------------------------------------------------------------------------- curation
def test_lite_manifest_schema_and_files(curated_lite):
    out, rows = curated_lite
    lines = [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines()]
    assert lines == rows and len(rows) >= 6
    for r in rows:
        assert tuple(r) == gcur.MANIFEST_KEYS
        assert set(r["source"]) == set(gcur.SOURCE_KEYS) and r["source"]["license"] and r["source"]["attribution"]
        if r["clip_uri"]:
            assert not Path(r["clip_uri"]).is_absolute() and (out / r["clip_uri"]).exists()
    imgs = [r for r in rows if r["media_type"] == "image"]
    vids = [r for r in rows if r["media_type"] == "video"]
    assert {r["kind"] for r in imgs} == {"camera_day"} and {r["kind"] for r in vids} == {"video"}
    assert all(r["clip_uri"].endswith(".jpg") for r in imgs if r["kept"])
    assert all(r["clip_uri"].endswith(".mp4") for r in vids)
    # labels normalised to the 4-class vocabulary, raw spelling kept
    lab = next(r["labels"] for r in imgs if r["kept"])
    assert lab["true_class"] == "cotton" and lab["true_class_raw"] == "Cotton"
    assert lab["usda_model_class"] in (*gp.CLASSES, None)
    import lance
    t = lance.dataset(str(out / "lance")).to_table()
    assert t.num_rows == len(rows) and "embedding_weldlite_v1" in t.column_names
    card = (out / "dataset_card.md").read_text()
    for s in ("usda_gin_camera", "CC BY 4.0", "usda_film_1919", "Public Domain Mark 1.0", "internal only"):
        assert s in card
    assert "INTERNAL USE ONLY" not in card        # no CC BY-NC-ND source in this fixture
    assert not (out / "curator_skipped_stages.json").exists()


def test_lite_filters_keep_bw_film_and_bright_cotton(curated_lite):
    out, rows = curated_lite
    by = {r["clip_id"]: r for r in rows}
    saws = by["VID_USDA1919_T200"]                       # 6 s -> one 5 s clip (1 s tail < min 2 s)
    assert saws["kept"], saws
    assert (saws["t0_s"], saws["t1_s"]) == (200.0, 205.0) and saws["quality"]["width"] == 720
    assert "black-and-white" in saws["caption"] and saws["caption_model"] == gcur.TEMPLATE_MODEL
    slate = by["VID_USDA1919_T000"]                      # NARA "RG 33-2" digital slate
    assert not slate["kept"] and slate["reject_reason"] == "archive_slate"
    cotton = [r for r in rows if r["media_type"] == "image" and r["clip_id"] and r["quality"].get("mean_luma")]
    assert cotton and all(r["kept"] for r in cotton)     # bright (luma > 120), low-contrast frames all kept
    assert min(r["quality"]["mean_luma"] for r in cotton) > 120
    bad = [r for r in rows if r["reject_reason"] == "unreadable"]
    if (CAMERA / "Cotton" / CORRUPT_PNG).exists():          # the truncated PNG of the real archive
        assert len(bad) == 1 and bad[0]["media_type"] == "image"
    else:
        assert bad == []


def test_image_caption_uses_only_sidecar_facts(curated_lite):
    out, rows = curated_lite
    r = next(r for r in rows if r["media_type"] == "image" and r["kept"])
    sc = json.loads(next((out.parent / "export").glob(f"{r['clip_id']}.json")).read_text())
    cap = r["caption"]
    assert sc["captured_at"] in cap and "Hand label: Cotton" in cap and "plastic-detection camera" in cap
    assert "CC BY 4.0" in cap
    assert r["labels"]["usda_model_class_raw"] not in cap    # the USDA model's output is not a caption fact


def test_gin_filters_unit():
    """Quality values measured on the real data (see GinThresholds) -> keep / reject."""
    from curate.common import ClipInput
    from curate.manifest import ClipRecord

    def rec(q, image=False, span=5.0):
        inp = ClipInput(clip_id="x", video=Path("x.mp4"), sidecar={}, media_type="image" if image else "video")
        return ClipRecord(clip_id="x", clip_uri="", source=inp, start_s=0, end_s=span, quality=q)

    cases = [
        (rec({"blur": 72.0, "motion": 1.34, "glare_frac": 0.004, "dark_frac": 0.005, "mean_luma": 93.5}), None),
        (rec({"blur": 39.0, "glare_frac": 0.078, "dark_frac": 0.0, "mean_luma": 201.4}, image=True), None),
        (rec({"blur": 100.0, "motion": 0.9, "glare_frac": 0.0, "dark_frac": 0.6, "mean_luma": 30.0}), None),  # intertitle
        (rec({"blur": 108.7, "motion": 0.027, "glare_frac": 0.0, "dark_frac": 0.84, "mean_luma": 11.4}), "archive_slate"),
        (rec({"blur": 442.7, "motion": 0.07, "glare_frac": 0.0, "dark_frac": 0.907, "mean_luma": 4.2}), "near_black"),
        (rec({"blur": 2.4, "motion": 0.49, "glare_frac": 0.0, "dark_frac": 0.3, "mean_luma": 22.5}), "extreme_blur"),
        (rec({"blur": 1.0, "glare_frac": 0.99, "dark_frac": 0.0, "mean_luma": 254.0}, image=True), "blank_white"),
        (rec({"error": "cannot read"}, image=True), "unreadable"),
        (rec({"blur": 80.0, "motion": 1.0, "dark_frac": 0.0, "mean_luma": 90.0}, span=1.0), "too_short"),
    ]
    gcur.gin_filters([c for c, _ in cases], gcur.GinThresholds())
    assert [c.reject_reason for c, _ in cases] == [e for _, e in cases]


@need_camera
def test_near_duplicates_removed_within_label(tmp_path):
    exp = build_export(tmp_path, n_images=3, film=False)
    sc = sorted(p for p in exp.glob("CAM_*.json"))[0]
    d = json.loads(sc.read_text())
    dup = dict(d, clip_id=d["clip_id"] + "_dup", photos=d["photos"])      # the same real frame exported twice
    (exp / f"{dup['clip_id']}.json").write_text(json.dumps(dup))
    rows = gcur.run_lite(exp, tmp_path / "curated")
    reasons = [r["reject_reason"] for r in rows if r["media_type"] == "image"]
    assert reasons.count("near_duplicate") == 1 and reasons.count(None) == 3
    dup_row = next(r for r in rows if r["reject_reason"] == "near_duplicate")
    assert dup_row["clip_id"] in (d["clip_id"], dup["clip_id"])   # one copy of the pair survives


def test_card_flags_internal_only(tmp_path):
    row = {"clip_id": "VID_HOEFLER1948_000", "media_type": "video", "clip_uri": "clips/x.mp4",
           "sequence_name": "VID_HOEFLER1948", "kind": "video", "t0_s": 0.0, "t1_s": 5.0, "kept": True,
           "reject_reason": None, "quality": {}, "caption": "c", "caption_model": gcur.TEMPLATE_MODEL, "labels": {},
           "source": gcur.gin_source({"source": {"id": "hoefler_film_1948"}})}
    assert row["source"]["internal_only"] is True and row["source"]["license"] == "CC BY-NC-ND 4.0"
    card = gcur.write_card([row], tmp_path, "lite").read_text()
    assert "INTERNAL USE ONLY" in card and "hoefler_film_1948" in card


# ----------------------------------------------------------------------------- curator-next
def _curator_validate():
    spec = importlib.util.spec_from_file_location("weld_curate_configs_test", ROOT / "tests" / "test_curate_configs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._validate


@need_film
@pytest.mark.parametrize("captioner", ["qwen3_8_27b_fp8", "cosmos3_nano"])
def test_curator_next_configs_only(tmp_path, monkeypatch, captioner):
    monkeypatch.delenv("S3_PREFIX", raising=False)
    monkeypatch.delenv("CURATOR_S3_PROFILE", raising=False)
    exp = build_export(tmp_path, n_images=2)
    out = tmp_path / "curated"
    assert gcur.run_curator_next(exp, out, configs_only=True, captioner=captioner) is None
    validate = _curator_validate()
    cfgs = {p.stem: yaml.safe_load(p.read_text()) for p in sorted((out / "configs").glob("*.yaml"))}
    for c in cfgs.values():
        validate(c)                       # real Curator pydantic models (extra="forbid") when the checkout exists
    cut = cfgs["01-video-cut"]
    assert cut["input"]["uris"] == ["s3://raw/ginworld/VID_USDA1919_T000.mp4", "s3://raw/ginworld/VID_USDA1919_T200.mp4"]
    assert cut["split"]["duration_s"] == 5.0 and cut["output"]["media_root"] == str((out / "curator").resolve())
    assert cut["execution"]["storage_profile"] == "ginworld"
    assert "GinWorld" in (out / "configs" / "01-video-cut.yaml").read_text()
    assert not (out / "configs" / "weld_caption_prompt.txt").exists()
    if captioner == "cosmos3_nano":
        tmpl = cfgs["07-multimodal-caption"]["inference"]["prompt"]["template"]
        assert tmpl == gp.GIN_CURATOR_CAPTION_PROMPT and "weld" not in tmpl.lower()
    else:
        assert cfgs["03-video-caption"]["model"]["variant"] == "qwen3_8_27b_fp8"
    inputs = json.loads((out / "configs" / "inputs.json").read_text())
    assert {i["clip_id"] for i in inputs} == {"VID_USDA1919_T000", "VID_USDA1919_T200"}
    assert not (out / "manifest.jsonl").exists()


@need_film
def test_curator_next_skipped_stages_fall_back(tmp_path, monkeypatch):
    """Orchestration with Curator's runner stubbed: cut+transcode 'publish' a real cut of the film into the
    Curator Lance table; caption and embed fail -> template captions + lite embeddings + skipped json."""
    import lance
    import pyarrow as pa

    from curate import curator_next as cn
    from curate.video import transcode

    exp = build_export(tmp_path, n_images=2)
    out = (tmp_path / "curated").resolve()
    home = tmp_path / "curator_home"
    home.mkdir()
    monkeypatch.setenv("CURATOR_HOME", str(home))
    monkeypatch.setattr(cn, "write_aws_profile", lambda s3, path=None: tmp_path / "aws")
    monkeypatch.setattr(cn, "upload_inputs", lambda *a, **k: [])
    monkeypatch.setattr(cn, "patch_remote_code", lambda *a, **k: [])

    def fake_run_stage(yaml_path, curator_home, profile):
        if yaml_path.stem == "01-video-cut":
            clip = out / "curator" / "clips" / "c-saws-0.mp4"
            transcode(exp / "VID_USDA1919_T200.mp4", clip, 0.0, 5.0)
            lance.write_dataset(pa.table({
                "source_uri": ["s3://raw/ginworld/VID_USDA1919_T200.mp4"], "span_id": ["s0"],
                "start_ns": [0], "end_ns": [5_000_000_000], "clip_id": ["c-saws-0"], "clip_uri": [str(clip)]}),
                str(out / "curator" / "lance"))
            return {"ok": True}
        if yaml_path.stem in ("03-video-caption", "04-video-embed"):
            raise RuntimeError(f"Curator stage {yaml_path.name} failed:\nCUDA out of memory")
        return {"ok": True}

    monkeypatch.setattr(cn, "run_stage", fake_run_stage)
    rows = gcur.run_curator_next(exp, out)
    skipped = json.loads((out / "curator_skipped_stages.json").read_text())
    assert set(skipped) == {"03-video-caption", "04-video-embed"}
    vid = [r for r in rows if r["media_type"] == "video"]
    assert len(vid) == 1 and vid[0]["clip_id"] == "c-saws-0" and vid[0]["clip_uri"] == "clips/c-saws-0.mp4"
    assert vid[0]["kept"] and vid[0]["caption_model"] == gcur.TEMPLATE_MODEL and (out / "clips/c-saws-0.mp4").exists()
    assert (vid[0]["t0_s"], vid[0]["t1_s"]) == (200.0, 205.0)
    assert any(r["media_type"] == "image" and r["kept"] for r in rows)
    t = lance.dataset(str(out / "lance")).to_table()
    assert t.num_rows == len(rows) and "embedding_weldlite_v1" in t.column_names
    assert "Cosmos Curator stages skipped" in (out / "dataset_card.md").read_text()


# ----------------------------------------------------------------------------- prompts / parsing
def test_parse_classification_variants():
    p = gp.parse_classification('<think>white fluff, a yellow strip</think>\n```json\n{"class": "Plastic", '
                                '"confidence": "85%", "plastic_visible": "yes", "notes": "yellow film"}\n```')
    assert p["class"] == "plastic" and p["confidence"] == 0.85 and p["plastic_visible"] is True
    assert p["reasoning"] == "white fluff, a yellow strip"
    assert gp.parse_classification('Answer: {"class": "Empty-Tray", "confidence": 0.9, "plastic_visible": false}')["class"] == "empty_tray"
    assert gp.parse_classification("{'class': 'HIE', 'confidence': 70, 'plastic_visible': False,}")["class"] == "hand"
    q = gp.parse_classification('{"class": "cotton", "confidence": 0.6}')
    assert q["plastic_visible"] is False and q["warnings"]
    for bad in ("I think this is cotton.", '{"class": "maybe", "confidence": 0.5}', ""):
        with pytest.raises(gp.GinParseError):
            gp.parse_classification(bad)
    assert [gp.norm_class(v) for v in ("COTTON", "PLASTIC", "EMPTY_TRAY", "HIE", "ND", "PLASTIC_COTTON", None)] == \
        ["cotton", "plastic", "empty_tray", "hand", None, None, None]


def test_parse_description():
    d = gp.parse_description('```json\n{"step": "Gin stand", "equipment": "saw gin", "what_happens": "Lint is '
                             'pulled off the seed.", "safety_notes": "none", "era_note": "belt-driven"}\n```')
    assert d["step"] == "ginning" and d["equipment"] == ["saw gin"] and d["safety_notes"] == []
    assert gp.parse_description('{"step": "bale_press"}')["step"] == "bale_press"
    assert gp.parse_description('{"step": "people talking"}')["step"] == "other"
    with pytest.raises(gp.GinParseError):
        gp.parse_description("no json here")


def test_prompts_never_contain_labels():
    msgs = gp.classify_messages() + gp.classify_messages(retry=True)
    text = json.dumps(msgs).lower()
    assert "hand label" not in text and "true_class" not in text and "usda_model" not in text
    gen = gp.gin_scene_prompt("A plastic strip appears.", scene="gin_camera", width=736, height=544)
    assert gen["aspect_ratio"] == "4,3" and gen["subjects"][0]["action"] == "A plastic strip appears."
    assert {j["id"] for j in gp.WHAT_IF_JOBS} >= {"module_wrap_tear", "plastic_strip_in_stream", "gin_stand_modern"}


# ----------------------------------------------------------------------------- Cosmos warm (mocked backends)
def _answers(rows):
    imgs = sorted(r["clip_id"] for r in rows if r["media_type"] == "image" and r["kept"])
    assert len(imgs) >= 4
    return {
        imgs[0]: '{"class": "plastic", "confidence": 0.7, "plastic_visible": true, "notes": "yellow speck"}',
        imgs[1]: '<think>only cotton</think>{"class": "cotton", "confidence": 0.9, "plastic_visible": false, "notes": "ok"}',
        imgs[2]: "The image shows a lot of white cotton.",       # real but unparseable (also on retry)
        imgs[3]: 500,                                            # backend error -> heuristic fallback
        "VID_USDA1919_T200": '{"step": "ginning", "equipment": ["saw gin stand"], "what_happens": "A worker '
                             'points at the gin saws.", "safety_notes": ["exposed saws"], "era_note": "open saws"}',
    }


def _transport(answers, calls):
    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "nvidia/Cosmos3-Nano"}]}) if path.endswith("/models") \
                else httpx.Response(503, text="loading")
        if path.endswith("/chat/completions"):
            body = json.loads(req.content)
            calls.append(body)
            part = body["messages"][-1]["content"][0]
            url = (part.get("image_url") or part.get("video_url"))["url"]
            stem = Path(unquote(urlparse(url).path)).stem
            ans = answers.get(stem, '{"step": "other"}')
            if ans == 500:
                return httpx.Response(500, text="internal error")
            return httpx.Response(200, json={"model": "nvidia/Cosmos3-Nano",
                                             "choices": [{"message": {"role": "assistant", "content": ans}}]})
        return httpx.Response(503, text="generator down")
    return httpx.MockTransport(handler)


def test_warm_eval_counts_only_real_outputs(curated_lite, isolated, monkeypatch):
    out, rows = curated_lite
    answers, calls = _answers(rows), []
    set_transport(_transport(answers, calls))
    monkeypatch.setenv("COSMOS_BACKEND", "local")
    monkeypatch.setenv("COSMOS_TRANSFER_BACKEND", "omni")
    logs: list[str] = []
    gcos.warm(out, limit_images=4, preset="smoke", log=logs.append)
    assert os.environ["DATA_DIR"] == str(isolated / "gindata")           # use_gin_data_dir() was called
    assert (isolated / "gindata" / "cache" / "worldmodels" / "chat").is_dir()

    # the hand label never reaches the model
    sent = json.dumps(calls).lower()
    assert "true_class" not in sent and "hand label" not in sent and "usda_model" not in sent

    res = json.loads(gcos.report_path().read_text())["results"]
    for r in res:
        assert {"item", "kind", "output", "source", "latency_ms", "path"} <= set(r)
    cls = {r["item"]: r for r in res if r["kind"] == "classify"}
    imgs = sorted(cls)
    assert cls[imgs[0]]["output"]["class"] == "plastic" and cls[imgs[0]]["source"] == "cosmos3-local"
    assert cls[imgs[2]]["real"] and cls[imgs[2]]["output"] is None and cls[imgs[2]]["parse_error"]
    assert cls[imgs[3]]["source"] == "heuristic-fallback" and not cls[imgs[3]]["real"] and cls[imgs[3]]["output"] is None
    assert cls[imgs[3]]["raw_text"] is None and "HTTP 500" in cls[imgs[3]]["error"]
    assert any("classify" in m and "(cosmos3-local," in m and " ms)" in m for m in logs)
    assert any("heuristic-fallback; reasoner backend=local" in m for m in logs)

    ev = json.loads(gcos.eval_path().read_text())
    c = ev["cosmos_reasoner"]
    assert (c["n"], c["n_real_outputs"], c["n_unparseable_real_outputs"], c["n_excluded_not_model_output"]) == (2, 3, 1, 1)
    assert c["accuracy"] == 0.5 and c["confusion"]["matrix"][0] == [1, 1, 0, 0]
    assert c["per_class"]["cotton"]["recall"] == 0.5 and c["per_class"]["plastic"]["precision"] == 0.0
    assert c["excluded_sources"] == {"heuristic-fallback": 1}
    u = ev["usda_model_same_frames"]
    assert u["n"] + u["n_not_determined"] == 2                         # scored on exactly the counted frames
    assert sum(i["counted"] for i in ev["items"]) == 2

    # describe -> real step; the transfer job picks that clip because a REAL description says "ginning"
    d = next(r for r in res if r["kind"] == "describe")
    assert d["output"]["step"] == "ginning" and d["output"]["safety_notes"] == ["exposed saws"]
    gen = [r for r in res if r["kind"] in ("what_if", "transfer")]
    assert gen and all(r["source"] == "heuristic-fallback" and r["placeholder"] and r["output"] is None for r in gen)
    tr = next(r for r in gen if r["kind"] == "transfer")
    assert tr["item"] == "VID_USDA1919_T200" and "Cosmos Reasoner description" in tr["picked_by"]
    assert Path(tr["controls"]["edge"]).exists()
    assert any("placeholder, not a model output" in m for m in logs)

    # replay with no backend: cached real answers come back as source=cache (origin cosmos3-local) and still count
    set_transport(None)
    wconfig.clear_probe_cache()
    monkeypatch.setenv("COSMOS_BACKEND", "replay")
    gcos.warm(out, limit_images=4, do_describe=False, do_generate=False, do_transfer=False, log=logs.append)
    c2 = json.loads(gcos.eval_path().read_text())["cosmos_reasoner"]
    assert c2["n"] == 2 and c2["accuracy"] == 0.5 and c2["counted_sources"] == {"cache of cosmos3-local": 2}


def test_compute_eval_ignores_heuristic_and_placeholder_results():
    base = {"kind": "classify", "path": "p", "true_class": "cotton", "usda_model_class": "cotton"}
    results = [
        {**base, "item": "a", "source": "cosmos3-local", "real": True, "output": {"class": "cotton"}},
        {**base, "item": "b", "source": "nim", "real": True, "output": {"class": "plastic"}},
        # even if a fallback carried something class-like, it must never be scored
        {**base, "item": "c", "source": "heuristic-fallback", "real": False, "output": {"class": "cotton"}},
        {**base, "item": "d", "source": "cache", "origin_source": "heuristic-fallback", "real": False,
         "output": {"class": "cotton"}},
        {**base, "item": "e", "true_class": None, "source": "cosmos3-local", "real": True, "output": {"class": "cotton"}},
    ]
    ev = gcos.compute_eval(results)
    c = ev["cosmos_reasoner"]
    assert c["n"] == 2 and c["accuracy"] == 0.5 and c["n_excluded_not_model_output"] == 2
    assert ev["usda_model_same_frames"]["n"] == 2 and ev["usda_model_same_frames"]["accuracy"] == 1.0
    assert gcos.is_real({"source": "cache", "origin_source": "cosmos3-local"})
    assert not gcos.is_real({"source": "cache", "origin_source": "cosmos3-local", "cache_match": "same-video-assessment"})
    assert not gcos.is_real({"source": "cosmos3-local", "placeholder": True})
    empty = gcos.compute_eval([{**base, "item": "c", "source": "heuristic-fallback", "real": False, "output": None}])
    assert empty["cosmos_reasoner"]["accuracy"] is None and empty["note"]


def test_select_frames_is_class_balanced():
    rows = [{"clip_id": f"{c}{i}", "kept": True, "media_type": "image", "labels": {"true_class": c}}
            for c in ("cotton", "plastic") for i in range(5)] + \
           [{"clip_id": "h0", "kept": True, "media_type": "image", "labels": {"true_class": "hand"}}]
    sel = gcos.select_frames(rows, 5)
    from collections import Counter
    assert Counter(r["labels"]["true_class"] for r in sel) == {"cotton": 2, "plastic": 2, "hand": 1}
