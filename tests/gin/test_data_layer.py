"""GinWorld data layer: gin.fetch skip/stream logic, table parsing on the real USDA CSVs (fixtures), camera-day
records, export sidecars accepted by curate.common.discover_inputs, offline queries. No network.

Fixtures: tests/gin/fixtures/ holds the real figshare tables (LengthUniformity.csv + ColumnDescriptions.txt,
PlasticExtraction_0.csv + Column Descriptions.txt) and 12 real rows of the Zenodo image_dataset.csv. The PNGs
used for camera frames are tiny placeholders written by the test (stand-ins for the 640x480 images, only so the
file plumbing can be checked); no test output is used as data.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def gin_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tmp_path / "gin"))
    monkeypatch.setenv("MOSAICO_OFFLINE", "1")
    from gin.mosaico import query
    query.clear_cache()
    return tmp_path / "gin"


def _png(path: Path, k: int = 0) -> None:
    import cv2
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((8, 8, 3), 40 * (k % 6), np.uint8)
    cv2.imwrite(str(path), img)


@pytest.fixture
def raw(gin_dir):
    """raw/ with the real tables + the 12-row camera CSV and placeholder PNGs in class folders (one missing)."""
    r = gin_dir / "raw"
    (r / "usda_lint_cleaner").mkdir(parents=True)
    (r / "usda_plastic_trials").mkdir(parents=True)
    for f in ("LengthUniformity.csv", "ColumnDescriptions.txt"):
        shutil.copy(FIX / f, r / "usda_lint_cleaner" / f)
    for f in ("PlasticExtraction_0.csv", "Column Descriptions.txt"):
        shutil.copy(FIX / f, r / "usda_plastic_trials" / f)
    cam = r / "usda_gin_camera" / "final_dataSet"
    cam.mkdir(parents=True)
    shutil.copy(FIX / "image_dataset_sample.csv", cam / "image_dataset.csv")
    import csv
    rows = list(csv.DictReader(open(cam / "image_dataset.csv")))
    for k, row in enumerate(rows):
        if row["IMAGE_NAME"] == "img_2023-11-26_18:01:20.png":
            continue                                 # not downloaded -> image stays null
        _png(cam / row["TRUE_CLASS"] / row["IMAGE_NAME"], k)
    return r


# ------------------------------------------------------------------ fetch


class _Resp(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_download_skips_existing_file(tmp_path, monkeypatch):
    from gin import fetch

    def boom(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(fetch, "_open", boom)
    f = tmp_path / "a.bin"
    f.write_bytes(b"x" * 10)
    assert fetch.download("https://example.invalid/a", f, expected_size=10)["status"] == "skipped"
    assert fetch.download("https://example.invalid/a", f)["status"] == "skipped"     # unknown size, non-empty


def test_download_resumes_part_and_renames(tmp_path, monkeypatch):
    from gin import fetch
    data = bytes(range(200))
    seen = {}

    def fake_open(url, headers=None, timeout=60):
        seen["range"] = (headers or {}).get("Range")
        start = int(seen["range"].split("=")[1].rstrip("-")) if seen["range"] else 0
        return _Resp(data[start:], 206 if start else 200)
    monkeypatch.setattr(fetch, "_open", fake_open)
    f = tmp_path / "b.bin"
    (tmp_path / "b.bin.part").write_bytes(data[:50])
    r = fetch.download("https://example.invalid/b", f, expected_size=len(data))
    assert r["status"] == "fetched" and seen["range"] == "bytes=50-"
    assert f.read_bytes() == data and not (tmp_path / "b.bin.part").exists()


def test_download_failure_is_reported_not_raised(tmp_path, monkeypatch):
    import urllib.error
    from gin import fetch

    def http429(url, headers=None, timeout=60):
        raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
    monkeypatch.setattr(fetch, "_open", http429)
    monkeypatch.setattr(fetch, "_backoff", lambda *a: False)
    r = fetch.download("https://upload.wikimedia.org/x.webm", tmp_path / "x.webm")
    assert r["status"] == "failed" and "429" in r["error"] and not (tmp_path / "x.webm").exists()


def test_class_balanced_subset():
    from gin.fetch import class_balanced
    rows = ([{"c": "A", "t": f"{i:03d}"} for i in range(50)] + [{"c": "B", "t": f"{i:03d}"} for i in range(3)]
            + [{"c": "C", "t": f"{i:03d}"} for i in range(20)])
    out = class_balanced(rows, 30, class_key="c", order_key="t")
    by = {c: [r for r in out if r["c"] == c] for c in "ABC"}
    assert len(out) == 30 and len(by["B"]) == 3 and abs(len(by["A"]) - len(by["C"])) <= 1
    assert by["A"][0]["t"] == "000" and by["A"][-1]["t"] == "049"          # spread over the whole range
    assert class_balanced(rows, 0) == []


def test_member_dest_rejects_unsafe_paths(tmp_path):
    from gin.fetch import _member_dest
    assert _member_dest(tmp_path, "final_dataSet/image_dataset.csv") == tmp_path / "final_dataSet/image_dataset.csv"
    assert _member_dest(tmp_path, "final_dataSet/Cotton/img_2023-11-10_13:03:20.png").name == "img_2023-11-10_13:03:20.png"
    for bad in ("../x.png", "final_dataSet/../../x.png", "/etc/passwd", "final_dataSet/Cotton/a.sh",
                "other/Cotton/a.png", "final_dataSet/a/b/c.png"):
        assert _member_dest(tmp_path, bad) is None


def _tar_xz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_fetch_gin_camera_streams_only_selected(tmp_path, monkeypatch):
    from gin import fetch
    csv_bytes = (FIX / "image_dataset_sample.csv").read_bytes()
    import csv
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode())))
    members = {"final_dataSet/image_dataset.csv": csv_bytes}
    for r in rows:
        members[f"final_dataSet/{r['TRUE_CLASS']}/{r['IMAGE_NAME']}"] = b"png-bytes-" + r["IMAGE_NAME"].encode()
    members["final_dataSet/../evil.png"] = b"x"
    blob = _tar_xz(members)
    calls = []

    def fake_open(url, headers=None, timeout=60):
        calls.append(url)
        return _Resp(blob)
    monkeypatch.setattr(fetch, "_open", fake_open)
    rep = fetch.fetch_gin_camera(max_images=4, root=tmp_path / "cam")
    assert rep["status"] == "fetched", rep
    imgs = fetch.existing_camera_images(tmp_path / "cam")
    assert len(imgs) == 4
    assert sorted(p.parent.name for p in imgs.values()) == ["Cotton", "Empty-Tray", "HIE", "Plastic"]
    assert not (tmp_path / "evil.png").exists() and not list((tmp_path / "cam").rglob("*.part"))
    # second run: everything on disk -> no network
    rep2 = fetch.fetch_gin_camera(max_images=4, root=tmp_path / "cam")
    assert rep2["status"] == "skipped" and len(calls) == 1


# ------------------------------------------------------------------ tables


def test_lint_lot_parsing_and_grouping(raw):
    from gin.mosaico.ingest import lint_lot_records
    recs = lint_lot_records(raw)
    assert len(recs) == 84
    meta, lot = recs[0]
    assert meta["sequence_name"] == "LOT_001_T2_DG3385" and meta["kind"] == "lint_lot"
    assert meta["setup"] == "Experimental saw gin coupled to saw-type lint cleaner in NM"
    assert (meta["gin_type"], meta["site"], meta["cultivar_name"]) == ("saw", "NM", "Dyna-Gro 3385")
    assert meta["date"] is None and meta["test_day"] == "1-Jun" and meta["test_time"] == "11:00"
    assert set(lot) >= {"settings", "seed_cotton", "lint_after_cleaning", "lint_before_cleaning", "plant"}
    assert lot["settings"]["sgdensit"] is None                        # '.' in the source
    assert lot["seed_cotton"]["wagon"]["waghull"] == 2.65
    assert lot["lint_after_cleaning"]["hvi"]["uniformity"] == 82.1 == meta["uniformity"]
    assert lot["lint_after_cleaning"]["afis"]["Neps"] == 407.5 == meta["neps"]
    assert lot["lint_after_cleaning"]["mdta3"]["ta1lint"] == 97.705
    assert lot["plant"] == {"room_temp_f": 80, "room_rh_pct": 14.8}
    assert all(v is None for v in lot["lint_before_cleaning"]["hvi"].values())
    by_trt = {m["trt"]: (m["gin_type"], m["site"]) for m, _ in recs}
    assert by_trt == {1: ("saw", "NM"), 2: ("saw", "NM"), 3: ("roller", "NM"), 4: ("roller", "NM"),
                      5: ("saw", "MS"), 6: ("saw", "MS"), 7: ("saw", "GA")}
    assert sum(m["has_before_cleaning"] for m, _ in recs) > 0
    assert len({m["sequence_name"] for m, _ in recs}) == 84


def test_plastic_run_parsing(raw):
    from gin.mosaico.ingest import plastic_run_records
    recs = plastic_run_records(raw)
    assert len(recs) == 135
    metas = [m for m, _ in recs]
    assert metas[0]["sequence_name"] == "PLASTIC_RUN_001" and metas[-1]["sequence_name"] == "PLASTIC_RUN_135"
    assert sum(m["seed_cotton_lost_lb_bale"] is None for m in metas) == 120
    assert {m["machine"] for m in metas} == {"GLCC", "SM", "CC"}
    assert metas[0]["airflow_cfm"] == 10300.0 and metas[1]["airflow"] is None and metas[1]["airflow_cfm"] is None
    assert metas[1]["machine_name"] == "typical cotton gin stick machine"
    _, run = recs[99]
    assert run["% Removed"] is not None and run["Cotton MCwb (%)"] is None     # original column names, '.' -> null


# ------------------------------------------------------------------ camera days + export + offline query


def _tiny_video(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10",
                    "-t", "2", "-pix_fmt", "yuv420p", str(path)], check=True)


@pytest.fixture
def built(raw, gin_dir):
    from gin.mosaico.ingest import build, build_video
    out = build(["lint_lot", "plastic_run", "camera_day"])
    if shutil.which("ffmpeg"):
        _tiny_video(raw / "usda_film_1919" / "t.mp4")
        spec = {"name": "t.mp4", "url": "https://archive.org/download/x/t.mp4", "seq": "VID_TEST", "year": 1919,
                "color": False, "scene": "test pattern"}
        out["video"] = [build_video(gin_dir / "generated", "usda_film_1919", spec)]
    return out


def test_camera_day_records(built, gin_dir, raw):
    import pandas as pd
    cams = built["camera_day"]
    assert "CAM_2023-11-26" in cams and "CAM_2023-10-20" in cams
    d = gin_dir / "generated" / "CAM_2023-11-26"
    meta = json.loads((d / "meta.json").read_text())
    fr = pd.read_parquet(d / "frames.parquet")
    assert list(fr.columns[:6]) == ["t_ns", "image", "true_class", "pred_class", "vit4_class", "vit2_class"]
    assert meta["n_frames"] == len(fr) == 2 and meta["n_images"] == 1 and meta["n_hand"] == 1
    missing = fr[fr["image_name"] == "img_2023-11-26_18:01:20.png"].iloc[0]
    assert pd.isna(missing["image"])                                  # not downloaded -> null, not faked
    present = fr[fr["image"].notna()].iloc[0]
    assert pd.isna(present["vit4_class"])                             # 'ND' in the source
    p = d / present["image"]
    src = raw / "usda_gin_camera" / "final_dataSet" / "Plastic" / "img_2023-11-26_18:34:27.png"
    assert p.is_file() and not p.is_symlink() and os.path.samefile(p, src)     # hard link
    m10 = json.loads((gin_dir / "generated" / "CAM_2023-10-20" / "meta.json").read_text())
    assert m10["n_empty_tray"] == 3 and m10["date"] == "2023-10-20" and m10["t0_ns"] > 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_video_record(built, gin_dir):
    d = gin_dir / "generated" / "VID_TEST"
    meta = json.loads((d / "meta.json").read_text())
    assert (d / "video.mp4").is_file() and (d / "poster.jpg").is_file()
    assert (meta["width"], meta["height"], meta["color"], meta["year"]) == (320, 240, False, 1919)
    assert meta["duration_s"] == pytest.approx(2.0, abs=0.2) and meta["scene"] == "test pattern"
    from gin.mosaico.ingest import ffprobe
    info = ffprobe(d / "video.mp4")
    assert info["codec"] == "h264" and info["pix_fmt"] == "yuv420p" and not info["has_audio"]


def test_offline_queries(built, gin_dir):
    from gin.mosaico import query as q
    recs = q.list_records()
    kinds = {k: sum(r["kind"] == k for r in recs) for k in q.KINDS}
    assert kinds["lint_lot"] == 84 and kinds["plastic_run"] == 135 and kinds["camera_day"] == len(built["camera_day"])
    assert all(r["read_from"] == "local" for r in recs)
    ll = q.lint_lots(site="NM", gin_type="roller")
    assert len(ll) == 24 and set(ll["trt"]) == {3, 4}
    assert "uniformityBC" in ll.columns and "ta1lint" in ll.columns
    assert len(q.lint_lots(trt=[1, 2], cultivar="DG3385")) == 6
    pr = q.plastic_runs(machine="GLCC")
    assert len(pr) == 81 and pr["seed_cotton_lost_lb_bale"].isna().sum() > 0
    assert len(q.plastic_runs(pct_removed__gt=90)) > 0
    cf = q.camera_frames(true_class="plastic")
    assert len(cf) == 3 and set(cf["true_class"]) == {"Plastic"}
    assert len(q.camera_frames(day="2023-10-20")) == 3
    assert len(q.camera_frames(has_image=False)) == 1
    assert len(q.camera_frames(limit=2)) == 2
    row = cf[cf["image"].notna()].iloc[0]
    assert q.camera_frame_bytes(row["sequence_name"], row["image"])[:4] == b"\x89PNG"
    g = q.get_record("LOT_001_T2_DG3385")
    assert g["lot"]["settings"]["lot"] == 1 and g["setup"].startswith("Experimental saw gin")
    assert q.get_record("PLASTIC_RUN_001")["run"]["Machine"] == "GLCC"
    cam = q.get_record("CAM_2023-11-26")
    assert len(cam["frames"]) == 2
    if built.get("video"):
        v = q.videos()
        assert len(v) == 1 and v[0]["video_path"] and v[0]["poster_path"]


def test_export_sidecars_valid_for_curation(built, gin_dir):
    from curate.common import discover_inputs
    from gin.mosaico.export import export
    res = export(max_images=6)
    out = gin_dir / "export"
    items = discover_inputs(out)
    imgs = [i for i in items if i.is_image]
    vids = [i for i in items if not i.is_image]
    assert len(imgs) == 6
    by = {}
    for i in imgs:
        by[i.sidecar["labels"]["true_class"]] = by.get(i.sidecar["labels"]["true_class"], 0) + 1
    assert set(by) == {"Cotton", "Plastic", "Empty-Tray", "HIE"} and max(by.values()) - min(by.values()) <= 1
    for i in imgs:
        sc = i.sidecar
        for k in ("clip_id", "sequence_name", "kind", "media_type", "t0_s", "t1_s", "source", "labels", "captured_at"):
            assert k in sc, k
        assert sc["media_type"] == "image" and sc["kind"] == "camera_day" and i.video.is_file()
        assert set(sc["source"]) >= {"id", "title", "authors", "url", "doi", "license", "internal_only", "attribution"}
        assert "usda_model_class" in sc["labels"]
        assert i.source_info["id"] == "usda_gin_camera"
    if built.get("video"):
        assert len(vids) == 1
        sc = vids[0].sidecar
        assert sc["media_type"] == "video" and sc["labels"] == {} and sc["scene"] == "test pattern"
        assert sc["t0_s"] == 0.0 and sc["t1_s"] == pytest.approx(2.0, abs=0.2)
        assert vids[0].video.name == "VID_TEST.mp4"
    # re-export clears stale items
    export(max_images=2)
    assert len([i for i in discover_inputs(out) if i.is_image]) == 2
    assert len(res) >= 6


def _mosaicod_up() -> bool:
    import socket
    try:
        with socket.create_connection((os.environ.get("MOSAICO_HOST", "localhost"),
                                       int(os.environ.get("MOSAICO_PORT", "6726"))), timeout=1):
            return True
    except OSError:
        return False


@pytest.mark.mosaico
@pytest.mark.skipif(not _mosaicod_up(), reason="needs a running mosaicod")
def test_push_and_online_query(built, gin_dir, monkeypatch):
    """Push a real lint lot under a test-only sequence name, read it back online, delete it."""
    from gin.mosaico.ingest import push_record
    from gin.mosaico import query as q
    from mosaico_io.common import connect
    import mosaico_io.common as mc
    src = gin_dir / "generated" / "LOT_001_T2_DG3385"
    dst = gin_dir / "generated" / "TESTONLY_LOT_001"
    shutil.copytree(src, dst)
    meta = json.loads((dst / "meta.json").read_text())
    meta["sequence_name"] = "TESTONLY_LOT_001"
    (dst / "meta.json").write_text(json.dumps(meta))
    client = connect()
    try:
        push_record(dst, client)
        monkeypatch.setenv("MOSAICO_OFFLINE", "0")
        monkeypatch.setattr(mc, "_ONLINE_OK", None)
        q.clear_cache()
        shutil.rmtree(dst)                       # force the payload to come from Mosaico
        g = q.get_record("TESTONLY_LOT_001")
        assert g["read_from"] == "mosaico" and g["lot"]["settings"]["lot"] == 1 and g["setup"].startswith("Experimental")
        ll = q.lint_lots(sequence_name="TESTONLY_*")
        assert len(ll) == 1 and ll.iloc[0]["uniformity"] == 82.1 and ll.iloc[0]["sgdensit"] is None
    finally:
        if client.sequence_exists("TESTONLY_LOT_001"):
            client.sequence_delete("TESTONLY_LOT_001")
        q.clear_cache()
