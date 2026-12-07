"""GinWorld runner and the DEMO=gin switch on Runpod."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_dry_run_lists_every_stage_in_order(tmp_path):
    r = subprocess.run([sys.executable, "-m", "gin.run_pipeline", "--dry-run", "--offline", "--backend", "lite",
                        "--fetch-images", "12"], cwd=ROOT, capture_output=True, text=True,
                       env={"PATH": "/usr/bin:/bin", "GIN_DATA_DIR": str(tmp_path), "HOME": str(tmp_path)})
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    order = [out.index(s) for s in ("gin.fetch --max-images 12", "gin.mosaico ingest --offline",
                                    "gin.sim --sessions 8", "gin.mosaico export", "gin.curate --backend lite",
                                    "gin.cosmos warm")]
    assert order == sorted(order)


def test_pod_runs_the_gin_chain_and_serves_the_gin_copilot():
    sh = (ROOT / "runpod" / "pod_entry.sh").read_text()
    assert 'if [[ "$DEMO" == gin ]]; then run_gin; else run_weld; fi' in sh
    assert "gin.copilot.app:app" in sh and "-m gin.run_pipeline --only cosmos" in sh
    assert subprocess.run(["bash", "-n", str(ROOT / "runpod" / "pod_entry.sh")]).returncode == 0
    assert '"${COPILOT_APP:-copilot.app:app}"' in (ROOT / "runpod" / "start_all.sh").read_text()


def test_launcher_forwards_the_gin_settings_to_the_pod():
    spec = importlib.util.spec_from_file_location("launch", ROOT / "runpod" / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    for k in ("DEMO", "GIN_FETCH_IMAGES", "GIN_EXPORT_IMAGES", "GIN_WARM_IMAGES", "GIN_WARM_CLIPS"):
        assert k in launch.POD_ENV_KEYS


def test_uvicorn_can_import_the_app_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("GIN_DATA_DIR", str(tmp_path))
    import gin.copilot.app as m
    assert m.app.title
