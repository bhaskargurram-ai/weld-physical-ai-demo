#!/usr/bin/env python3
"""Start the Gin Copilot (GinWorld) locally - works on Windows machines that block pip's .exe shims.

    python scripts/run_gin_copilot.py              # replay: Cosmos results from gin/data/cache, no GPU, no Mosaico
    python scripts/run_gin_copilot.py --live       # use whatever COSMOS_BACKEND / MOSAICO_* your .env says
    python scripts/run_gin_copilot.py --data-dir D # another GIN_DATA_DIR

Open http://localhost:7860 afterwards. Without ANTHROPIC_API_KEY the chat runs in scripted mode (answers computed
from the data, no LLM).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SKIP = {"RUNPOD_API_KEY", "RUNPOD_S3_ACCESS_KEY", "RUNPOD_S3_SECRET_KEY", "GITHUB_TOKEN", "CURATE_BACKEND"}


def load_dotenv(path: Path) -> None:
    """Load .env (same parser as runpod/launch.py); variables already set in the shell win."""
    if not path.exists():
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("launch", ROOT / "runpod" / "launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    for k, v in launch.parse_env_file(path).items():
        if v and k not in _SKIP and not os.environ.get(k):
            os.environ[k] = v


def data_report(data_dir: Path) -> int:
    """Print what the copilot will show; returns the number of records in generated/."""
    from gin.copilot.data import GinData
    d = GinData(data_dir)
    kc = d.kind_counts()
    cam = d.camera_summary()
    cur = d.curator_info()
    cs = d.cosmos_summary()["tasks"]
    print(f"data: {d.root}")
    print(f"  records        {sum(kc.values()):>5}   {json.dumps(kc)}")
    print(f"  camera frames  {cam['n_frames']:>5}   ({cam['n_images']} images on disk, {cam['n_days']} days)")
    print(f"  curated items  {cur['total']:>5}   " + (f"{cur['kept']} kept · captions {', '.join(cur['caption_models']) or '-'}"
                                                   if cur["available"] else "(no curated/manifest.jsonl)"))
    for t, v in cs.items():
        print(f"  cosmos {t:<8} {v['total']:>5}   {v['model']} model results · {json.dumps(v['by_source'])}")
    print(f"  eval.json      {'yes' if (d.cache_gin / 'eval.json').exists() else 'no'}")
    missing = d.missing_videos()
    if missing:
        print(f"  videos not downloaded: {', '.join(m['sequence_name'] for m in missing)}")
    return sum(kc.values())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=int(os.environ.get("COPILOT_PORT", 7860)))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--data-dir", help="GIN_DATA_DIR (default gin/data)")
    p.add_argument("--live", action="store_true", help="do not force replay/offline mode")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    load_dotenv(ROOT / ".env")
    if a.data_dir:
        os.environ["GIN_DATA_DIR"] = str(Path(a.data_dir).resolve())
    if not a.live:
        os.environ.setdefault("COSMOS_BACKEND", "replay")     # Cosmos 3 answers from the cache only
        os.environ.setdefault("MOSAICO_OFFLINE", "1")         # read gin/data/generated directly
    if not os.environ.get("ANTHROPIC_API_KEY"):
        os.environ.setdefault("COPILOT_LLM", "scripted")      # no key: scripted chat computed from the data

    try:
        import uvicorn  # noqa: F401
    except ImportError:
        print("Missing packages. Run:  python -m pip install -r requirements.txt")
        return 1
    from gin import config as gconf
    found = data_report(gconf.data_dir())
    if not found:
        print("\nNo GinWorld records yet - the app will show empty states. To fill it (laptop, no GPU):\n"
              "  python -m gin.run_pipeline --offline --backend lite --fetch-images 120")

    url = f"http://localhost:{a.port}"
    print(f"\nGin Copilot -> {url}   mode: {'live' if a.live else 'replay (no GPU)'}   "
          f"chat: {os.environ.get('COPILOT_LLM') or 'claude'}")
    if not a.no_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    import uvicorn
    from gin.copilot.app import create_app
    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
