"""python -m gin.copilot [--port 7860] [--host 0.0.0.0]"""
from __future__ import annotations

import argparse
import logging
import os


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m gin.copilot", description="Gin Copilot web app (GinWorld)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("COPILOT_PORT", 7860)))
    ap.add_argument("--host", default=os.environ.get("COPILOT_HOST", "127.0.0.1"))
    ap.add_argument("--data-dir", help="GIN_DATA_DIR (default gin/data)")
    ap.add_argument("--llm", choices=["claude", "scripted"], help="chat backend (default: claude if ANTHROPIC_API_KEY)")
    a = ap.parse_args()
    if a.data_dir:
        os.environ["GIN_DATA_DIR"] = a.data_dir
    if a.llm:
        os.environ["COPILOT_LLM"] = a.llm
    logging.basicConfig(level=os.environ.get("COPILOT_LOG", "INFO"))
    import uvicorn

    from .app import create_app
    app = create_app()
    print(f"Gin Copilot -> http://{'localhost' if a.host in ('0.0.0.0', '127.0.0.1') else a.host}:{a.port}   "
          f"data: {app.state.data.root}   chat: {app.state.agent.label}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
