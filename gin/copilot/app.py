"""Gin Copilot web app (docs/GIN.md section 6).

    python -m gin.copilot [--port 7860] [--host 0.0.0.0]
    uvicorn gin.copilot.app:create_app --factory --port 7860

Reads GIN_DATA_DIR (default gin/data) only; media are served from inside it, nowhere else.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import re
from pathlib import Path
from urllib.parse import unquote

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from .agent import TOOL_SPECS, Session, Toolbox, demo_prompts, make_agent
from .data import (ANOMALY_TYPES, CLASS_LABEL, CLASSES, LINT_METRICS, SIM_LABEL, SIM_NOTE, GinData, clean_json,
                   mosaico_status, source_card)

# Windows takes MIME types from the registry (.js is sometimes text/plain, so browsers refuse the UI scripts).
for _ext, _type in ((".js", "text/javascript"), (".css", "text/css"), (".svg", "image/svg+xml"), (".mp4", "video/mp4"),
                    (".webm", "video/webm"), (".json", "application/json"), (".png", "image/png"),
                    (".jpg", "image/jpeg"), (".jpeg", "image/jpeg"), (".md", "text/markdown")):
    mimetypes.add_type(_type, _ext)

STATIC_DIR = Path(__file__).resolve().parent / "static"
VENDOR_DIR = Path(__file__).resolve().parents[2] / "copilot" / "static" / "vendor"   # marked + DOMPurify, shared
MEDIA_SUFFIXES = {".mp4", ".webm", ".png", ".jpg", ".jpeg", ".json", ".md"}
log = logging.getLogger("gin.copilot.app")


def safe_media_path(root: Path, path: str) -> Path | None:
    """Resolve a /media/<path> request inside GIN_DATA_DIR, or None. Rejects absolute paths, '..', NUL, hidden
    parts and anything whose real location is outside the data dir (symlinks into raw/ inside it are fine)."""
    path = unquote(path)
    if not path or "\x00" in path or "\\" in path or path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return None
    parts = Path(path).parts
    if any(p in ("..", ".") or p.startswith(".") for p in parts):
        return None
    root = root.resolve()
    allowed = [root]
    raw = root / "raw"
    try:
        if raw.is_dir():
            allowed.append(raw.resolve())     # raw/ may be a symlink to a bigger disk
    except OSError:
        pass
    p = root.joinpath(*parts)
    try:
        real = p.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not any(real == a or real.is_relative_to(a) for a in allowed) or not real.is_file():
        return None
    if p.suffix.lower() not in MEDIA_SUFFIXES or real.suffix.lower() not in MEDIA_SUFFIXES:
        return None
    return real


def create_app(data: GinData | None = None, backend: str | None = None) -> FastAPI:
    app = FastAPI(title="Gin Copilot", version="1.0")
    data = data or GinData()
    tb = Toolbox(data)
    sessions: dict[str, Session] = {}
    app.state.data, app.state.toolbox = data, tb
    app.state.agent = make_agent(tb, backend)

    def session(sid: str | None) -> Session:
        if sid and sid in sessions:
            return sessions[sid]
        s = Session(id=sid) if sid else Session()
        sessions[s.id] = s
        return s

    def llm() -> dict:
        a = app.state.agent
        return {"backend": a.name, "label": a.label}

    # -------------------------------------------------------------- pages & media
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    if VENDOR_DIR.is_dir():
        app.mount("/vendor", StaticFiles(directory=VENDOR_DIR), name="vendor")

    @app.api_route("/media/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def media(path: str):
        p = safe_media_path(data.root, path)
        if p is None:
            raise HTTPException(404, "not found")
        return FileResponse(p, media_type=mimetypes.guess_type(p.name)[0] or "application/octet-stream")

    # -------------------------------------------------------------- overview
    @app.get("/api/health")
    def health():
        return clean_json({"data_dir": str(data.root), "llm": llm(), "steps": data.pipeline(llm()),
                           "sim_step": data.sim_step(),
                           "mosaico": mosaico_status(), "kinds": data.kind_counts(),
                           "fixture": any(r.get("fixture") for r in data.records()[:5])})

    @app.get("/api/flow")
    def flow():
        cs = data.cosmos_summary()
        return clean_json({"steps": data.pipeline(llm()), "sim_step": data.sim_step(), "cosmos": cs, "curator": {k: v for k, v in data.curator_info().items()
                                                                                       if k != "dataset_card"},
                           "camera": data.camera_summary(), "kinds": data.kind_counts(), "mosaico": mosaico_status(),
                           "tools": [t["name"] for t in TOOL_SPECS], "llm": llm()})

    @app.get("/api/sources")
    def sources():
        return clean_json({"sources": data.sources()})

    # -------------------------------------------------------------- gin camera
    @app.get("/api/camera")
    def camera(cls: str | None = None, day: str | None = None, label: str = Query("hand", pattern="^(hand|usda|cosmos)$"),
               disagree: str | None = Query(None, pattern="^(usda|cosmos)$"), limit: int = Query(120, ge=1, le=2000),
               offset: int = Query(0, ge=0)):
        try:
            r = data.search_frames(cls=cls, day=day, label=label, disagree=disagree, limit=limit, offset=offset)
        except LookupError as e:
            raise HTTPException(400, str(e))
        return clean_json({**r, "summary": data.camera_summary(), "classes": CLASSES, "class_label": CLASS_LABEL})

    @app.get("/api/camera/eval")
    def camera_eval():
        return clean_json(data.eval())

    # -------------------------------------------------------------- videos
    @app.get("/api/videos")
    def videos():
        return clean_json({"videos": data.videos(), "missing": data.missing_videos(), "what_ifs": data.what_ifs(),
                           "curator": {k: v for k, v in data.curator_info().items() if k != "dataset_card"}})

    # -------------------------------------------------------------- trials
    @app.get("/api/trials/lint")
    def lint(by: str = "setup", metric: list[str] = Query(default=["uniformity", "neps", "length_in"]),
             cultivar: str | None = None, site: str | None = None):
        try:
            r = data.lint_stats(by=by, metrics=metric, cultivar=cultivar, site=site)
        except LookupError as e:
            raise HTTPException(400, str(e))
        return clean_json({**r, "all_metrics": LINT_METRICS, "lots": data.lint_lots()})

    @app.get("/api/trials/plastic")
    def plastic(by: list[str] = Query(default=["machine", "size"]), machine: str | None = None,
                plastic: str | None = None, size: str | None = None):
        try:
            r = data.plastic_stats(by=by, machine=machine, plastic=plastic, size=size)
        except LookupError as e:
            raise HTTPException(400, str(e))
        runs = data.plastic_runs()
        return clean_json({**r, "plastics": sorted({x.get("plastic") for x in runs if x.get("plastic")}),
                           "sizes": list(dict.fromkeys(g["key"].get("size") for g in data.plastic_stats(by=["size"])["groups"]))})

    # -------------------------------------------------------------- GinSim replay (docs/GIN.md section 7)
    @app.get("/api/sessions")
    def gin_sessions():
        return clean_json({"sessions": data.sessions(), "anomaly_types": ANOMALY_TYPES, "synthetic": True,
                           "label": SIM_LABEL, "note": SIM_NOTE, "source": source_card("ginsim")})

    @app.get("/api/sessions/{seq}")
    def gin_session_detail(seq: str):
        try:
            return clean_json(data.session(seq))
        except LookupError as e:
            raise HTTPException(404, str(e))

    @app.get("/api/sessions/{seq}/signals")
    def gin_session_signals(seq: str, hz: float = Query(10.0, gt=0, le=100), t0: float | None = None,
                        t1: float | None = None, col: list[str] | None = Query(default=None)):
        try:
            return clean_json(data.session_signals(seq, hz=hz, t0=t0, t1=t1, columns=col))
        except LookupError as e:
            raise HTTPException(404, str(e))
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))

    # -------------------------------------------------------------- chat
    @app.get("/api/suggestions")
    def suggestions():
        return {"demo": demo_prompts(data), "llm": llm()}

    @app.get("/api/tools")
    def tools():
        return {"tools": TOOL_SPECS}

    @app.post("/api/tools/{name}")
    def call_tool(name: str, body: dict = Body(default={})):
        s = session(body.pop("session_id", None))
        out = tb.call(name, body, s.ctx)
        return JSONResponse(clean_json(out), status_code=400 if out.get("is_error") else 200)

    @app.post("/api/chat")
    async def chat(body: dict = Body(...)):
        text = (body.get("message") or "").strip()
        if not text:
            raise HTTPException(400, "empty message")
        s = session(body.get("session_id"))
        agent = app.state.agent

        async def gen():
            yield {"event": "session", "data": json.dumps({"session_id": s.id, "backend": agent.name, "label": agent.label})}
            try:
                async for ev in agent.run(s, text):
                    yield {"event": ev.get("type", "message"), "data": json.dumps(clean_json(ev), default=str)}
            except Exception as e:  # noqa: BLE001
                log.exception("chat failed")
                yield {"event": "error", "data": json.dumps({"type": "error", "message": str(e)})}
        return EventSourceResponse(gen(), ping=10)

    @app.post("/api/chat/reset")
    def chat_reset(body: dict = Body(default={})):
        sessions.pop(body.get("session_id", ""), None)
        return {"ok": True}

    @app.post("/api/refresh")
    def refresh():
        data.refresh()
        return {"ok": True}

    return app


def __getattr__(name: str):   # `uvicorn gin.copilot.app:app` works too, without building the app at import time
    if name == "app":
        return create_app()
    raise AttributeError(name)
