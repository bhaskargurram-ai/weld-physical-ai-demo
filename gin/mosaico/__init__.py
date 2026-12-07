"""GinWorld <-> Mosaico data layer (docs/GIN.md sections 2-3).

    python -m gin.mosaico ingest [--offline]       raw/ -> generated/ records + Mosaico sequences
    python -m gin.mosaico export [--max-images N]  generated/ (or Mosaico) -> export/ (curation input)
    python -m gin.mosaico query-smoke              print what the copilot's query functions return

    from gin.mosaico import list_records, get_record, camera_frames, lint_lots, plastic_runs, videos
    from gin.mosaico import sessions, get_session, session_events   # GinSim: SIMULATED signals + real footage

Online (default) reads mosaicod at MOSAICO_HOST:MOSAICO_PORT; MOSAICO_OFFLINE=1 (or mosaicod unreachable)
reads gin/data/generated/ with the same return shapes.
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "list_records": "gin.mosaico.query", "get_record": "gin.mosaico.query", "camera_frames": "gin.mosaico.query",
    "camera_frame_bytes": "gin.mosaico.query", "lint_lots": "gin.mosaico.query", "plastic_runs": "gin.mosaico.query",
    "videos": "gin.mosaico.query", "is_offline": "gin.mosaico.query",
    "sessions": "gin.mosaico.query", "get_session": "gin.mosaico.query", "session_events": "gin.mosaico.query",
    "session_camera_frame_bytes": "gin.mosaico.query",
    "build": "gin.mosaico.ingest", "push_record": "gin.mosaico.ingest", "export": "gin.mosaico.export",
}
__all__ = list(_EXPORTS)


def __getattr__(name):  # lazy, so `python -m gin.mosaico` does not pre-import the SDK
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(name)


def __dir__():
    return sorted(__all__)
