"""The OptAudio Studio web app.

``create_app()`` builds the FastAPI application; the module-level ``app`` is what
``uvicorn optaudio.server.app:app`` (and ``optaudio serve``) run. The single-file
UI lives in ``static/index.html`` and is served from ``/`` – it is deliberately
self-contained (inline CSS/JS, embedded SVG, no CDN, no webfonts) so it works in
a sandboxed preview iframe with no network access at all.
"""

from __future__ import annotations

from .app import JOBS, app, create_app

__all__ = ["JOBS", "app", "create_app"]
