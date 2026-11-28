"""Web studio backend (FastAPI).

Design rules this module follows:

* **No file access outside the library.** Every endpoint that touches a path
  goes through :meth:`Library.ensure_allowed`, so a request can never read an
  arbitrary file on the machine.
* **No external network calls.** The UI is a single self-contained HTML file –
  no CDN, no fonts, no analytics – because the studio is meant to run on a
  laptop in a train tunnel.
* **Renders are jobs, not requests.** Enhancing a track takes tens of seconds,
  so ``POST /api/render`` returns a job id immediately and the progress is
  polled. The HTTP request never blocks on DSP.
* **The A/B pair is served as plain files** with HTTP ``Range`` support (native
  in Starlette's ``FileResponse``), which is what makes sample-accurate seeking
  in the browser possible.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response

from .. import __version__
from ..media.library import Library, home, human_size, human_time, tempdir
from ..pipeline import (EXTENSION_CODEC, RenderOptions, analyze_file, hrtf_choices, render,
                        render_preview, save_report)
from ..presets import (DEFAULT_PRESET, build as build_profile, codec_tp_margin_db, list_presets,
                       output_filename)

__all__ = ["app", "create_app", "JOBS"]

MAX_JOBS = 40
JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_POOL_SEM = threading.Semaphore(2)          # at most two renders at once


# ----------------------------------------------------------------------- jobs
def _new_job(kind: str, **info: Any) -> str:
    jid = uuid.uuid4().hex[:12]
    with _JOBS_LOCK:
        if len(JOBS) > MAX_JOBS:                    # drop the oldest finished jobs
            for old in sorted([k for k, v in JOBS.items() if v.get("state") in ("done", "error")],
                              key=lambda k: JOBS[k].get("finished", 0))[: len(JOBS) - MAX_JOBS]:
                JOBS.pop(old, None)
        JOBS[jid] = {"id": jid, "kind": kind, "state": "queued", "progress": 0.0,
                     "stage": "", "message": "", "created": time.time(), "finished": 0.0,
                     "result": None, "error": "", **info}
    return jid


def _update(jid: str, **kw: Any) -> None:
    with _JOBS_LOCK:
        job = JOBS.get(jid)
        if job:
            job.update(kw)


def _progress_cb(jid: str):
    def cb(frac: float, stage: str = "", message: str = "") -> None:
        _update(jid, progress=float(frac), stage=str(stage), message=str(message))

    return cb


def _run_job(jid: str, fn) -> None:
    with _POOL_SEM:
        _update(jid, state="running")
        try:
            result = fn(_progress_cb(jid))
            _update(jid, state="done", progress=1.0, result=result, finished=time.time())
        except Exception as exc:                                   # noqa: BLE001
            _update(jid, state="error", error="%s: %s" % (type(exc).__name__, exc),
                    trace=traceback.format_exc()[-2000:], finished=time.time())


def _start(jid: str, fn) -> None:
    threading.Thread(target=_run_job, args=(jid, fn), name="optaudio-job-%s" % jid,
                     daemon=True).start()


# ------------------------------------------------------------------ app factory
def create_app(roots: Optional[List[str]] = None) -> FastAPI:
    app = FastAPI(title="OptAudio Studio", version=__version__,
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    lib = Library.load()
    for r in roots or []:
        try:
            lib.add_root(r)
        except Exception:                                          # noqa: BLE001
            pass

    # ---------------------------------------------------------------- helpers
    def allowed(path: str) -> str:
        try:
            return str(lib.ensure_allowed(path))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    def profile_from(payload: Dict[str, Any]):
        try:
            overrides = payload.get("overrides") or None
            intensity = payload.get("intensity")
            prof = build_profile(payload.get("preset") or DEFAULT_PRESET, overrides,
                                 float(intensity) if intensity is not None else None)
        except Exception as exc:                                   # noqa: BLE001
            raise HTTPException(status_code=400, detail="bad profile: %s" % exc) from exc
        return prof.sanitize()

    # ------------------------------------------------------------------ pages
    here = os.path.dirname(os.path.abspath(__file__))
    index_path = os.path.join(here, "static", "index.html")

    @app.get("/", include_in_schema=False)
    def index() -> Response:
        try:
            with open(index_path, "rb") as fh:
                return Response(fh.read(), media_type="text/html; charset=utf-8")
        except OSError:
            return Response("OptAudio Studio UI missing", status_code=500)

    # ----------------------------------------------------------------- status
    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        from ..ai import describe_environment, is_available
        from ..media.ffmpeg import ffmpeg_info

        ff = ffmpeg_info()
        env = describe_environment()
        return {
            "version": __version__,
            "ffmpeg": ff,
            "ai": {"available": is_available(), "device": env.get("recommended_device"),
                   "cpus": env.get("cpus"), "ram_gb": env.get("ram_gb"),
                   "estimate": env.get("estimate")},
            "hrtfs": hrtf_choices(),
            "presets": list_presets(),
            "default_preset": DEFAULT_PRESET,
            "roots": lib.roots,
            "outputs": lib.outputs,
            "home": str(home()),
            "temp": tempdir(),
            "codec_headroom_db": {k: codec_tp_margin_db(k) for k in EXTENSION_CODEC.values()},
        }

    @app.get("/api/presets")
    def presets() -> Dict[str, Any]:
        return {"presets": list_presets(), "default": DEFAULT_PRESET}

    @app.get("/api/profile/{key}")
    def profile(key: str) -> Dict[str, Any]:
        return build_profile(key).to_dict()

    # ---------------------------------------------------------------- library
    @app.get("/api/browse")
    def browse(path: Optional[str] = Query(None), limit: int = Query(2000, le=10000)) -> Dict[str, Any]:
        if path:
            allowed(path)
        try:
            return lib.browse(path, limit=limit)
        except NotADirectoryError as exc:
            raise HTTPException(status_code=404, detail="not a folder: %s" % exc) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/api/roots")
    def add_root(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        path = str(payload.get("path") or "").strip()
        if not path:
            raise HTTPException(status_code=400, detail="path required")
        p = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(p):
            raise HTTPException(status_code=404, detail="not a folder: %s" % p)
        lib.add_root(p)
        lib.save()
        return {"ok": True, "roots": lib.roots}

    @app.delete("/api/roots")
    def remove_root(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        lib.remove_root(str(payload.get("path") or ""))
        lib.save()
        return {"ok": True, "roots": lib.roots}

    @app.post("/api/outputs")
    def add_output(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        path = str(payload.get("path") or "").strip()
        if not path:
            raise HTTPException(status_code=400, detail="path required")
        p = os.path.abspath(os.path.expanduser(path))
        os.makedirs(p, exist_ok=True)
        lib.add_output(p)
        lib.save()
        return {"ok": True, "outputs": lib.outputs}

    @app.get("/api/info")
    def info(path: str = Query(...), quick: bool = Query(False)) -> Dict[str, Any]:
        allowed(path)
        return lib.info(path, quick=quick).to_dict()

    @app.get("/api/analyze")
    def analyze(path: str = Query(...), quick: bool = Query(True)) -> Dict[str, Any]:
        allowed(path)
        if not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="no such file")
        jid = _new_job("analyze", src=path)

        def work(cb):
            cb(0.2, "decode", "decoding")
            m = analyze_file(path, quick=quick)
            cb(1.0, "done", "measured")
            if not m.get("ok"):
                raise RuntimeError(m.get("error") or "unreadable")
            return m

        _start(jid, work)
        return {"job": jid}

    # ------------------------------------------------------------------ media
    @app.get("/api/media")
    def media(path: str = Query(...), download: bool = Query(False)) -> FileResponse:
        """Stream an audio file (HTTP Range supported by Starlette)."""
        p = allowed(path)
        if not os.path.isfile(p):
            raise HTTPException(status_code=404, detail="no such file")
        name = os.path.basename(p)
        return FileResponse(p, media_type=None, filename=name if download else None,
                            content_disposition_type="attachment" if download else "inline")

    # ----------------------------------------------------------------- render
    @app.post("/api/render")
    def post_render(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        src = allowed(str(payload.get("src") or ""))
        if not os.path.isfile(src):
            raise HTTPException(status_code=404, detail="no such file: %s" % src)
        prof = profile_from(payload)
        dst = payload.get("dst")
        if dst:
            dst = os.path.abspath(os.path.expanduser(str(dst)))
            if os.path.commonpath([dst, str(home())]) != str(home()):
                # anything outside the OptAudio home must be inside the library
                allowed(dst)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        else:
            # No destination given (what the studio UI sends): render into the
            # output folder – the most recently added one, so "Library -> add
            # output folder" is how you choose – and never next to the source.
            # Nobody wants surprise files turning up inside their music library.
            out_root = str(lib.outputs[-1]) if lib.outputs else str(home() / "enhanced")
            os.makedirs(out_root, exist_ok=True)
            dst = os.path.join(out_root, output_filename(os.path.basename(src), prof.output))
        start = float(payload.get("start") or 0.0)
        duration = payload.get("duration")
        jid = _new_job("render", src=src, dst=dst or "", preset=prof.key, profile=prof.to_dict())

        def work(cb):
            opts = RenderOptions(
                profile=prof, start=start,
                duration=float(duration) if duration else None,
                analysis=bool(payload.get("analysis", True)),
                quick_analysis=True,
                verify_output=bool(payload.get("verify", True)),
                preview_fades=bool(payload.get("preview_fades", False)),
                mono_upmix=bool(payload.get("mono_upmix", True)))
            res = render(src, dst, opts, progress=cb)
            out = res.to_dict(heavy=True)
            if res.ok and payload.get("report"):
                # The UI sends report: true, meaning "keep one"; a string is a path.
                # str(True) used to become a file literally named "True" in the CWD.
                rp = payload["report"]
                try:
                    if not isinstance(rp, str) or not rp.strip():
                        rp = os.path.join(str(home()), "reports",
                                          "%s-%d.json" % (os.path.splitext(os.path.basename(res.dst))[0],
                                                          int(time.time() * 1000) % 10 ** 9))
                    else:
                        rp = str(allowed(rp))
                    os.makedirs(os.path.dirname(rp) or ".", exist_ok=True)
                    out["report_path"] = save_report(res, rp)
                except (OSError, HTTPException) as exc:
                    out["report_error"] = str(getattr(exc, "detail", exc))[:200]
            if not res.ok:
                raise RuntimeError(res.error or "render failed")
            try:
                out["size_bytes"] = os.path.getsize(res.dst) if os.path.isfile(res.dst) else 0
                out["size_human"] = human_size(out["size_bytes"])
            except OSError:
                pass
            return out

        _start(jid, work)
        return {"job": jid}

    @app.post("/api/preview")
    def post_preview(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
        src = allowed(str(payload.get("src") or ""))
        if not os.path.isfile(src):
            raise HTTPException(status_code=404, detail="no such file: %s" % src)
        prof = profile_from(payload)
        out_dir = str(payload.get("out_dir") or os.path.join(tempdir(), "preview"))
        os.makedirs(out_dir, exist_ok=True)
        start = float(payload.get("start") or 20.0)
        seconds = float(payload.get("seconds") or 20.0)
        jid = _new_job("preview", src=src, preset=prof.key)

        def work(cb):
            res = render_preview(src, out_dir, profile=prof, start=start, seconds=seconds,
                                 progress=cb, options=RenderOptions(
                                     mono_upmix=bool(payload.get("mono_upmix", True))))
            if not res.get("ok"):
                raise RuntimeError(res.get("error") or "preview failed")
            return res

        _start(jid, work)
        return {"job": jid}

    @app.get("/api/job/{jid}")
    def job(jid: str) -> Dict[str, Any]:
        with _JOBS_LOCK:
            j = JOBS.get(jid)
            if not j:
                raise HTTPException(status_code=404, detail="unknown job")
            out = {k: v for k, v in j.items() if k != "trace"}
            if j.get("state") == "error":
                out["trace"] = j.get("trace", "")
            return json.loads(json.dumps(out, default=str))

    @app.get("/api/jobs")
    def jobs() -> Dict[str, Any]:
        with _JOBS_LOCK:
            items = [{k: v for k, v in j.items() if k in
                      ("id", "kind", "state", "progress", "stage", "message", "src", "created")}
                     for j in JOBS.values()]
        return {"jobs": sorted(items, key=lambda x: -x.get("created", 0))}

    # --------------------------------------------------------------------- ai
    @app.get("/api/ai/doctor")
    def ai_doctor() -> Dict[str, Any]:
        from ..ai import doctor

        return {"text": doctor(as_json=False),
                "json": json.loads(doctor(as_json=True))}

    @app.post("/api/ai/benchmark")
    def ai_benchmark(payload: Dict[str, Any] = Body(default={})) -> Dict[str, Any]:
        from ..ai import benchmark

        jid = _new_job("ai-benchmark")

        def work(cb):
            cb(0.1, "benchmark", "separating a short slice")
            res = benchmark(seconds=float(payload.get("seconds") or 10.0),
                            src=payload.get("src"), device=str(payload.get("device") or "cpu"),
                            model=str(payload.get("model") or "htdemucs"))
            cb(1.0, "done", "measured")
            return res

        _start(jid, work)
        return {"job": jid}

    return app


app = create_app()
