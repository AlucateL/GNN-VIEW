"""
Error responses: redaction of filesystem paths and the two application-wide handlers.
"""

from __future__ import annotations

import logging
import re
import traceback

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from core import settings

logger = logging.getLogger(__name__)

# Unhandled exceptions otherwise return a bare "Internal Server Error" with no body, and
# because a 500 escapes before CORSMiddleware can attach its headers, the browser reports it
# as an origin failure -- so the actual fault is invisible from both the client and the
# console, and only reachable through kubectl on a pod whose logs the health probes flood.
#
# Return the exception type and message instead. The traceback stays server-side unless
# DEBUG_ERRORS is set, so the response is useful without publishing internals by default.
# Absolute paths leak the identity of whoever built an artefact, and TorchScript is the
# reason this is not hypothetical: it records the source paths of the machine that traced a
# model and replays them in every traceback, so an ocean-model error carries the exporter's
# home directory into the response body -- on a site with no authentication, during
# double-blind review. Redact rather than drop the message: "CUDA out of memory. Tried to
# allocate 2.16 GiB" is what diagnoses anything; the paths never helped.
# Greedy to the LAST slash, so only the directory goes: ".../interaction_net.py(320): message"
# keeps the file, the line and the frame, which is what actually locates a fault. Covers the
# roots that carry an identity -- /Users and /home (developer machines), /scratch (the HPC
# project path baked into the checkpoint) and /builds (the CI checkout).
_PATH_RE = re.compile(r"""/(?:Users|home|scratch|builds)/[^\s"']*/""")


def _redact(text: str) -> str:
    """Strip directory prefixes from absolute paths, keeping basename and line number."""
    return _PATH_RE.sub(".../", text)


# HTTPException is handled by FastAPI's own handler, not the Exception one below, so the
# ~12 call sites that do `detail=str(e)` would return an exception message unredacted --
# including _get_or_load_model, where `e` is a TorchScript error carrying export paths.
# Wrapping the default handler covers every one of them without touching the call sites.
async def redacting_http_exception_handler(request: Request, exc: StarletteHTTPException):
    if isinstance(exc.detail, str):
        exc = StarletteHTTPException(
            status_code=exc.status_code,
            detail=_redact(exc.detail),
            headers=getattr(exc, "headers", None),
        )
    return await http_exception_handler(request, exc)


async def unhandled_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error("Unhandled %s on %s %s\n%s", type(exc).__name__, request.method, request.url.path, tb)
    body = {
        "detail": "Internal Server Error",
        "error": _redact(f"{type(exc).__name__}: {exc}"),
        "path": request.url.path,
    }
    if settings.debug_errors():
        body["traceback"] = [_redact(l) for l in tb.splitlines()[-40:]]
    # CORSMiddleware never sees a response raised this deep, so set the header here or the
    # browser hides the payload we just went to the trouble of producing.
    origin = request.headers.get("origin")
    headers = {"Access-Control-Allow-Origin": origin} if origin else {}
    return JSONResponse(status_code=500, content=body, headers=headers)


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, redacting_http_exception_handler)
    app.add_exception_handler(Exception, unhandled_exception_handler)
