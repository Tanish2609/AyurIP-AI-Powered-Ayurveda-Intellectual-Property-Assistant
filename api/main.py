"""FastAPI application entry point."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from config import settings
from storage.db import init_db

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_data_dirs()
    init_db()
    logger.info("AYURIP API started (environment=%s)", settings.environment)
    yield
    logger.info("AYURIP API stopped")


app = FastAPI(
    title="AYURIP",
    description="Multi-agent Ayurveda, traditional knowledge and IP knowledge assistant",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list or ["http://localhost:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Log the full trace server-side but never leak internals to the client.
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please consult the server logs."},
    )


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the browser client from the same origin as the API."""
    return FileResponse(STATIC_DIR / "index.html")
