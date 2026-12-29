"""CareTrace AI FastAPI entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.platform_routes import platform_router
from app.api.rag_routes import rag_router
from app.api.routes import router
from app.core.config import get_settings
from app.core.logging_utils import configure_logging
from app.database.migrate import run_migrations
from app.database.session import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    configure_logging("DEBUG" if settings.debug else "INFO")
    settings.ensure_directories()
    init_db()
    run_migrations()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="CareTrace AI API",
        description=(
            "Healthcare Document Intelligence & Retrieval Evaluation Platform. "
            "Educational research prototype for retrieval evaluation — not clinically validated "
            "and must not be used for medical diagnoses or treatment recommendations."
        ),
        version="0.6.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    app.include_router(rag_router)
    app.include_router(platform_router)
    return app


app = create_app()
