from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from face_alg.config import settings
from face_alg.service import build_state
from face_alg.service.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.core = build_state()
    yield
    await app.state.core.pipeline.shutdown()
    app.state.core.publisher.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(router)
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")
