import argparse
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from src.api.context import Context, load_context
from src.api.routes_api import router

log = logging.getLogger(__name__)


def create_app(ctx: Context | None = None) -> FastAPI:
    """FastAPI 앱을 만든다. ctx가 없으면 설정 파일에서 읽는다."""
    ctx = ctx or load_context()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        started = ctx.mode == "live" and ctx.collector is not None and ctx.collector.start()
        log.info("mode=%s collector=%s", ctx.mode, "on" if started else "off")
        try:
            yield
        finally:
            if ctx.collector is not None:
                ctx.collector.stop()

    app = FastAPI(title="EMS 8분 도착 위험 비교(연구용)", lifespan=lifespan)
    app.state.ctx = ctx
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ctx.sys_cfg["cors_origins"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    static_dir = Path(ctx.sys_cfg["static_dir"])
    if static_dir.exists():
        app.mount("/app", StaticFiles(directory=static_dir, html=True), name="app")
        app.add_api_route("/", lambda: RedirectResponse("/app/"), include_in_schema=False)
    else:
        log.warning("static_dir 없음: %s", static_dir)
    return app


def _default_app() -> FastAPI:
    """uvicorn src.api.main:app 용 기본 앱."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return create_app()


def __getattr__(name: str) -> FastAPI:
    """모듈 속성 app을 처음 접근할 때 만든다(임포트만으로 데이터를 읽지 않기 위해)."""
    if name == "app":
        app = _default_app()
        globals()["app"] = app
        return app
    raise AttributeError(name)


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser(description="EMS API 서버")
    ap.add_argument("--mode", choices=["replay", "live"], help="system.yaml mode 덮어쓰기")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.mode:
        os.environ["EMS_MODE"] = a.mode
    uvicorn.run("src.api.main:app", host=a.host, port=a.port)
