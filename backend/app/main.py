import asyncio
import os
from contextlib import asynccontextmanager, suppress
from typing import Literal

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .api import SessionRequestLimits, session_router
from .groq import GroqProvider, Settings
from .gemini_speech import GeminiSpeech
from .providers import select_provider
from .sessions import SessionError, SessionService
from .speech import MockSpeechProvider


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class AppConfig(BaseModel):
    simulation_mode: Literal["mock", "groq"]
    tts_provider: Literal["groq", "gemini", "browser"] | None = None


def create_app(
    service: SessionService | None = None,
    *,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    client = None
    if service is None:
        settings = settings or Settings.from_environment(os.environ)
        groq = None
        if settings.mode == "groq":
            client = httpx.AsyncClient(
                transport=transport, trust_env=False, follow_redirects=False,
                limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
            )
            groq = GroqProvider(settings, client)
        synthesizer = None
        if settings.mode == "groq":
            if settings.tts_provider == "gemini":
                assert client is not None
                synthesizer = GeminiSpeech(settings, client).speak
            elif settings.tts_provider == "browser":
                synthesizer = MockSpeechProvider().speak
        source = settings.tts_provider if settings.mode == "groq" else "browser"
        service = SessionService(
            select_provider(settings.mode, groq), speech=groq, synthesizer=synthesizer,
            mode=settings.mode, speech_source=source,
        )

    async def expire_sessions() -> None:
        while True:
            await asyncio.sleep(service.limits.sweep_interval)
            service.sweep()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        sweeper = asyncio.create_task(expire_sessions())
        try:
            yield
        finally:
            sweeper.cancel()
            with suppress(asyncio.CancelledError):
                await sweeper
            service.clear()
            if client is not None:
                await client.aclose()

    app = FastAPI(title="CareSim — Margaret", lifespan=lifespan)
    app.add_middleware(SessionRequestLimits)
    app.include_router(session_router(service))

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/api/config", response_model=AppConfig)
    async def config() -> JSONResponse:
        config = {"simulation_mode": service.mode}
        if settings and settings.mode == "groq" and settings.tts_provider != "groq":
            config["tts_provider"] = settings.tts_provider
        return JSONResponse(config, headers={"Cache-Control": "no-store"})

    @app.exception_handler(SessionError)
    async def session_error(_: Request, error: SessionError) -> JSONResponse:
        return JSONResponse(
            {"detail": {"code": error.code, "message": str(error)}},
            status_code=error.status,
            headers={"Retry-After": str(error.retry_after)} if error.retry_after is not None else None,
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"detail": [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]},
            status_code=422,
        )

    return app


app = create_app()
