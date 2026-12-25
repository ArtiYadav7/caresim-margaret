from uuid import UUID

from fastapi import APIRouter, UploadFile
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .groq import ProviderError
from .schemas import EndResponse, StartResponse, SupportResponse, TurnRequest, TurnResponse
from .sessions import SessionError, SessionService
from .speech import (
    MAX_AUDIO_BYTES, AudioError, SpeechRequest, Transcription, validate_recording,
)
from .usage import UsageSummary


class SessionRequestLimits:
    """Bound JSON and audio bodies before multipart parsing."""

    def __init__(self, app: ASGIApp):
        self.app = app
        self.active_uploads = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api/sessions"):
            await self.app(scope, receive, send)
            return

        async def no_store(message: Message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), (b"cache-control", b"no-store")]
            await send(message)

        if scope["method"] != "POST":
            await self.app(scope, receive, no_store)
            return
        upload = scope["path"].rstrip("/").endswith("/transcriptions")
        if upload and self.active_uploads >= 8:
            response = JSONResponse(
                {"detail": {"code": "upload_capacity", "message": "The recorder is busy. Try again shortly."}},
                status_code=503,
            )
            await response(scope, receive, no_store)
            return
        self.active_uploads += int(upload)
        try:
            limit = MAX_AUDIO_BYTES + 4096 if upload else 16_384
            await self._bounded(scope, receive, no_store, limit)
        finally:
            self.active_uploads -= int(upload)

    async def _bounded(self, scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > limit:
                response = JSONResponse(
                    {"detail": {"code": "body_too_large", "message": "The request is too large."}},
                    status_code=413,
                )
                await response(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        replayed = False

        async def bounded_body() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            payload = bytes(body)
            body.clear()
            return {"type": "http.request", "body": payload}

        await self.app(scope, bounded_body, send)


def session_router(service: SessionService) -> APIRouter:
    router = APIRouter(prefix="/api/sessions", tags=["simulation"])

    @router.post("", status_code=201)
    async def start() -> StartResponse:
        return service.start()

    @router.post("/{session_id}/turns")
    async def turn(session_id: UUID, request: TurnRequest) -> TurnResponse:
        return await service.turn(session_id, request)

    @router.post("/{session_id}/end")
    async def end(session_id: UUID) -> EndResponse:
        return service.end(session_id)

    @router.post("/{session_id}/reset", status_code=201)
    async def reset(session_id: UUID) -> StartResponse:
        return service.reset(session_id)

    @router.post("/{session_id}/support")
    async def support(session_id: UUID) -> SupportResponse:
        return service.support(session_id)

    @router.post("/{session_id}/transcriptions")
    async def transcribe(session_id: UUID, file: UploadFile) -> Transcription | SupportResponse:
        try:
            recording = validate_recording(await file.read(MAX_AUDIO_BYTES + 1), file.content_type)
        except AudioError as error:
            raise SessionError(error.status, "invalid_audio", str(error)) from None
        finally:
            await file.close()
        try:
            return await service.transcribe(session_id, recording)
        except ProviderError as error:
            limited = error.code in {"rate_limited", "voice_limit"}
            message = "Transcription quota reached. You can type your reply." if limited else (
                "Transcription is unavailable. Try again or type your reply."
            )
            raise SessionError(429 if limited else 503, error.code, message, error.retry_after) from None

    @router.post(
        "/{session_id}/speech", response_class=Response,
        responses={200: {"content": {"audio/wav": {}}}, 204: {"description": "Use local browser speech"}},
    )
    async def speech(session_id: UUID, request: SpeechRequest) -> Response:
        try:
            audio, source = await service.speak(session_id, request.turn_id)
        except ProviderError as error:
            return Response(status_code=204, headers={
                "X-CareSim-Speech": error.code, "X-CareSim-Voice-Source": "browser",
            })
        if audio is None:
            return Response(status_code=204, headers={"X-CareSim-Speech": "browser", "X-CareSim-Voice-Source": "browser"})
        return Response(audio, media_type="audio/wav", headers={"X-CareSim-Voice-Source": source})

    @router.get("/{session_id}/usage")
    async def usage(session_id: UUID) -> UsageSummary:
        return service.usage(session_id)

    return router
