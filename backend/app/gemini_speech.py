from base64 import b64decode
from collections import deque
from time import monotonic

import httpx

from .diagnostics import failure
from .groq import ProviderError, Settings
from .usage import UsageLedger


MODEL = "gemini-3.8-flash-lite-tts"
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


class GeminiSpeech:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.calls: deque[float] = deque()
        self.cooldown = 0.0

    async def speak(self, text: str, usage: UsageLedger) -> bytes | None:
        now = monotonic()
        while self.calls and now - self.calls[0] >= 60:
            self.calls.popleft()
        if now < self.cooldown or len(self.calls) >= 3:
            raise ProviderError("rate_limited")
        self.calls.append(now)
        status = None
        with usage.attempt("tts", MODEL, characters=len(text)):
            try:
                response = await self.client.post(URL, timeout=8, headers={
                    "x-goog-api-key": self.settings.gemini_key,
                }, json={
                    "model": MODEL,
                    "store": False,
                    "input": [{"type": "user_input", "content": [{
                        "type": "text", "text": text,
                        "annotations": [{"type": "speech_metadata", "style":
                            "Speak as Margaret, a fictional 82-year-old woman. Use a warm, mature, gentle voice, "
                            "a slightly slower conversational pace, natural pauses, and subtle expression. "
                            "Keep the voice steady without exaggerated frailty."}],
                    }]}],
                    "response_format": {"type": "audio", "mime_type": "audio/wav"},
                    "generation_config": {"speech_config": [{"voice": self.settings.gemini_voice}]},
                })
                status = response.status_code
                if status == 429:
                    delay = response.headers.get("Retry-After", "")
                    self.cooldown = monotonic() + (min(300, max(1, int(delay))) if delay.isdigit() and len(delay) < 8 else 60)
                    raise ProviderError("rate_limited")
                if not response.is_success:
                    raise ProviderError("unavailable")
                body = response.json()
                outputs = [
                    block["data"] for step in body["steps"] if step.get("type") == "model_output"
                    for block in step["content"] if block.get("type") == "audio"
                ]
                if len(outputs) != 1 or len(outputs[0]) > 5_333_336:
                    raise ValueError()
                audio = b64decode(outputs[0], validate=True)
                if not (44 < len(audio) <= 4_000_000 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"):
                    raise ValueError()
                return audio
            except ProviderError as error:
                failure("tts", error.code, model=MODEL, status=status, elapsed_ms=round((monotonic() - now) * 1000))
                raise
            except (httpx.RequestError, ValueError, TypeError, KeyError, AttributeError) as error:
                failure("tts", "gemini_response", model=MODEL, status=status, elapsed_ms=round((monotonic() - now) * 1000), error=error)
                raise ProviderError("unavailable") from None
