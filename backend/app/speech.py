import io
import sys
import wave
from array import array
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from .schemas import Schema, StudentText
from .usage import UsageLedger


SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 20
MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * MAX_AUDIO_SECONDS + 1024
MAX_SPEECH_CHARACTERS = 200


class AudioError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Recording:
    data: bytes
    seconds: float


def validate_recording(data: bytes, content_type: str | None) -> Recording:
    if content_type not in {"audio/wav", "audio/x-wav", "audio/wave"}:
        raise AudioError(415, "Send a WAV recording or type your reply.")
    if len(data) > MAX_AUDIO_BYTES:
        raise AudioError(413, "The recording is too large. Try a shorter reply.")
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise AudioError(415, "A 16 kHz mono PCM recording is required.")
            frames = audio.getnframes()
            if frames > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                raise AudioError(422, "Recordings can be at most 20 seconds.")
            samples = audio.readframes(frames)
    except (EOFError, wave.Error, OverflowError):
        raise AudioError(422, "The recording is empty or unreadable.") from None
    if frames < SAMPLE_RATE // 100 or len(samples) != frames * 2 or not any(samples):
        raise AudioError(422, "No audio was captured. Record again or type your reply.")
    pcm = array("h", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    if sum(sample * sample for sample in pcm) < frames * 144:
        raise AudioError(422, "The recording was too quiet. Move closer to the microphone or type your reply.")
    return Recording(data, frames / SAMPLE_RATE)


class Transcription(Schema):
    text: StudentText
    audio_seconds: float


class SpeechRequest(Schema):
    turn_id: UUID | None = None


class SpeechProvider(Protocol):
    async def transcribe(self, recording: Recording, usage: UsageLedger) -> str: ...

    async def speak(self, text: str, usage: UsageLedger) -> bytes | None: ...


class MockSpeechProvider:
    async def transcribe(self, recording: Recording, usage: UsageLedger) -> str:
        return "Take your time, Margaret. It’s your choice."

    async def speak(self, text: str, usage: UsageLedger) -> None:
        return None
