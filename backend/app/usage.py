from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .schemas import Schema


Mode = Literal["mock", "groq"]
Component = Literal["llm", "stt", "tts"]
LLM_RATES = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
}
STT_USD_PER_HOUR = {"whisper-large-v3-turbo": 0.04, "whisper-large-v3": 0.111}
TTS_USD_PER_MILLION_CHARS = 22


class UsageEntry(Schema):
    component: Component
    model: str
    requests: int
    errors: int
    total_latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    usage_reports: int
    submitted_audio_seconds: float | None
    submitted_characters: int | None


class UsageSummary(Schema):
    mode: Mode
    providers: tuple[UsageEntry, ...]
    free_tier_usd_within_quota: float = 0
    actual_billed_usd: float | None
    estimated_paid_usd: float | None
    paid_estimate_partial: bool


@dataclass
class Counters:
    requests: int = 0
    errors: int = 0
    latency: float = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_reports: int = 0
    audio_seconds: float = 0
    characters: int = 0
    estimated_cost: float = 0
    priced_requests: int = 0


@dataclass
class Call:
    input_tokens: int | None = None
    output_tokens: int | None = None

    def read_tokens(self, data: object) -> None:
        if not isinstance(data, dict):
            return
        for name, key in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            value = data.get(key)
            if type(value) is int and value >= 0:
                setattr(self, name, value)


class UsageLedger:
    def __init__(self):
        self.counters: dict[tuple[Component, str], Counters] = {}

    def requests(self, component: Component) -> int:
        return sum(count.requests for (kind, _), count in self.counters.items() if kind == component)

    @contextmanager
    def attempt(
        self, component: Component, model: str, *, seconds: float = 0, characters: int = 0,
    ):
        count = self.counters.setdefault((component, model), Counters())
        count.requests += 1
        count.audio_seconds += seconds
        count.characters += characters
        call = Call()
        start = perf_counter()
        successful = False
        try:
            yield call
            successful = True
        finally:
            count.latency += (perf_counter() - start) * 1000
            count.errors += int(not successful)
            if call.input_tokens is not None:
                count.input_tokens = (count.input_tokens or 0) + call.input_tokens
            if call.output_tokens is not None:
                count.output_tokens = (count.output_tokens or 0) + call.output_tokens
            if call.input_tokens is not None or call.output_tokens is not None:
                count.usage_reports += 1
            if component == "llm" and call.input_tokens is not None and call.output_tokens is not None:
                input_rate, output_rate = LLM_RATES[model]
                count.estimated_cost += (call.input_tokens * input_rate + call.output_tokens * output_rate) / 1e6
                count.priced_requests += 1
            elif component == "stt" and successful and model in STT_USD_PER_HOUR:
                count.estimated_cost += max(seconds, 10) * STT_USD_PER_HOUR[model] / 3600
                count.priced_requests += 1
            elif component == "tts" and successful and model == "canopylabs/orpheus-v1-english":
                count.estimated_cost += characters * TTS_USD_PER_MILLION_CHARS / 1e6
                count.priced_requests += 1

    def summary(self, mode: Mode) -> UsageSummary:
        entries = tuple(
            UsageEntry(
                component=kind, model=model, requests=count.requests, errors=count.errors,
                total_latency_ms=round(count.latency), input_tokens=count.input_tokens,
                output_tokens=count.output_tokens, usage_reports=count.usage_reports,
                submitted_audio_seconds=round(count.audio_seconds, 3) if kind == "stt" else None,
                submitted_characters=count.characters if kind == "tts" else None,
            )
            for (kind, model), count in self.counters.items()
        )
        priced = sum(count.priced_requests for count in self.counters.values())
        total = sum(count.requests for count in self.counters.values())
        return UsageSummary(
            mode=mode, providers=entries, actual_billed_usd=None if total else 0,
            estimated_paid_usd=round(sum(count.estimated_cost for count in self.counters.values()), 8)
            if priced or not total else None,
            paid_estimate_partial=priced < total,
        )
