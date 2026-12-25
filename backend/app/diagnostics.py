import logging

from pydantic import ValidationError


logger = logging.getLogger("uvicorn.error")


def failure(stage, category, *, model=None, status=None, elapsed_ms=None, error=None,
            provider_type="-", provider_code="-", provider_param="-", rule="-"):
    kind = type(error).__name__ if error is not None else "-"
    if isinstance(error, ValidationError):
        kind = ",".join(sorted({
            item["type"]
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        }))
    logger.warning(
        "caresim stage=%s category=%s status=%s model=%s latency_ms=%s validation_type=%s "
        "rule=%s provider_type=%s provider_code=%s provider_param=%s",
        stage, category, status, model, elapsed_ms, kind, rule, provider_type, provider_code, provider_param,
    )
