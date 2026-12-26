import logging

from pydantic import ValidationError


logger = logging.getLogger("uvicorn.error")
SAFE_FIELDS = frozenset({
    "reply", "distress", "level", "evidence", "text", "communication", "quote",
    "signal", "consent_status", "emotional_state", "local_recovery", "student_safety",
})


def failure(stage, category, *, model=None, status=None, elapsed_ms=None, error=None,
            provider_type="-", provider_code="-", provider_param="-", rule="-", field="-"):
    kind = type(error).__name__ if error is not None else "-"
    if isinstance(error, ValidationError):
        items = error.errors(include_input=False, include_context=False, include_url=False)
        kind = ",".join(sorted({item["type"] for item in items}))
        constraints = set()
        for item in items:
            parts = [part if isinstance(part, str) and part in SAFE_FIELDS else "*"
                     for part in item["loc"]]
            path = ".".join(parts) if parts else field
            constraints.add(f"{path}:{item['type']}")
        field = ",".join(sorted(constraints)[:8])
    logger.warning(
        "caresim stage=%s category=%s status=%s model=%s latency_ms=%s validation_type=%s "
        "rule=%s provider_type=%s provider_code=%s provider_param=%s field=%s",
        stage, category, status, model, elapsed_ms, kind, rule, provider_type, provider_code, provider_param, field,
    )
