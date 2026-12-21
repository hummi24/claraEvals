import os
import re
import sys
from collections.abc import Mapping
from copy import copy

import phoenix.otel
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, SpanProcessor
from opentelemetry.trace import Link, Status
from phoenix.otel import BatchSpanProcessor, HTTPSpanExporter, TracerProvider

DEFAULT_ENDPOINT = "http://localhost:6006"
DEFAULT_PROJECT = "un-policies-error-analysis"

_EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_NATIONAL_ID_PATTERN = re.compile(r"(?<!\d)[23]\d{10}(?!\d)")
_INTERNATIONAL_PHONE_PATTERN = re.compile(
    r"(?<![\w+])(?:\+|00)\d{1,3}[\s-]?(?:\d[\s-]?){6,12}\d(?!\d)"
)
_QATAR_PHONE_PATTERN = re.compile(r"(?<!\d)[34567]\d{3}[\s-]?\d{4}(?!\d)")

REDACTION_TEST_CASES = {
    "redaction.email": ("Contact analyst@example.org", "Contact [REDACTED_EMAIL]"),
    "redaction.card": ("Card 4111 1111 1111 1111", "Card [REDACTED_CARD]"),
    "redaction.national_id": ("QID 28912345678", "QID [REDACTED_NATIONAL_ID]"),
    "redaction.international_phone": ("Call +974 5512 3456", "Call [REDACTED_PHONE]"),
    "redaction.qatar_phone": ("Call 5512-3456", "Call [REDACTED_PHONE]"),
}

REDACTION_NEGATIVE_EXAMPLES = (
    "ST/SGB/2018/1",
    "staff rule 6.2 (b)",
    "USD 35,000",
    "2026-12-21",
    "resolution 59/268",
    "195 working days",
    "A/RES/76/235",
)


def _luhn_valid(number: str) -> bool:
    digits = [int(digit) for digit in number if digit.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact(text: str) -> str:
    text = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)

    def redact_card(match: re.Match) -> str:
        if _luhn_valid(match.group(0)):
            return "[REDACTED_CARD]"
        return match.group(0)

    text = _CARD_PATTERN.sub(redact_card, text)
    text = _NATIONAL_ID_PATTERN.sub("[REDACTED_NATIONAL_ID]", text)
    text = _INTERNATIONAL_PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
    text = _QATAR_PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
    return text


def _redact_value(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, Mapping):
        return {key: _redact_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


class RedactingSpanProcessor(SpanProcessor):
    def __init__(self, inner_processor: SpanProcessor) -> None:
        self.inner_processor = inner_processor

    def on_start(self, span, parent_context=None) -> None:
        self.inner_processor.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        redacted_span = copy(span)
        redacted_span._attributes = _redact_value(span.attributes)
        redacted_span._events = tuple(
            Event(
                event.name,
                attributes=_redact_value(event.attributes),
                timestamp=event.timestamp,
            )
            for event in span.events
        )
        redacted_span._links = tuple(
            Link(link.context, attributes=_redact_value(link.attributes))
            for link in span.links
        )
        status = span.status
        redacted_span._status = Status(
            status.status_code,
            redact(status.description) if status.description else None,
        )
        resource = span.resource
        redacted_span._resource = Resource(
            attributes=_redact_value(resource.attributes),
            schema_url=getattr(resource, "schema_url", None),
        )
        self.inner_processor.on_end(redacted_span)

    def shutdown(self) -> None:
        self.inner_processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.inner_processor.force_flush(timeout_millis)


def _disable_non_langchain_instrumentors() -> None:
    from importlib.metadata import entry_points

    for entry_point in entry_points(group="openinference_instrumentor"):
        if entry_point.name == "langchain":
            continue
        instrumentor = entry_point.load()()
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


def setup_tracing(
    project_name: str = DEFAULT_PROJECT,
    endpoint: str = DEFAULT_ENDPOINT,
) -> TracerProvider:
    hidden_variables = sorted(
        name
        for name, value in os.environ.items()
        if name.startswith("OPENINFERENCE_HIDE_") and value.strip().lower() == "true"
    )
    if hidden_variables:
        raise RuntimeError(
            "OPENINFERENCE_HIDE_* variables must not be true: "
            + ", ".join(hidden_variables)
        )

    tracer_provider = phoenix.otel.register(
        project_name=project_name,
        endpoint=endpoint,
        auto_instrument=True,
        verbose=False,
    )
    _disable_non_langchain_instrumentors()

    redacting_processor = RedactingSpanProcessor(
        BatchSpanProcessor(
            span_exporter=HTTPSpanExporter(
                endpoint=f"{endpoint.rstrip('/')}/v1/traces"
            )
        )
    )
    tracer_provider.add_span_processor(
        redacting_processor,
        replace_default_processor=True,
    )
    processors = tuple(tracer_provider._active_span_processor._span_processors)
    if processors != (redacting_processor,):
        raise RuntimeError("Expected the redacting processor to be the sole span processor")
    return tracer_provider


def self_test_redaction() -> None:
    for original, expected in REDACTION_TEST_CASES.values():
        assert redact(original) == expected, (original, redact(original), expected)
    for original in REDACTION_NEGATIVE_EXAMPLES:
        assert redact(original) == original, (original, redact(original))


if __name__ == "__main__":
    if sys.argv[1:] != ["--self-test"]:
        raise SystemExit("Usage: python EVALS/tracing.py --self-test")
    self_test_redaction()
    print("redaction self-test passed")
