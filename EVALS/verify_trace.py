import argparse
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import format_trace_id
from phoenix.client import Client

from EVALS.tracing import (
    DEFAULT_ENDPOINT,
    DEFAULT_PROJECT,
    REDACTION_NEGATIVE_EXAMPLES,
    REDACTION_TEST_CASES,
    redact,
    self_test_redaction,
    setup_tracing,
)

_REQUIRED_METADATA = {
    "question_id",
    "run_id",
    "dataset_name",
    "prompt_version",
    "model_name",
    "git_commit",
    "environment",
    "topic",
    "persona",
}
_NODE_NAMES = (
    "query_planner",
    "retriever",
    "retrieval_grader",
    "answer_generator",
    "policy_dependency_mapper",
    "citation_formatter",
)
_SYSTEM_PROMPT_MARKERS = (
    "You are a search query planner",
    "You are grading whether retrieved policy document excerpts",
    "You are a helpful assistant answering questions about UN policies",
)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    return parser.parse_args()


def _normalize_id(value) -> str:
    return str(value or "").lower().removeprefix("0x").replace("-", "")


def _span_id(span) -> str:
    return _normalize_id((span.get("context") or {}).get("span_id") or span.get("id"))


def _trace_id(span) -> str:
    return _normalize_id((span.get("context") or {}).get("trace_id"))


def _attributes(span) -> dict:
    return dict(span.get("attributes") or {})


def _span_kind(span) -> str:
    return str(
        span.get("span_kind")
        or _attributes(span).get(SpanAttributes.OPENINFERENCE_SPAN_KIND)
        or ""
    ).upper()


def _span_label(span) -> str:
    attributes = _attributes(span)
    return str(
        attributes.get(SpanAttributes.GRAPH_NODE_NAME)
        or span.get("name")
        or ""
    )


def _is_descendant(span, root_id: str, spans_by_id: dict) -> bool:
    parent_id = _normalize_id(span.get("parent_id"))
    visited = set()
    while parent_id and parent_id not in visited:
        if parent_id == root_id:
            return True
        visited.add(parent_id)
        parent = spans_by_id.get(parent_id)
        if parent is None:
            return False
        parent_id = _normalize_id(parent.get("parent_id"))
    return False


def _json_mapping(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _tags(value) -> set[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {value}
    if isinstance(value, (list, tuple)):
        return {str(item) for item in value}
    return set()


def _metadata_and_tags_present(span, run_id: str) -> bool:
    attributes = _attributes(span)
    metadata = _json_mapping(attributes.get(SpanAttributes.METADATA))
    if not metadata:
        prefix = f"{SpanAttributes.METADATA}."
        metadata = {
            key[len(prefix):]: value
            for key, value in attributes.items()
            if key.startswith(prefix)
        }
    tags = _tags(attributes.get(SpanAttributes.TAG_TAGS))
    return (
        _REQUIRED_METADATA.issubset(metadata)
        and metadata.get("run_id") == run_id
        and {"error-analysis", run_id}.issubset(tags)
    )


def _matches_label(span, expected: str) -> bool:
    return expected in _span_label(span).lower().replace("-", "_")


def _span_context_id(span) -> str:
    return _normalize_id((span.get("context") or {}).get("span_id"))


def _load_results(run_id: str) -> list[dict]:
    results_path = PROJECT_ROOT / "EVALS" / "results" / f"{run_id}.jsonl"
    with results_path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _add_redaction_test_span(tracer_provider, client, project: str) -> tuple[dict, bool]:
    tracer = trace.get_tracer(__name__)
    event_text = " | ".join(value for value, _expected in REDACTION_TEST_CASES.values())
    expected_event_text = redact(event_text)
    negative_attributes = {
        f"redaction.negative.{index}": value
        for index, value in enumerate(REDACTION_NEGATIVE_EXAMPLES)
    }
    test_trace_id = ""
    with tracer.start_as_current_span("redaction_test") as span:
        span.set_attribute(
            SpanAttributes.OPENINFERENCE_SPAN_KIND,
            OpenInferenceSpanKindValues.CHAIN.value,
        )
        for key, (value, _expected) in REDACTION_TEST_CASES.items():
            span.set_attribute(key, value)
        for key, value in negative_attributes.items():
            span.set_attribute(key, value)
        span.add_event("redaction_test_event", {"message": event_text})
        test_trace_id = format_trace_id(span.get_span_context().trace_id)

    flushed = tracer_provider.force_flush()
    test_spans = []
    for _ in range(10):
        test_spans = client.spans.get_spans(
            project_identifier=project,
            trace_ids=[test_trace_id],
            limit=20,
        )
        if test_spans:
            break
        time.sleep(0.2)
    test_span = next(
        (span for span in test_spans if span.get("name") == "redaction_test"),
        None,
    )
    if test_span is None:
        return {}, False

    attributes = _attributes(test_span)
    positive_checks = all(
        attributes.get(key) == expected
        for key, (_value, expected) in REDACTION_TEST_CASES.items()
    )
    negative_checks = all(
        attributes.get(key) == value
        for key, value in negative_attributes.items()
    )
    events = test_span.get("events") or []
    event = next(
        (item for item in events if item.get("name") == "redaction_test_event"),
        None,
    )
    event_attributes = dict(event.get("attributes") or {}) if event else {}
    event_check = event_attributes.get("message") == expected_event_text
    return test_span, bool(flushed and positive_checks and negative_checks and event_check)


def _verify_main_trace(results: list[dict], spans: list[dict], run_id: str) -> tuple[list[str], bool]:
    checks = []
    passed = True
    span_sets = {}
    roots = {}
    for result in results:
        trace_id = _normalize_id(result.get("trace_id"))
        trace_spans = [span for span in spans if _trace_id(span) == trace_id]
        span_sets[trace_id] = trace_spans
        roots[trace_id] = [
            span
            for span in trace_spans
            if span.get("name") == "question" and not span.get("parent_id")
        ]

    root_ok = bool(results) and all(
        len(roots.get(_normalize_id(result.get("trace_id")), [])) == 1
        and _attributes(roots[_normalize_id(result.get("trace_id"))][0]).get(
            SpanAttributes.INPUT_VALUE
        )
        and _attributes(roots[_normalize_id(result.get("trace_id"))][0]).get(
            SpanAttributes.OUTPUT_VALUE
        )
        for result in results
    )
    root_evidence = f'{len(results)} question trace(s); each has non-empty input.value/output.value' if root_ok else "question root or input/output value missing"
    checks.append(f"[{'PASS' if root_ok else 'FAIL'}] root \"question\" span: {root_evidence}")
    passed &= bool(root_ok)

    descendants = []
    for trace_id, trace_spans in span_sets.items():
        trace_roots = roots.get(trace_id, [])
        if not trace_roots:
            continue
        root_id = _span_id(trace_roots[0]) or _span_context_id(trace_roots[0])
        by_id = {
            _span_id(span) or _span_context_id(span): span
            for span in trace_spans
            if _span_id(span) or _span_context_id(span)
        }
        descendants.extend(
            span
            for span in trace_spans
            if span is not trace_roots[0]
            and _is_descendant(span, root_id, by_id)
        )

    chain_spans = [span for span in descendants if _span_kind(span) == "CHAIN"]
    graph_runs = [
        span
        for span in chain_spans
        if "graph" in _span_label(span).lower()
        or "langgraph" in str(span.get("name", "")).lower()
    ]
    node_spans = {
        node: [
            span
            for span in chain_spans
            if _matches_label(span, node)
        ]
        for node in _NODE_NAMES
    }
    out_of_scope = all(
        result.get("llm_answer")
        == "This question does not appear to be covered by the ingested UN policy documents, so no answer was generated."
        for result in results
    )
    required_nodes = ["query_planner", "retriever", "citation_formatter"]
    if out_of_scope:
        required_nodes.append("out_of_scope_response")
    else:
        required_nodes.extend(
            (
                "retrieval_grader",
                "answer_generator",
                "policy_dependency_mapper",
            )
        )
    missing_nodes = [node for node in required_nodes if not node_spans.get(node)]
    retriever_spans = [
        span
        for span in descendants
        if _span_kind(span) == "RETRIEVER"
        and _span_label(span) in ("semantic_search", "keyword_search", "related_policies")
    ]
    semantic_spans = [
        span for span in retriever_spans if _span_label(span) == "semantic_search"
    ]
    keyword_spans = [
        span for span in retriever_spans if _span_label(span) == "keyword_search"
    ]
    scope_spans = [
        span for span in descendants if _span_label(span) == "scope_check"
    ]
    retry_expected = any(result.get("retrieval_attempts", 0) for result in results) and not out_of_scope
    retry_spans = [
        span for span in descendants if _span_label(span) == "retry_decision"
    ]
    related_expected = not out_of_scope
    related_spans = [
        span for span in retriever_spans if _span_label(span) == "related_policies"
    ]
    inventory_ok = (
        bool(graph_runs)
        and not missing_nodes
        and bool(semantic_spans)
        and bool(keyword_spans)
        and all(_span_kind(span) == "CHAIN" for span in scope_spans)
        and bool(scope_spans)
        and (not retry_expected or (
            bool(retry_spans)
            and all(_span_kind(span) == "CHAIN" for span in retry_spans)
        ))
        and (not related_expected or bool(related_spans))
    )
    inventory_evidence = (
        f"graph run={len(graph_runs)}, nodes={','.join(required_nodes)}"
        f"{'' if not missing_nodes else f' missing={','.join(missing_nodes)}'}, "
        f"semantic_search={len(semantic_spans)}, keyword_search={len(keyword_spans)}, "
        f"scope_check={len(scope_spans)}, retry_decision={len(retry_spans)}, "
        f"related_policies={len(related_spans)}"
    )
    checks.append(
        f"[{'PASS' if inventory_ok else 'FAIL'}] graph, node, router, and retrieval spans: {inventory_evidence}"
    )
    passed &= bool(inventory_ok)

    llm_spans = [
        span for span in descendants if _span_kind(span) == "LLM"
    ]
    expected_calls = sum(len(node_spans[node]) for node in _NODE_NAMES if node in (
        "query_planner",
        "retrieval_grader",
        "answer_generator",
    ))
    prompt_content = [
        str(value)
        for span in llm_spans
        for key, value in _attributes(span).items()
        if key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.")
    ]
    system_prompts_present = all(
        any(marker in content for content in prompt_content)
        for marker in _SYSTEM_PROMPT_MARKERS
    )
    llm_complete = bool(llm_spans) and all(
        any(key.startswith(f"{SpanAttributes.LLM_INPUT_MESSAGES}.") for key in attrs)
        and any(key.startswith(f"{SpanAttributes.LLM_OUTPUT_MESSAGES}.") for key in attrs)
        and bool(attrs.get(SpanAttributes.LLM_MODEL_NAME))
        and any(
            key.startswith(f"{SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES}.")
            for key in attrs
        )
        and f"{SpanAttributes.LLM_PROMPT_TEMPLATE_VARIABLES}.question" in attrs
        and all(
            key in attrs
            for key in (
                SpanAttributes.LLM_TOKEN_COUNT_PROMPT,
                SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
                SpanAttributes.LLM_TOKEN_COUNT_TOTAL,
                SpanAttributes.LLM_PROMPT_TEMPLATE,
                SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION,
            )
        )
        and bool(re.fullmatch(
            r"[0-9a-f]{8}",
            str(attrs.get(SpanAttributes.LLM_PROMPT_TEMPLATE_VERSION, "")),
        ))
        for attrs in map(_attributes, llm_spans)
    )
    llm_ok = (
        len(llm_spans) == expected_calls
        and llm_complete
        and system_prompts_present
    )
    llm_evidence = (
        f"{len(llm_spans)} LLM span(s), {expected_calls} expected; "
        "messages, system prompts, outputs, model, tokens, and versioned templates "
        f"{'present' if llm_complete and system_prompts_present else 'incomplete'}"
    )
    checks.append(f"[{'PASS' if llm_ok else 'FAIL'}] LLM span contents and prompt metadata: {llm_evidence}")
    passed &= bool(llm_ok)

    def has_document_fields(span) -> bool:
        attrs = _attributes(span)
        document_prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.0."
        return all(
            f"{document_prefix}{suffix}" in attrs
            for suffix in (
                "document.id",
                "document.content",
                "document.score",
            )
        )

    semantic_docs_ok = any(has_document_fields(span) for span in semantic_spans)
    keyword_docs_ok = any(has_document_fields(span) for span in keyword_spans)
    retriever_ok = (
        all(_attributes(span).get(SpanAttributes.INPUT_VALUE) for span in semantic_spans)
        and all(_attributes(span).get(SpanAttributes.INPUT_VALUE) for span in keyword_spans)
        and semantic_docs_ok
        and keyword_docs_ok
    )
    retriever_evidence = (
        f"semantic query/docs={'yes' if semantic_docs_ok else 'no'}, "
        f"keyword query/docs={'yes' if keyword_docs_ok else 'no'}"
    )
    checks.append(f"[{'PASS' if retriever_ok else 'FAIL'}] retriever inputs and documents: {retriever_evidence}")
    passed &= bool(retriever_ok)

    checks.append("[N/A] tool spans: no tool calls in this app")

    root_spans = [root for trace_roots in roots.values() for root in trace_roots]
    metadata_spans = [
        *root_spans,
        *llm_spans,
        *semantic_spans,
    ]
    metadata_ok = (
        bool(root_spans)
        and bool(llm_spans)
        and bool(semantic_spans)
        and all(_metadata_and_tags_present(span, run_id) for span in metadata_spans)
    )
    metadata_evidence = (
        f"all 9 metadata keys and both tags on root={bool(root_spans)}, "
        f"LLM={bool(llm_spans)}, semantic retriever={bool(semantic_spans)}"
    )
    checks.append(f"[{'PASS' if metadata_ok else 'FAIL'}] metadata and tags: {metadata_evidence}")
    passed &= bool(metadata_ok)

    spans_by_id = {
        _span_id(span) or _span_context_id(span): span
        for span in descendants
        if _span_id(span) or _span_context_id(span)
    }
    parentage = {}
    for span in descendants:
        label = _span_label(span)
        if label not in (
            "semantic_search",
            "keyword_search",
            "scope_check",
            "retry_decision",
            "related_policies",
        ):
            continue
        parent = spans_by_id.get(_normalize_id(span.get("parent_id")))
        parentage.setdefault(label, set()).add(
            _span_label(parent) if parent else "question/root"
        )

    return checks, passed, parentage


def main() -> int:
    args = _parse_args()
    results = _load_results(args.run_id)
    trace_ids = sorted(
        {_normalize_id(result.get("trace_id")) for result in results if result.get("trace_id")}
    )
    if not trace_ids:
        raise ValueError(f"No trace ids found for run {args.run_id}")

    self_test_redaction()
    tracer_provider = setup_tracing(args.project, DEFAULT_ENDPOINT)
    passed = True
    try:
        client = Client(base_url=DEFAULT_ENDPOINT)
        spans = client.spans.get_spans(
            project_identifier=args.project,
            trace_ids=trace_ids,
            limit=1000,
        )
        checks, main_trace_passed, parentage = _verify_main_trace(
            results,
            spans,
            args.run_id,
        )
        passed &= main_trace_passed

        _test_span, redaction_ok = _add_redaction_test_span(
            tracer_provider,
            client,
            args.project,
        )
        checks.append(
            "[{}] redaction before export: email, Luhn-valid card, national ID, "
            "international/local phones replaced; seven policy-text negatives unchanged; "
            "span event redacted".format("PASS" if redaction_ok else "FAIL")
        )
        passed &= redaction_ok

        print(f"Trace checklist for run {args.run_id}:")
        for check in checks:
            print(check)
        if parentage:
            summary = "; ".join(
                f"{name} parent={','.join(sorted(parents))}"
                for name, parents in sorted(parentage.items())
            )
            print(f"Parentage: {summary}")
        else:
            print("Parentage: no manual spans found")
        print(f"Checklist result: {'PASS' if passed else 'FAIL'}")
        return 0 if passed else 1
    finally:
        tracer_provider.force_flush()


if __name__ == "__main__":
    raise SystemExit(main())
