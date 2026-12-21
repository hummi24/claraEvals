import argparse
import concurrent.futures
import importlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from openinference.instrumentation import get_attributes_from_context, using_attributes
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, format_trace_id
from openpyxl import load_workbook

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from EVALS.tracing import DEFAULT_ENDPOINT, DEFAULT_PROJECT, redact, setup_tracing

DATASET_NAME = "UN Policy Portal User Queries"
LOGGER = logging.getLogger(__name__)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--prompt-version", required=True)
    parser.add_argument(
        "--questions",
        default="UN Policy Portal User Queries.xlsx",
    )
    parser.add_argument("--ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--environment", default="local")
    return parser.parse_args()


def _load_questions(path: Path) -> list[dict]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        worksheet = workbook["User Queries"]
        header = next(worksheet.iter_rows(min_row=1, max_row=1, values_only=True), None)
        if not header:
            raise ValueError("The User Queries worksheet has no header row")
        columns = {
            str(value).strip(): index
            for index, value in enumerate(header)
            if value is not None
        }
        required_columns = ("Question ID", "Query Topic", "Persona", "User Query")
        missing = [column for column in required_columns if column not in columns]
        if missing:
            raise ValueError(f"Missing workbook columns: {', '.join(missing)}")

        questions = []
        for row in worksheet.iter_rows(min_row=2, values_only=True):
            if not row or all(value is None or not str(value).strip() for value in row):
                continue
            question_id = row[columns["Question ID"]]
            question = row[columns["User Query"]]
            if question_id is None or question is None or not str(question).strip():
                raise ValueError("Non-blank worksheet row is missing Question ID or User Query")
            questions.append(
                {
                    "id": str(question_id).strip(),
                    "topic": str(row[columns["Query Topic"]] or "").strip(),
                    "persona": str(row[columns["Persona"]] or "").strip(),
                    "question": str(question).strip(),
                }
            )
        return questions
    finally:
        workbook.close()


def _git_metadata() -> str:
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "-z", "--untracked-files=no"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    modified_python = any(
        entry[3:].endswith(".py")
        for entry in status.split("\0")
        if entry and len(entry) >= 4
    )
    return f"{commit}-dirty" if modified_python else commit


def _initial_state(question: str) -> dict:
    return {
        "query": question,
        "chat_history": [],
        "search_queries": [],
        "tried_queries": [],
        "retrieved_chunks": [],
        "best_distance": None,
        "retrieval_attempts": 0,
        "retrieval_good": False,
        "grader_feedback": "",
        "related_policies": [],
        "llm_answer": "",
        "used_sources": [],
        "final_answer": "",
    }


def _run_question(
    row: dict,
    app,
    tracer,
    args,
    git_commit: str,
    model_name: str,
) -> dict:
    started = time.perf_counter()
    metadata = {
        "question_id": row["id"],
        "run_id": args.run_id,
        "dataset_name": DATASET_NAME,
        "prompt_version": args.prompt_version,
        "model_name": model_name,
        "git_commit": git_commit,
        "environment": args.environment,
        "topic": row["topic"],
        "persona": row["persona"],
    }
    result = None
    error = None
    trace_id = ""

    with using_attributes(
        session_id=row["id"],
        metadata=metadata,
        tags=["error-analysis", args.run_id],
    ):
        with tracer.start_as_current_span("question") as span:
            for key, value in get_attributes_from_context():
                span.set_attribute(key, value)
            span.set_attribute(
                SpanAttributes.OPENINFERENCE_SPAN_KIND,
                OpenInferenceSpanKindValues.CHAIN.value,
            )
            span.set_attribute(SpanAttributes.INPUT_VALUE, row["question"])
            trace_id = format_trace_id(span.get_span_context().trace_id)
            try:
                result = app.invoke(_initial_state(row["question"]))
                span.set_attribute(SpanAttributes.OUTPUT_VALUE, result["final_answer"])
            except Exception as exc:
                span.record_exception(exc)
                error = f"{type(exc).__name__}: {redact(str(exc))}"
                span.set_status(Status(StatusCode.ERROR, error))
                LOGGER.error("Question %s failed: %s", row["id"], error)

    latency = time.perf_counter() - started
    return {
        "id": row["id"],
        "topic": row["topic"],
        "persona": row["persona"],
        "question": row["question"],
        "final_answer": result["final_answer"] if result else "",
        "llm_answer": result["llm_answer"] if result else "",
        "used_sources": result["used_sources"] if result else [],
        "related_policies": result["related_policies"] if result else [],
        "best_distance": result["best_distance"] if result else None,
        "retrieval_attempts": result["retrieval_attempts"] if result else 0,
        "trace_id": trace_id,
        "error": error,
        "latency_s": latency,
    }


def main() -> int:
    args = _parse_args()
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit cannot be negative")

    tracer_provider = setup_tracing(args.project, args.endpoint)
    try:
        questions_path = Path(args.questions)
        if not questions_path.is_absolute():
            questions_path = PROJECT_ROOT / questions_path
        questions = _load_questions(questions_path)

        requested_ids = (
            {value.strip() for value in args.ids.split(",") if value.strip()}
            if args.ids
            else None
        )
        if requested_ids is not None:
            available_ids = {row["id"] for row in questions}
            unknown_ids = requested_ids - available_ids
            if unknown_ids:
                raise ValueError(f"Unknown question ids: {', '.join(sorted(unknown_ids))}")
            questions = [row for row in questions if row["id"] in requested_ids]
        if args.limit is not None:
            questions = questions[:args.limit]

        retrieval = importlib.import_module("retrieval")
        retrieval.get_embedder()
        retrieval.get_collection()
        retrieval.get_all_chunks()
        retrieval.get_document_centroids()
        retrieval.get_llm()
        app = retrieval.build_graph()

        git_commit = _git_metadata()
        model_name = os.environ["AZURE_OPENAI_DEPLOYMENT"]
        tracer = trace.get_tracer(__name__)
        results_by_id = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as executor:
            futures = {
                executor.submit(
                    _run_question,
                    row,
                    app,
                    tracer,
                    args,
                    git_commit,
                    model_name,
                ): row["id"]
                for row in questions
            }
            for future in concurrent.futures.as_completed(futures):
                row_id = futures[future]
                results_by_id[row_id] = future.result()

        results_path = PROJECT_ROOT / "EVALS" / "results" / f"{args.run_id}.jsonl"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_results = [results_by_id[row["id"]] for row in questions]
        with results_path.open("w", encoding="utf-8") as output:
            for result in ordered_results:
                output.write(json.dumps(result, ensure_ascii=False) + "\n")

        failed = [result["id"] for result in ordered_results if result["error"]]
        print(f"Summary: {len(ordered_results) - len(failed)} ok / {len(failed)} failed")
        print(f"Failed ids: {', '.join(failed) if failed else 'none'}")
        print(f"Results: {results_path.relative_to(PROJECT_ROOT)}")
        return 1 if failed else 0
    finally:
        tracer_provider.force_flush()


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
