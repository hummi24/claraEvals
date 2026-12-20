"""
baseline.py

Runs the 50 questions in test_questions.md through retrieval.py's graph and
records per-question results for cost/quality analysis. This file only
*imports* from retrieval.py (build_graph, the compiled regexes it already
uses to parse LLM output, and route_after_retrieval) - nothing in
retrieval.py or gui.py is modified.

For every question it captures, via a LangChain callback attached at
invoke-time (no changes to retrieval.py needed), each individual LLM call
made across the graph (which node made it, how many tokens, and its raw
text), then adds three things on top of what LangSmith already tracks:

  - scope-threshold calibration: best_distance vs. whether the question was
    *expected* to be in scope (from test_questions.md), so
    SCOPE_DISTANCE_THRESHOLD can be tuned against real separation instead of
    guessed (see the comment above it in retrieval.py).
  - parser failure rate: retrieval_grader_node's GOOD_PATTERN and
    answer_generator_node's USED_EXCERPTS_PATTERN both silently fall back to
    a default when the LLM's output doesn't match the expected format - this
    re-applies those same patterns to the captured raw text to count how
    often that silent fallback fires.
  - semantic vs. keyword contribution: retriever_node already tags each
    returned chunk with found_by ("semantic" or "keyword"); a chunk only
    shows up as "keyword" if keyword search surfaced it and semantic search
    did not (see the dict.setdefault dedup in retriever_node), so counting
    those tells us how much keyword search is contributing beyond semantic.

Results are written incrementally (so a crash partway through 50 questions
doesn't lose earlier answers) to two files per run:
  - baseline_results/baseline_<timestamp>.jsonl  (full per-question detail,
    including every individual LLM call)
  - baseline_results/baseline_<timestamp>.csv    (flattened summary, one row
    per question, for pandas/Excel)

Usage:
    python baseline.py
"""

import csv
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from retrieval import (
    GOOD_PATTERN,
    USED_EXCERPTS_PATTERN,
    SCOPE_DISTANCE_THRESHOLD,
    build_graph,
    route_after_retrieval,
)

BASE_DIR = Path(__file__).parent
QUESTIONS_FILE = BASE_DIR / "test_questions.md"
RESULTS_DIR = BASE_DIR / "baseline_results"


# --- 1. Parse test_questions.md ---------------------------------------------
# The file is organized as numbered categories (each naming its source
# PDF(s)), each with a few "- Label: "question text"" bullets, followed by a
# "Non-relevant (out-of-scope)" section with the same structure. We only need
# the category name, the label, the question text, and which side of that
# section break each question fell on.

CATEGORY_PATTERN = re.compile(r"^\d+\.\s+(.+)$")
BULLET_PATTERN = re.compile(r'^-\s*([\w/-]+)\s*:\s*"(.*)"\s*$')


def parse_questions(path: Path) -> list[dict]:
    questions = []
    category = None
    in_scope_expected = True

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("non-relevant"):
            in_scope_expected = False
            continue

        category_match = CATEGORY_PATTERN.match(line)
        if category_match:
            category = category_match.group(1)
            continue

        bullet_match = BULLET_PATTERN.match(line)
        if bullet_match:
            questions.append({
                "id": len(questions) + 1,
                "category": category,
                "type": bullet_match.group(1),
                "in_scope_expected": in_scope_expected,
                "question": bullet_match.group(2),
            })

    return questions


# --- 2. Callback: capture every LLM call made during a graph invoke --------
# LangGraph tags each node's own callback config with "langgraph_node" (see
# langgraph/pregel/_algo.py), and that config is what gets passed down to
# any LLM call the node makes - so this handler can attribute every call to
# the node that made it purely from callback metadata, without retrieval.py
# needing to report anything itself.

class LLMCallRecorder(BaseCallbackHandler):
    def __init__(self):
        self.calls: list[dict] = []
        self._starts: dict[str, dict] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self._starts[str(run_id)] = {
            "node": (metadata or {}).get("langgraph_node", "unknown"),
            "start": time.monotonic(),
        }

    def on_llm_end(self, response, *, run_id, **kwargs):
        start = self._starts.pop(str(run_id), {"node": "unknown", "start": time.monotonic()})

        generation = response.generations[0][0]
        text = generation.text
        usage = getattr(generation.message, "usage_metadata", None) or {}

        self.calls.append({
            "node": start["node"],
            "latency_seconds": round(time.monotonic() - start["start"], 3),
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "text": text,
        })


# --- 3. Run one question through the graph ----------------------------------

def run_question(app, question: dict) -> dict:
    recorder = LLMCallRecorder()
    run_id = str(uuid.uuid4())

    start = time.monotonic()
    final_state = app.invoke(
        {
            "query": question["question"],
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
        },
        config={"callbacks": [recorder], "run_id": run_id},
    )
    total_latency = round(time.monotonic() - start, 3)

    in_scope_actual = route_after_retrieval(final_state) == "in_scope"

    grader_calls = [c for c in recorder.calls if c["node"] == "retrieval_grader"]
    answer_calls = [c for c in recorder.calls if c["node"] == "answer_generator"]
    grader_parse_failures = sum(1 for c in grader_calls if not GOOD_PATTERN.search(c["text"]))
    answer_parse_failures = sum(1 for c in answer_calls if not USED_EXCERPTS_PATTERN.search(c["text"]))

    chunks = final_state.get("retrieved_chunks", [])
    semantic_chunk_count = sum(1 for c in chunks if c.get("found_by") == "semantic")
    keyword_chunk_count = sum(1 for c in chunks if c.get("found_by") == "keyword")

    total_tokens = sum(c["total_tokens"] or 0 for c in recorder.calls)
    input_tokens = sum(c["input_tokens"] or 0 for c in recorder.calls)
    output_tokens = sum(c["output_tokens"] or 0 for c in recorder.calls)

    return {
        "run_id": run_id,
        **question,
        "in_scope_actual": in_scope_actual,
        "best_distance": final_state.get("best_distance"),
        "scope_distance_threshold": SCOPE_DISTANCE_THRESHOLD,
        "retrieval_attempts": final_state.get("retrieval_attempts"),
        "total_latency_seconds": total_latency,
        "llm_call_count": len(recorder.calls),
        "total_tokens": total_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "grader_parse_failures": grader_parse_failures,
        "answer_parse_failures": answer_parse_failures,
        "semantic_chunk_count": semantic_chunk_count,
        "keyword_chunk_count": keyword_chunk_count,
        "total_chunk_count": len(chunks),
        "final_answer": final_state.get("final_answer", ""),
        "llm_calls": recorder.calls,
    }


# --- 4. Main: run every question, write results incrementally --------------

CSV_FIELDS = [
    "id", "category", "type", "in_scope_expected", "in_scope_actual",
    "best_distance", "scope_distance_threshold", "retrieval_attempts",
    "total_latency_seconds", "llm_call_count", "total_tokens",
    "input_tokens", "output_tokens", "grader_parse_failures",
    "answer_parse_failures", "semantic_chunk_count", "keyword_chunk_count",
    "total_chunk_count", "run_id", "question",
]


def main() -> None:
    questions = parse_questions(QUESTIONS_FILE)
    if not questions:
        print(f"No questions found in {QUESTIONS_FILE}")
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    jsonl_path = RESULTS_DIR / f"baseline_{timestamp}.jsonl"
    csv_path = RESULTS_DIR / f"baseline_{timestamp}.csv"

    print(f"Loaded {len(questions)} questions from {QUESTIONS_FILE}")
    print("Building graph...")
    app = build_graph()

    with open(jsonl_path, "w", encoding="utf-8") as jsonl_file, \
         open(csv_path, "w", encoding="utf-8", newline="") as csv_file:

        csv_writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        csv_writer.writeheader()

        for question in questions:
            print(f"[{question['id']}/{len(questions)}] {question['question'][:70]}...")
            try:
                result = run_question(app, question)
            except Exception as exc:  # one bad question should not stop the whole run
                print(f"  !! failed: {exc}")
                continue

            jsonl_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            jsonl_file.flush()

            csv_writer.writerow({field: result.get(field) for field in CSV_FIELDS})
            csv_file.flush()

    print(f"\nSaved {len(questions)} question results to:\n  {jsonl_path}\n  {csv_path}")


if __name__ == "__main__":
    main()
