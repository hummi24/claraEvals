"""
retrieval.py

A simple, beginner-friendly LangGraph pipeline for the UN Policies ChatBot.

ingestion.py already chunked the PDFs and stored them (with embeddings) in
a Chroma collection on disk. This file reads from that same collection and
answers a query using these steps:

    Query Planner (LLM) -> Retriever -> [in scope?] -> Retrieval Grader (LLM) -> [good enough?] -> Answer Generator (LLM) -> Policy Dependency Mapper -> Citation Formatter -> End
                                       -> [out of scope] -> Out of Scope Response -> End
                                                          -> [not good enough, retries left] -> back to Query Planner

There are two conditional edges. Right after the Retriever: if none of the
retrieved chunks are actually close to the question (see SCOPE_DISTANCE_THRESHOLD
below), the graph skips straight to a fixed "not covered by these documents"
response instead of asking the LLM to answer from irrelevant chunks. Then,
right after the Retrieval Grader: if the chunks *are* in scope but the LLM
judges them insufficient to actually answer the question, the graph loops
back to the Query Planner (up to MAX_RETRIEVAL_RETRIES times), passing along
the grader's stated reason and every query already tried, so the retry
writes genuinely different search queries instead of repeating the same
ones and pushing ahead with a weak answer.

Policy Dependency Mapper runs after the Answer Generator (not before it)
because it works off the documents the answer actually cited
(used_sources), not every chunk that was merely retrieved - it compares
each cited document's precomputed centroid vector (see ingestion.py's
store_document_centroids) against every other document's centroid and
suggests the closest ones.

Usage:
    python retrieval.py
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TypedDict

import chromadb
import numpy as np
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from opentelemetry import trace
from openinference.instrumentation import get_attributes_from_context, using_prompt_template
from openinference.semconv.trace import (
    DocumentAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)

tracer = trace.get_tracer(__name__)

# Loads .env into os.environ if present (AZURE_OPENAI_*, LANGSMITH_* vars).
# LangSmith tracing itself needs no code beyond this: once LANGSMITH_TRACING,
# LANGSMITH_API_KEY, etc. are set, LangChain/LangGraph trace automatically -
# see README "Tracing" section for setup.
load_dotenv()

# --- Settings (must match ingestion.py) -------------------------------------

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "un_policies"
# Must match ingestion.py's CENTROID_COLLECTION_NAME - one precomputed
# centroid vector per source document, used by policy_dependency_mapper_node.
CENTROID_COLLECTION_NAME = "un_policies_centroids"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SEMANTIC_TOP_K = 5   # how many semantic search results to fetch per query
KEYWORD_TOP_K = 5    # how many keyword search results to fetch
MAX_PLANNED_QUERIES = 3  # how many targeted searches the query planner generates
MAX_RETRIEVAL_RETRIES = 2  # how many times to re-run query planner if retrieval grades "not good enough"
RELATED_POLICIES_TOP_N = 3  # how many related-document suggestions the dependency mapper returns, always - no similarity cutoff

# A session is capped at this many questions (see gui.py, which imports this
# constant rather than defining its own copy).
MAX_QUESTIONS_PER_SESSION = 5

# How many prior chat messages (user + assistant, combined) to feed back into
# the LLM as conversation context. Set to cover a full session (2 messages
# per question: one user, one assistant) so a capped session's history is
# never trimmed - the cap still guards the interactive loop in __main__
# below, which has no question limit of its own.
MAX_HISTORY_MESSAGES = 2 * MAX_QUESTIONS_PER_SESSION

# Chroma's collection.query() always returns your top-K *nearest* chunks,
# even if none of them are actually relevant - there's no "no match" result.
# The "distance" number it also returns (lower = more similar) is how we
# tell "closest of a bad bunch" apart from "actually relevant". This
# collection was created without an explicit "hnsw:space" setting, so it
# uses Chroma's default distance function (squared L2, not cosine) - the
# numbers below are NOT 0-1 similarity scores.
#
# Calibrated against baseline.py's 50-question test set
# (baseline_results/baseline_20260813_193223.csv, 25 in-scope / 25
# out-of-scope): best_distance came out 0.430-0.816 for every expected
# in-scope question and 1.039-1.663 for every expected out-of-scope one -
# a clean, non-overlapping gap. 0.95 sits in that gap, close to its
# midpoint (~0.93) with a bit of margin toward the in-scope side. Re-run
# baseline.py + analysis.ipynb if the embedding model or document set
# changes, since this number is only valid for those.
SCOPE_DISTANCE_THRESHOLD = 0.95

# Chat LLM: an existing Azure OpenAI deployment reached through Azure's
# OpenAI-compatible v1 endpoint. Requires AZURE_OPENAI_API_KEY,
# AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_DEPLOYMENT in .env (see .env.example).
# Swapping providers later still only means changing get_llm().


# --- 1. State ----------------------------------------------------------------
# In LangGraph, "state" is just a dictionary that gets passed from node to
# node. Each node reads whatever fields it needs and returns a dict of the
# fields it wants to change; LangGraph merges that dict back into the
# overall state before handing it to the next node.
#
# TypedDict documents the shape of that dictionary. LangGraph doesn't
# require it, but it gives you autocomplete/type-checking and makes the
# code easier to follow.

class ChatState(TypedDict):
    query: str                    # the user's question
    chat_history: list[dict]      # prior turns in this session: [{"role": "user"/"assistant", "content": ...}, ...], most recent last
    search_queries: list[str]     # targeted searches written by the query planner node on this attempt
    tried_queries: list[str]      # every search query written across all attempts so far, so a retry avoids repeating one
    retrieved_chunks: list[dict]  # chunks found by the retriever node
    best_distance: float | None   # closest semantic match distance (lower = more similar); None if no semantic hits at all
    retrieval_attempts: int       # how many times retrieval has been graded (caps the query-planner retry loop)
    retrieval_good: bool          # whether the retrieval grader judged retrieved_chunks sufficient to answer
    grader_feedback: str          # retrieval grader's one-sentence reason the last attempt fell short (empty if it passed, or on the first attempt)
    related_policies: list[str]   # other documents whose centroid is closest to the cited sources' centroids
    llm_answer: str               # answer written by the LLM from the chunks
    used_sources: list[dict]      # sources the LLM actually cited inline: [{"source": ..., "page": ..., "number": ...}]
    final_answer: str             # the LLM answer, with sources appended


# --- Shared helpers ------------------------------------------------------
# Loading the embedding model and connecting to Chroma are both slow-ish,
# so we do each only once and reuse the result.

_embedder = None
_collection = None
_all_chunks = None
_llm = None
_centroid_collection = None
_document_centroids = None


def _set_context_attributes(span) -> None:
    for key, value in get_attributes_from_context():
        span.set_attribute(key, value)


def _set_retrieval_document(span, index, doc_id, content, score, metadata) -> None:
    prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{index}"
    span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_ID}", str(doc_id))
    span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_CONTENT}", content)
    span.set_attribute(f"{prefix}.{DocumentAttributes.DOCUMENT_SCORE}", score)
    span.set_attribute(
        f"{prefix}.{DocumentAttributes.DOCUMENT_METADATA}",
        json.dumps(metadata, ensure_ascii=False),
    )


def _prompt_version(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:8]


def get_embedder() -> HuggingFaceEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embedder


def get_llm() -> ChatOpenAI:
    """Connect to the Azure OpenAI deployment named in AZURE_OPENAI_DEPLOYMENT,
    through Azure's OpenAI-compatible v1 endpoint (AZURE_OPENAI_ENDPOINT).

    This is the one place that knows which LLM backend we're using. To move
    to a different provider later, only this function needs to change.
    """
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
            base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
        )
    return _llm


def get_collection():
    """Connect to the same Chroma collection that ingestion.py filled."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_or_create_collection(COLLECTION_NAME)
    return _collection


def get_all_chunks():
    """Fetch every chunk's text + metadata once; reuse across nodes and questions."""
    global _all_chunks
    if _all_chunks is None:
        _all_chunks = get_collection().get(include=["documents", "metadatas"])
    return _all_chunks


def get_centroid_collection():
    """Connect to the Chroma collection of precomputed per-document centroids
    that ingestion.py's store_document_centroids built - one row per source
    document, not per chunk."""
    global _centroid_collection
    if _centroid_collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _centroid_collection = client.get_or_create_collection(CENTROID_COLLECTION_NAME)
    return _centroid_collection


def get_document_centroids() -> dict[str, np.ndarray]:
    """Fetch every precomputed document centroid once; reuse across nodes and
    questions. Keyed by source filename (that's the id each centroid was
    upserted under in ingestion.py)."""
    global _document_centroids
    if _document_centroids is None:
        data = get_centroid_collection().get(include=["embeddings"])
        _document_centroids = {
            source: np.array(embedding, dtype=float)
            for source, embedding in zip(data["ids"], data["embeddings"])
        }
    return _document_centroids


# --- 2. Node 1: Query Planner --------------------------------------------------
# Instead of sending the user's raw question straight to Chroma, ask the LLM
# to break it into a few *targeted* searches first - different phrasings or
# sub-questions that each aim at one angle of what's being asked. Retrieving
# for several focused queries and merging the results tends to surface more
# relevant chunks than one broad, literal search, especially for questions
# that touch more than one topic or use different wording than the source
# documents.

QUERY_PLANNER_SYSTEM_PROMPT = f"""
You are a search query planner for a UN policy chatbot backed by a vector
database of policy document chunks.

Given the user's question, write up to {MAX_PLANNED_QUERIES} short, targeted
search queries that together would help find the most relevant chunks to
answer it. Each query should focus on a different angle, sub-topic, or
phrasing of the question - not just repeat it.

Earlier turns of the conversation may appear before the question. Use them
only to resolve what the question is actually referring to (e.g. pronouns
like "it", or a follow-up like "what about enforcement?") - each search
query you write should still be a self-contained phrase that would make
sense on its own, not one that depends on that prior context.

If the user message tells you a previous attempt's queries did not retrieve
enough, and lists what was already tried and why the retrieval grader
rejected it, write queries that target what was missing instead of
repeating any of the ones already tried.

Output ONLY the queries, one per line, with no numbering, bullets, quotes,
or extra commentary.
"""

def query_planner_node(state: ChatState) -> dict:
    query = state["query"]
    tried_queries = state.get("tried_queries", [])
    grader_feedback = state.get("grader_feedback", "")

    messages = [{"role": "system", "content": QUERY_PLANNER_SYSTEM_PROMPT}]
    messages.extend(state.get("chat_history", []))

    user_content = f"User question: {query}"
    if tried_queries:
        tried_list = "\n".join(f"- {q}" for q in tried_queries)
        user_content += (
            "\n\nA previous attempt already tried these search queries and "
            f"they did not retrieve enough to answer the question:\n{tried_list}"
        )
        if grader_feedback:
            user_content += f"\n\nThe retrieval grader said what was missing: {grader_feedback}"
        user_content += "\n\nWrite different queries this time - do not repeat any of the ones above."

    messages.append({"role": "user", "content": user_content})

    with using_prompt_template(
        template=QUERY_PLANNER_SYSTEM_PROMPT,
        version=_prompt_version(QUERY_PLANNER_SYSTEM_PROMPT),
        variables={
            "question": query,
            "tried_queries": tried_queries,
            "grader_feedback": grader_feedback,
        },
    ):
        response = get_llm().invoke(messages)

    # One planned query per non-empty line, stripped of stray bullets/numbering
    # the model might add despite being asked not to.
    planned = [
        line.strip("-*0123456789. \t")
        for line in response.content.splitlines()
        if line.strip()
    ]
    planned = [q for q in planned if q][:MAX_PLANNED_QUERIES]

    # Always keep the original question in the mix too, so a poor planner
    # output never loses the one query we know is relevant.
    if query not in planned:
        planned.append(query)

    return {"search_queries": planned, "tried_queries": tried_queries + planned}


# --- 3. Node 2: Retriever -----------------------------------------------------
# A LangGraph "node" is just a normal Python function that takes the state
# and returns a dict of updates. This node does two kinds of search and
# combines the results:
#   - semantic search: embed each planned query, ask Chroma for the closest
#     chunks, and merge the results across all planned queries
#   - keyword search: a simple, literal word-match scan over every chunk,
#     based on the original question as typed by the user
#
# It also tracks the single best (lowest) semantic distance seen across all
# planned queries, in "best_distance" - the conditional edge right after this
# node uses that number to decide whether the question is even in scope.

def retriever_node(state: ChatState) -> dict:
    query = state["query"]
    collection = get_collection()
    embedder = get_embedder()

# zip() is a built-in Python function that takes multiple iterables (lists, tuples, etc.)
# and pairs up their elements by position, one from each, into tuples
# stopping when the shortest iterable runs out.

    # --- semantic search, once per planned query ---
    semantic_chunks = {}
    best_distance = None
    for search_query in state["search_queries"]:
        with tracer.start_as_current_span("semantic_search") as span:
            _set_context_attributes(span)
            span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
            span.set_attribute(SpanAttributes.INPUT_VALUE, search_query)
            query_embedding = embedder.embed_query(search_query)
            semantic_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=SEMANTIC_TOP_K,
            )

            for index, (doc_id, text, metadata, distance) in enumerate(zip(
                semantic_results["ids"][0],
                semantic_results["documents"][0],
                semantic_results["metadatas"][0],
                semantic_results["distances"][0],
            )):
                _set_retrieval_document(
                    span,
                    index,
                    doc_id,
                    text,
                    float(distance),
                    {
                        "source": metadata.get("source", "unknown"),
                        "page": metadata.get("page", -1),
                        "found_by": "semantic",
                        "score_meaning": "squared L2 distance, lower = more similar",
                    },
                )

        for doc_id, text, metadata, distance in zip(
            semantic_results["ids"][0],
            semantic_results["documents"][0],
            semantic_results["metadatas"][0],
            semantic_results["distances"][0],
        ):
            if best_distance is None or distance < best_distance:
                best_distance = distance

            # Keep the lowest (best) distance seen for a chunk if more than
            # one planned query happens to surface the same chunk.
            existing = semantic_chunks.get(doc_id)
            if existing is None or distance < existing["distance"]:
                semantic_chunks[doc_id] = {
                    "id": doc_id,
                    "text": text,
                    "source": metadata.get("source", "unknown"),
                    "page": metadata.get("page", -1),
                    "found_by": "semantic",
                    "distance": distance,
                }

    # --- keyword search ---
    # Score every chunk by how many distinct query words it contains
    # (substring match), then keep the top KEYWORD_TOP_K by that score - a
    # chunk matching more query words ranks above one matching fewer,
    # regardless of where it sits in the collection. Intentionally simple
    # (no stemming, no term weighting) - good enough as a first pass, and it
    # catches exact terms semantic search can miss.
    with tracer.start_as_current_span("keyword_search") as span:
        _set_context_attributes(span)
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
        span.set_attribute(SpanAttributes.INPUT_VALUE, query)
        all_chunks = get_all_chunks()
        query_words = {w.lower() for w in query.split() if len(w) > 2}

        scored_keyword_chunks = []
        for doc_id, text, metadata in zip(
            all_chunks["ids"], all_chunks["documents"], all_chunks["metadatas"]
        ):
            text_lower = text.lower()
            match_count = sum(1 for word in query_words if word in text_lower)
            if match_count > 0:
                scored_keyword_chunks.append((match_count, {
                    "id": doc_id,
                    "text": text,
                    "source": metadata.get("source", "unknown"),
                    "page": metadata.get("page", -1),
                    "found_by": "keyword",
                }))

        scored_keyword_chunks.sort(key=lambda pair: pair[0], reverse=True)
        keyword_chunks = [chunk for _, chunk in scored_keyword_chunks[:KEYWORD_TOP_K]]
        for index, (match_count, chunk) in enumerate(scored_keyword_chunks[:KEYWORD_TOP_K]):
            _set_retrieval_document(
                span,
                index,
                chunk["id"],
                chunk["text"],
                match_count,
                {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "found_by": "keyword",
                    "score_meaning": "number of distinct query words matched",
                },
            )

    # --- combine both result sets, skipping duplicate chunk ids ---
    combined = dict(semantic_chunks)
    for chunk in keyword_chunks:
        combined.setdefault(chunk["id"], chunk)

    return {"retrieved_chunks": list(combined.values()), "best_distance": best_distance}


# --- 3b. Routing: is the question even in scope? -------------------------------
# A conditional edge doesn't run its own retrieval or LLM call - it just
# looks at the state produced by the node before it (here, retriever_node's
# best_distance) and decides which node runs next. Retrieval already ran
# unconditionally above; this only decides whether it's worth spending an
# Answer Generator LLM call on what was found.

def route_after_retrieval(state: ChatState) -> str:
    with tracer.start_as_current_span("scope_check") as span:
        _set_context_attributes(span)
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value)
        span.set_attribute(
            SpanAttributes.INPUT_VALUE,
            json.dumps(
                {
                    "best_distance": state["best_distance"],
                    "threshold": SCOPE_DISTANCE_THRESHOLD,
                },
                ensure_ascii=False,
            ),
        )
        if state["best_distance"] is None or state["best_distance"] > SCOPE_DISTANCE_THRESHOLD:
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, "out_of_scope_response")
            return "out_of_scope_response"
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, "in_scope")
        return "in_scope"


# --- 3c. Node: Out of Scope Response --------------------------------------------
# Reached only when nothing retrieved was actually close to the question.
# Returns a fixed, honest answer instead of letting the LLM improvise from
# irrelevant chunks - no LLM call happens on this path.

# A module-level constant (not just a local in the node below) so gui.py and
# server.py can compare an answer against it exactly - since this message is
# always identical, whether a logged answer equals it is a reliable,
# deterministic "was this out of scope?" check, unlike asking categorize.py's
# LLM to judge it (which has misjudged this exact fixed text as "covered").
OUT_OF_SCOPE_MESSAGE = (
    "This question does not appear to be covered by the ingested "
    "UN policy documents, so no answer was generated."
)

def out_of_scope_response_node(state: ChatState) -> dict:
    # Sets llm_answer too (not just final_answer) so gui.py - which displays
    # llm_answer - shows this message instead of a blank bubble.
    return {"llm_answer": OUT_OF_SCOPE_MESSAGE, "final_answer": OUT_OF_SCOPE_MESSAGE}


# --- 3d. Node: Retrieval Grader -------------------------------------------------
# The scope check above only asks "is anything retrieved even close to the
# question?" using a raw distance number - it doesn't know whether the
# retrieved text actually contains enough to answer it. This node asks the
# LLM that question directly. If it says no, the graph loops back to the
# Query Planner to try different search queries, instead of pushing ahead
# to Answer Generator with weak material.

RETRIEVAL_GRADER_SYSTEM_PROMPT = """
You are grading whether retrieved policy document excerpts contain enough
information to answer a user's question.

Look at the question and the excerpts below. Judge whether the excerpts,
taken together, contain enough relevant content to actually answer the
question - not just related keywords or a similar topic, but real content
that addresses it.

Respond in exactly this format:

GOOD: yes

or

GOOD: no
REASON: <one short sentence on what specific information is missing, so a follow-up search can target it>

Only include the REASON line when GOOD is no. Do not add any other
commentary.
"""

GOOD_PATTERN = re.compile(r"GOOD:\s*(yes|no)", re.IGNORECASE)
REASON_PATTERN = re.compile(r"REASON:\s*(.+)", re.IGNORECASE)

def retrieval_grader_node(state: ChatState) -> dict:
    chunks = state["retrieved_chunks"]
    attempts = state["retrieval_attempts"] + 1

    if not chunks:
        return {
            "retrieval_good": False,
            "retrieval_attempts": attempts,
            "grader_feedback": "No chunks were retrieved at all.",
        }

    excerpts = "\n\n".join(
        f"[{i}] {chunk['text']}" for i, chunk in enumerate(chunks, start=1)
    )
    user_prompt = f"Question: {state['query']}\n\nRetrieved excerpts:\n{excerpts}"

    with using_prompt_template(
        template=RETRIEVAL_GRADER_SYSTEM_PROMPT,
        version=_prompt_version(RETRIEVAL_GRADER_SYSTEM_PROMPT),
        variables={"question": state["query"], "excerpts": excerpts},
    ):
        response = get_llm().invoke([
            {"role": "system", "content": RETRIEVAL_GRADER_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])

    match = GOOD_PATTERN.search(response.content)
    good = bool(match) and match.group(1).lower() == "yes"

    feedback = ""
    if not good:
        reason_match = REASON_PATTERN.search(response.content)
        feedback = reason_match.group(1).strip() if reason_match else ""

    return {"retrieval_good": good, "retrieval_attempts": attempts, "grader_feedback": feedback}


# --- 3e. Routing: is the retrieval good enough? ---------------------------------
# If the grader says the chunks are good, move on as normal. If not, retry by
# looping back to the Query Planner - but only up to MAX_RETRIEVAL_RETRIES
# times. Once that cap is hit, give up gracefully: proceed anyway with
# whatever was retrieved, and let Answer Generator's own instruction to
# "say so plainly" if the excerpts are insufficient (see ANSWER_SYSTEM_PROMPT
# below) be the fallback, rather than looping forever.

def route_after_retrieval_grade(state: ChatState) -> str:
    with tracer.start_as_current_span("retry_decision") as span:
        _set_context_attributes(span)
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.CHAIN.value)
        span.set_attribute(
            SpanAttributes.INPUT_VALUE,
            json.dumps(
                {
                    "retrieval_good": state["retrieval_good"],
                    "retrieval_attempts": state["retrieval_attempts"],
                    "max_retries": MAX_RETRIEVAL_RETRIES,
                },
                ensure_ascii=False,
            ),
        )
        if state["retrieval_good"]:
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, "good")
            return "good"
        if state["retrieval_attempts"] >= MAX_RETRIEVAL_RETRIES:
            span.set_attribute(SpanAttributes.OUTPUT_VALUE, "good")
            return "good"
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, "retry")
        return "retry"


# --- 4. Node 3: Answer Generator ----------------------------------------------
# This is where the LLM comes in. Everything before this node just found and
# organized information; this node asks the LLM to actually read the
# retrieved chunks and write an answer, citing which numbered source backs
# each claim inline (e.g. "...may not accept personal gifts [2].") using the
# same per-document numbers citation_formatter_node (and gui.py/server.py)
# use to render the "Sources:" list - so a number in the prose always means
# the same document as that number in the source list, instead of two
# independently-assigned numbering schemes that can drift apart.

def assign_document_numbers(chunks: list[dict]) -> dict[str, int]:
    """Number each unique source document by the order it first appears among
    the given chunks (1-based). The Answer Generator shows these numbers to
    the LLM as citation labels; every citation renderer (citation_formatter_node
    here, plus gui.py's format_citations_html and server.py's build_citation)
    must reuse the *same* number for a given source rather than re-enumerating
    on their own, or the numbers in the prose and in the source list drift
    apart - which is exactly the bug this replaced.
    """
    numbers: dict[str, int] = {}
    for chunk in chunks:
        if chunk["source"] not in numbers:
            numbers[chunk["source"]] = len(numbers) + 1
    return numbers


ANSWER_SYSTEM_PROMPT = """
You are a helpful assistant answering questions about UN policies.

Answer the user's question directly, using ONLY the provided policy excerpts
as your source of facts. If the excerpts do not contain enough information
to answer, say so plainly instead of guessing.

Earlier turns of the conversation may appear before the current question.
Use them only to understand what this question refers to (e.g. pronouns, or
a follow-up like "what about enforcement?") and to keep your tone natural
and non-repetitive given what's already been said - never as a source of
facts. Every factual claim must still come from the excerpts provided below
for this question.

Each excerpt below is labeled with a bracketed source number, e.g. "[2]".
Excerpts from the same source document share the same number - that is
expected, not an error.

Cite your source inline, right after the sentence or clause it supports, by
adding that excerpt's bracketed number, e.g.:
"Staff members may not accept personal gifts from governments [2]."
If a claim draws on more than one source, cite them together, e.g. "[2][4]".
Use ONLY the numbers shown before the excerpts below - never invent a
number, and never cite a number that was not shown to you. Do not add any
other kind of footnote, marker, or reference (e.g. "(source: ...)",
"【2†3.1】") - only the bracketed numbers described above.

Write the answer as plain paragraphs or a simple bullet list, with citation
numbers inline as described above. Do not use Markdown tables. Keep the
answer concise.
"""

# Belt-and-suspenders: some models (this project's gpt-oss:120b-cloud
# included) add citation markers like "【2†3.1】" out of habit even when told
# to use only the plain "[n]" format above. Strip anything wrapped in these
# full-width brackets - they're never a number we assigned, so they're never
# a citation worth keeping.
INLINE_CITATION_PATTERN = re.compile(r"\s*【[^】]*】")

# The model sometimes cites the same source twice in a row for one clause,
# e.g. "...retention or disposal [2][2][3]." - each number is still only
# counted once via CITATION_NUMBER_PATTERN below regardless, but a repeated
# marker in the displayed text is just visual noise. Collapses "[2][2]" ->
# "[2]" (backreference \1 requires the *same* number repeated back-to-back;
# "[2][3]" is left alone since those are two different, both-real citations).
DUPLICATE_CITATION_PATTERN = re.compile(r"(\[\d+\])(?:\s*\1)+")

CITATION_NUMBER_PATTERN = re.compile(r"\[(\d+)\]")

def answer_generator_node(state: ChatState) -> dict:
    chunks = state["retrieved_chunks"]
    if not chunks:
        return {
            "llm_answer": "No relevant chunks were found for this question.",
            "used_sources": [],
        }

    doc_numbers = assign_document_numbers(chunks)

    excerpts = "\n\n".join(
        f"[{doc_numbers[chunk['source']]}] (source: {chunk['source']})\n{chunk['text']}"
        for chunk in chunks
    )

    user_prompt = (
        f"Question: {state['query']}\n\n"
        f"Policy excerpts:\n{excerpts}"
    )

    messages = [{"role": "system", "content": ANSWER_SYSTEM_PROMPT}]
    messages.extend(state.get("chat_history", []))
    messages.append({"role": "user", "content": user_prompt})

    with using_prompt_template(
        template=ANSWER_SYSTEM_PROMPT,
        version=_prompt_version(ANSWER_SYSTEM_PROMPT),
        variables={"question": state["query"], "excerpts": excerpts},
    ):
        response = get_llm().invoke(messages)
    answer = INLINE_CITATION_PATTERN.sub("", response.content)
    answer = DUPLICATE_CITATION_PATTERN.sub(r"\1", answer)

    # The citation numbers ARE the used-sources signal now - no separate
    # "USED_EXCERPTS: ..." line to parse. Scan the answer text itself for the
    # bracketed numbers the model actually cited, in the order they first
    # appear, ignoring any number that isn't one we actually assigned (a
    # hallucinated or stray digit shouldn't fabricate a source).
    number_to_source = {number: source for source, number in doc_numbers.items()}
    cited_numbers = []
    for match in CITATION_NUMBER_PATTERN.finditer(answer):
        number = int(match.group(1))
        if number in number_to_source and number not in cited_numbers:
            cited_numbers.append(number)

    # A citation number covers a whole document, not one specific excerpt, so
    # for each cited document list every page among the retrieved chunks that
    # came from it - we no longer know which single excerpt backed which
    # specific sentence, only which document(s) the model says it drew from.
    used_sources = []
    for number in cited_numbers:
        source = number_to_source[number]
        pages = sorted({
            chunk["page"] for chunk in chunks
            if chunk["source"] == source and chunk.get("page", -1) is not None and chunk.get("page", -1) >= 0
        })
        for page in pages or [-1]:
            used_sources.append({"source": source, "page": page, "number": number})

    return {"llm_answer": answer, "used_sources": used_sources}


# --- 5. Node 4: Policy Dependency Mapper --------------------------------------
# Runs on the documents the answer actually cited (state["used_sources"]),
# not every chunk that was merely retrieved. For each cited document, ranks
# every *other* document by cosine similarity between their precomputed
# centroid vectors (see ingestion.py's store_document_centroids - one
# centroid per source document, the average of its chunk embeddings). The
# per-cited-document rankings are then merged by summing scores, so a
# candidate document similar to several cited documents outranks one
# similar to only one. No similarity cutoff (unlike SCOPE_DISTANCE_THRESHOLD
# above) - this always returns the top RELATED_POLICIES_TOP_N candidates,
# however weak the similarity.

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def suggest_related_policies(cited_sources: list[str]) -> list[tuple[str, float]]:
    """Rank other documents by centroid similarity to the given cited sources.

    Returns up to RELATED_POLICIES_TOP_N (source, combined_score) pairs,
    sorted highest first, never including a cited source itself.
    """
    centroids = get_document_centroids()
    cited_set = set(cited_sources)

    combined_scores: dict[str, float] = {}
    for cited in cited_sources:
        cited_vector = centroids.get(cited)
        if cited_vector is None:
            continue
        for candidate, vector in centroids.items():
            if candidate in cited_set:
                continue
            combined_scores[candidate] = combined_scores.get(candidate, 0.0) + cosine_similarity(cited_vector, vector)

    ranked = sorted(combined_scores.items(), key=lambda pair: pair[1], reverse=True)
    return ranked[:RELATED_POLICIES_TOP_N]


def policy_dependency_mapper_node(state: ChatState) -> dict:
    cited_sources = sorted({entry["source"] for entry in state["used_sources"]})
    with tracer.start_as_current_span("related_policies") as span:
        _set_context_attributes(span)
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.RETRIEVER.value)
        span.set_attribute(
            SpanAttributes.INPUT_VALUE,
            json.dumps(cited_sources, ensure_ascii=False),
        )
        suggestions = suggest_related_policies(cited_sources)
        for index, (source, score) in enumerate(suggestions):
            _set_retrieval_document(
                span,
                index,
                source,
                source,
                float(score),
                {
                    "score_meaning": "sum of cosine similarities to cited documents' centroids, higher = more related",
                },
            )
    return {"related_policies": [source for source, _score in suggestions]}


# --- 6. Node 5: Citation Formatter --------------------------------------------
# Appends the source list to the LLM's answer: only the sources the LLM
# actually used (from answer_generator_node), followed by any related
# policies found by the mapper node.

def citation_formatter_node(state: ChatState) -> dict:
    lines = [state["llm_answer"], ""]

    if state["used_sources"]:
        lines.append("Sources:")
        # Group pages under each source so a source is only named once, with
        # every page it was cited from listed together beside it, instead of
        # repeating the source name on a separate line per page. Each entry
        # already carries the citation "number" answer_generator_node showed
        # the LLM inline - reuse it here rather than re-enumerating, so "[2]"
        # in the answer text and "[2]" in this list always mean the same doc.
        pages_by_source: dict[str, list[int]] = {}
        number_by_source: dict[str, int] = {}
        for entry in state["used_sources"]:
            source = entry["source"]
            number_by_source[source] = entry["number"]
            page = entry.get("page", -1)
            page_list = pages_by_source.setdefault(source, [])
            if page and page >= 0 and page not in page_list:
                page_list.append(page)

        for source, pages in sorted(pages_by_source.items(), key=lambda pair: number_by_source[pair[0]]):
            pages_suffix = f" Pg {', '.join(str(p) for p in sorted(pages))}" if pages else ""
            lines.append(f"[{number_by_source[source]}] {source}{pages_suffix}")

    # A document already listed under "Sources" shouldn't also show up here
    # just because another chunk happened to name-drop it.
    used_source_names = {entry["source"] for entry in state["used_sources"]}
    related_policies = [s for s in state["related_policies"] if s not in used_source_names]
    if related_policies:
        lines.append("")
        lines.append("Related policies (by document similarity):")
        for policy in related_policies:
            lines.append(f"- {policy}")

    return {"final_answer": "\n".join(lines)}


# --- 7. Build the graph --------------------------------------------------------
# StateGraph(ChatState) starts a new graph whose state follows the
# ChatState shape defined above.
#   - add_node(name, function)   registers a node under a name
#   - add_edge(from, to)         draws a straight arrow from one node to the next
#   - add_conditional_edges(from, router, {label: to, ...})
#                                after "from" runs, calls router(state) to get a
#                                label, then goes to whichever node that label maps to
#   - START / END                built-in markers for "graph entry" and "graph exit"
#   - compile()                  turns the graph definition into something runnable

def trim_history(chat_history: list[dict]) -> list[dict]:
    """Keep only the most recent MAX_HISTORY_MESSAGES messages.

    Shared by gui.py and the interactive loop below so both cap the amount
    of prior conversation fed back into the LLM the same way.
    """
    return chat_history[-MAX_HISTORY_MESSAGES:]


def build_graph():
    graph = StateGraph(ChatState)

    graph.add_node("query_planner", query_planner_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("retrieval_grader", retrieval_grader_node)
    graph.add_node("policy_dependency_mapper", policy_dependency_mapper_node)
    graph.add_node("answer_generator", answer_generator_node)
    graph.add_node("citation_formatter", citation_formatter_node)
    graph.add_node("out_of_scope_response", out_of_scope_response_node)

    graph.add_edge(START, "query_planner")
    graph.add_edge("query_planner", "retriever")
    graph.add_conditional_edges(
        "retriever",
        route_after_retrieval,
        {
            "in_scope": "retrieval_grader",
            "out_of_scope_response": "out_of_scope_response",
        },
    )
    graph.add_conditional_edges(
        "retrieval_grader",
        route_after_retrieval_grade,
        {
            "good": "answer_generator",
            "retry": "query_planner",
        },
    )
    graph.add_edge("answer_generator", "policy_dependency_mapper")
    graph.add_edge("policy_dependency_mapper", "citation_formatter")
    graph.add_edge("citation_formatter", END)
    graph.add_edge("out_of_scope_response", END)

    return graph.compile()


# --- 8. Interactive loop ----------------------------------------------------
# Keeps the process (and its cached model/collection/chunks) alive so you can
# ask multiple questions in a row without restarting the script. chat_history
# carries prior turns forward so follow-up questions ("what about its
# enforcement?") are understood in context, instead of each question being
# answered as if it were the first one asked.

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    app = build_graph()
    chat_history: list[dict] = []

    print("UN Policies ChatBot - type 'exit' or 'quit' to stop.\n")
    while True:
        query = input("Ask a question: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue

        result = app.invoke({
            "query": query,
            "chat_history": trim_history(chat_history),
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
        })

        print("\n" + result["final_answer"] + "\n")

        chat_history.append({"role": "user", "content": query})
        chat_history.append({"role": "assistant", "content": result["llm_answer"]})
