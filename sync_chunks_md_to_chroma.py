"""
sync_chunks_md_to_chroma.py

Pushes hand-edited corrections from chunks.md back into Chroma.

chunks.md is a generated review dump (see ingestion.py) - editing it
directly does nothing on its own, because retrieval reads from the Chroma
collection, not the Markdown file (see fix_ocr_chunks.py's docstring). This
script closes that gap: it re-parses chunks.md, compares each chunk's text
against what's currently stored in Chroma under the same id, and for every
chunk where they differ, re-embeds the corrected text and upserts it into
Chroma under that same id - the same mechanism fix_ocr_chunks.py uses by
hand, just driven by a diff against the file instead of a typed-out
CORRECTIONS dict.

Usage:
    python sync_chunks_md_to_chroma.py            # dry run: report differences only
    python sync_chunks_md_to_chroma.py --apply     # also write the corrections to Chroma
"""

import argparse
import re
from pathlib import Path

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

BASE_DIR = Path(__file__).parent
MARKDOWN_PATH = BASE_DIR / "chunks.md"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "un_policies"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_HEADER_RE = re.compile(r"^## Chunk (?P<id>\S+)$")


def parse_chunks_md(path: Path) -> dict[str, str]:
    """Re-parse chunks.md back into {chunk_id: text}.

    Mirrors the block format ingestion.py's save_chunks_to_markdown writes:
    a "## Chunk <id>" header, three metadata lines, a blank line, the chunk
    text (however many lines), then a line that is just "---". Only relies
    on those fixed markers, so hand-edits to the text body itself don't
    confuse the parser - only edits to the header line or the "---"
    separators would.
    """
    lines = path.read_text(encoding="utf-8").splitlines()

    chunks: dict[str, str] = {}
    i = 0
    while i < len(lines):
        header_match = CHUNK_HEADER_RE.match(lines[i])
        if not header_match:
            i += 1
            continue

        chunk_id = header_match.group("id")
        # lines[i+1..i+3] are Source/Page/Headings, lines[i+4] is blank -
        # skip straight to the text that follows them.
        text_lines = []
        j = i + 5
        while j < len(lines) and lines[j].strip() != "---":
            text_lines.append(lines[j])
            j += 1

        # Trim the blank line(s) save_chunks_to_markdown pads the text with
        # before the "---" separator, without touching blank lines the user
        # may have intentionally left inside the text itself.
        while text_lines and text_lines[-1] == "":
            text_lines.pop()

        chunks[chunk_id] = "\n".join(text_lines)
        i = j + 1

    return chunks


def find_corrections(md_chunks: dict[str, str], collection) -> dict[str, str]:
    """Compare chunks.md text against what's currently stored in Chroma.

    Returns {chunk_id: corrected_text} for every id present in both places
    whose text differs. Warns (doesn't error) about ids that only exist on
    one side, since that points at chunks.md being out of sync with Chroma
    for reasons other than a text correction (e.g. ingestion.py re-run since
    the file was last hand-edited).
    """
    ids = list(md_chunks.keys())
    existing = collection.get(ids=ids, include=["documents"])
    stored_text_by_id = dict(zip(existing["ids"], existing["documents"]))

    missing_from_chroma = sorted(set(ids) - set(stored_text_by_id))
    if missing_from_chroma:
        preview = missing_from_chroma[:5]
        suffix = " ..." if len(missing_from_chroma) > 5 else ""
        print(f"WARNING: {len(missing_from_chroma)} id(s) in chunks.md not found in "
              f"Chroma (skipped): {preview}{suffix}")

    all_chroma_ids = set(collection.get(include=[])["ids"])
    missing_from_md = sorted(all_chroma_ids - set(ids))
    if missing_from_md:
        preview = missing_from_md[:5]
        suffix = " ..." if len(missing_from_md) > 5 else ""
        print(f"WARNING: {len(missing_from_md)} id(s) in Chroma not found in "
              f"chunks.md (left untouched): {preview}{suffix}")

    return {
        chunk_id: md_chunks[chunk_id]
        for chunk_id, stored_text in stored_text_by_id.items()
        if md_chunks[chunk_id] != stored_text
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                         help="write corrections to Chroma (default: dry run, report only)")
    args = parser.parse_args()

    print(f"Parsing {MARKDOWN_PATH} ...")
    md_chunks = parse_chunks_md(MARKDOWN_PATH)
    print(f"  -> {len(md_chunks)} chunks found")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    corrections = find_corrections(md_chunks, collection)

    if not corrections:
        print("\nNo differences found - chunks.md matches Chroma.")
        return

    print(f"\n{len(corrections)} chunk(s) differ from what's stored in Chroma:")
    for chunk_id in corrections:
        print(f"  - {chunk_id}")

    if not args.apply:
        print("\nDry run only - nothing was written. Re-run with --apply to push "
              "these corrections to Chroma.")
        return

    print("\nLoading embedding model...")
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    ids = list(corrections.keys())
    texts = [corrections[i] for i in ids]
    embeddings = embedder.embed_documents(texts)

    existing = collection.get(ids=ids, include=["metadatas"])
    metadata_by_id = dict(zip(existing["ids"], existing["metadatas"]))
    metadatas = [metadata_by_id[i] for i in ids]

    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    print(f"Applied {len(ids)} correction(s) to Chroma.")


if __name__ == "__main__":
    main()
