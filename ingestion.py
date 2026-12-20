"""
ingestion.py

Simple ingestion pipeline for the UN Policies ChatBot:

  PDFs ("UN docs/") -> Docling (extract + chunk) -> chunks.md
                                                   -> Chroma vector store

Retrieval / question-answering is handled elsewhere. This file only
prepares the data.

Usage:
    python ingestion.py
"""

from pathlib import Path

import chromadb
import numpy as np
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from langchain_huggingface import HuggingFaceEmbeddings

# --- Settings -------------------------------------------------------------

# The current directory extracted. If file is run from any other folder it will stil fetch properly
BASE_DIR = Path(__file__).parent
# Document files and sample files created for storage of chunks.
PDF_DIR = BASE_DIR / "UN docs"
MARKDOWN_OUTPUT = BASE_DIR / "chunks.md"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "un_policies"
# Separate collection, same Chroma store: one centroid vector per source
# document (the average of that document's chunk embeddings), not chunks -
# keeping it apart from COLLECTION_NAME means it's never picked up by the
# chunk-level semantic/keyword search in retrieval.py's retriever_node.
# retrieval.py's policy_dependency_mapper_node reads these to find documents
# related to whichever ones an answer actually cited.
CENTROID_COLLECTION_NAME = "un_policies_centroids"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --- Step 1: Docling extracts + chunks each PDF ---------------------------

def chunk_pdf(converter: DocumentConverter, chunker: HybridChunker, pdf_path: Path) -> list[dict]:
    """Convert one PDF into a list of chunk dicts with text + metadata."""
    result = converter.convert(str(pdf_path))
    doc = result.document

    chunks = []
    for i, chunk in enumerate(chunker.chunk(doc)):
        text = chunker.contextualize(chunk)
        headings = getattr(chunk.meta, "headings", None) or []

        # Docling attaches a page number to each source item behind a chunk.
        # Take the first one found; leave it as None if none is available.
        page_number = None
        for item in getattr(chunk.meta, "doc_items", None) or []:
            prov = getattr(item, "prov", None) or []
            if prov:
                page_number = prov[0].page_no
                break

        chunks.append({
            "id": f"{pdf_path.stem}-{i}",
            "source": pdf_path.name,
            "page": page_number,
            "headings": headings,
            "text": text,
        })
    return chunks


def chunk_all_pdfs(pdf_dir: Path) -> list[dict]:
    """Run Docling extraction + chunking over every PDF in pdf_dir."""
    converter = DocumentConverter()
    chunker = HybridChunker()

    all_chunks = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        print(f"Processing {pdf_path.name} ...")
        try:
            chunks = chunk_pdf(converter, chunker, pdf_path)
            all_chunks.extend(chunks)
            print(f"  -> {len(chunks)} chunks")
        except Exception as exc:  # one bad PDF should not stop the whole run
            print(f"  !! failed to process {pdf_path.name}: {exc}")
    return all_chunks


# --- Step 2: Save chunks to a Markdown file -------------------------------

def save_chunks_to_markdown(chunks: list[dict], output_path: Path) -> None:
    """Write every chunk to one Markdown file so they can be reviewed by eye."""
    lines = ["# Ingested Chunks\n"]
    for chunk in chunks:
        heading_path = " > ".join(chunk["headings"]) if chunk["headings"] else "(no heading)"
        lines.append(f"## Chunk {chunk['id']}")
        lines.append(f"- **Source:** {chunk['source']}")
        lines.append(f"- **Page:** {chunk['page']}")
        lines.append(f"- **Headings:** {heading_path}")
        lines.append("")
        lines.append(chunk["text"])
        lines.append("\n---\n")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(chunks)} chunks to {output_path}")


# --- Step 3: Embed chunks and store them in Chroma ------------------------

def store_chunks_in_chroma(chunks: list[dict], persist_dir: Path, collection_name: str) -> list[list[float]]:
    """Turn each chunk's text into an embedding and store it (with metadata) in Chroma.

    Returns the embeddings (same order as chunks) so store_document_centroids
    can reuse them instead of re-embedding everything a second time.
    """
    print("Loading embedding model...")
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_documents(texts)

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(collection_name)

    # upsert (not add) so re-running the script after edits doesn't error
    # out on duplicate ids.
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": chunk["source"],
                # Chroma metadata values must be str/int/float/bool, not None.
                "page": chunk["page"] if chunk["page"] is not None else -1,
                "headings": " > ".join(chunk["headings"]),
            }
            for chunk in chunks
        ],
    )
    print(f"Stored {collection.count()} chunks in Chroma collection '{collection_name}'")
    return embeddings


# --- Step 4: Compute + store per-document centroids ------------------------

def store_document_centroids(
    chunks: list[dict], embeddings: list[list[float]], persist_dir: Path, collection_name: str
) -> None:
    """Average each document's chunk embeddings into one centroid vector per
    source document, then store those in their own Chroma collection, keyed
    by source filename (one row per document, not per chunk).
    """
    vectors_by_source: dict[str, list[list[float]]] = {}
    for chunk, embedding in zip(chunks, embeddings):
        vectors_by_source.setdefault(chunk["source"], []).append(embedding)

    sources = sorted(vectors_by_source)
    centroids = [np.mean(vectors_by_source[source], axis=0).tolist() for source in sources]

    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(collection_name)
    collection.upsert(
        ids=sources,
        documents=sources,
        embeddings=centroids,
        metadatas=[{"source": source} for source in sources],
    )
    print(f"Stored {collection.count()} document centroids in Chroma collection '{collection_name}'")


# --- Run the full pipeline -------------------------------------------------

def main() -> None:
    chunks = chunk_all_pdfs(PDF_DIR)
    if not chunks:
        print(f"No chunks were created — check that PDFs exist in {PDF_DIR}")
        return

    save_chunks_to_markdown(chunks, MARKDOWN_OUTPUT)
    embeddings = store_chunks_in_chroma(chunks, CHROMA_DIR, COLLECTION_NAME)
    store_document_centroids(chunks, embeddings, CHROMA_DIR, CENTROID_COLLECTION_NAME)


if __name__ == "__main__":
    main()
