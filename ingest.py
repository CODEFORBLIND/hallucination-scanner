import os
import re
import argparse
import pymupdf
from core.embedder import VectorEngine
from core.text_processor import TextProcessor
from core.vector_store import PGVectorStore

def extract_pdf_text(filepath: str) -> str:
    """Extracts text from all pages of a PDF and fixes common line-wrap artifacts."""
    pages_text = []
    with pymupdf.open(filepath) as doc:
        for page in doc:
            text = page.get_text("text")
            if text:
                pages_text.append(text)

    # Strip NUL bytes (0x00) that PostgreSQL TEXT columns reject
    raw_text = "\n".join(pages_text).replace("\x00", "")
    # Rejoin words split across lines with hyphens (e.g., "trans-\nformer" -> "transformer")
    raw_text = re.sub(r"-\s*\n\s*", "", raw_text)
    # Collapse single line breaks inside paragraphs into spaces, keeping blank-line paragraph breaks
    raw_text = re.sub(r"(?<!\n)\n(?!\n)", " ", raw_text)
    # Normalize extra whitespace
    raw_text = re.sub(r"[ \t]+", " ", raw_text)
    return raw_text.strip()


def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        return extract_pdf_text(filepath)
    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    raise ValueError(f"Unsupported file type: {ext}")


def ingest_file(filepath: str, embedder: VectorEngine, processor: TextProcessor, store: PGVectorStore):
    doc_name = os.path.basename(filepath)
    print(f"\n[EXTRACT] Reading {doc_name}...")
    raw_text = extract_text(filepath)

    sentences = processor.split_into_sentences(raw_text)
    # Drop noisy 1-2 word PDF fragments (headers, page numbers, isolated labels)
    sentences = [s for s in sentences if len(s.split()) >= 4]

    if not sentences:
        print(f"[SKIP] No usable sentences extracted from {doc_name}")
        return

    print(f"[EMBED] Encoding {len(sentences)} atomic claims for {doc_name}...")
    embeddings = embedder.embed_sentences(sentences)
    count = store.upsert_document(doc_name, sentences, embeddings)
    print(f"[INGESTED] {doc_name}: {count} atomic claims stored in pgvector.")


def main():
    parser = argparse.ArgumentParser(description="Ingest PDF and TXT documents into pgvector")
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to a .pdf/.txt file or a directory containing them",
    )
    args = parser.parse_args()

    embedder = VectorEngine()
    processor = TextProcessor()
    store = PGVectorStore()

    supported = (".pdf", ".txt")
    try:
        if os.path.isdir(args.path):
            files = [
                os.path.join(args.path, fname)
                for fname in sorted(os.listdir(args.path))
                if fname.lower().endswith(supported)
            ]
            if not files:
                print(f"[WARN] No .pdf or .txt files found in {args.path}")
                return
            for filepath in files:
                ingest_file(filepath, embedder, processor, store)
        else:
            ingest_file(args.path, embedder, processor, store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
