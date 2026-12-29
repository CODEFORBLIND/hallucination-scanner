# RAG Hallucination Scanner

A local-first, multi-document evaluation pipeline that routes queries across indexed PDFs, generates cited answers with **LLaMA-3**, and audits every atomic claim for factual grounding, source attribution, and out-of-domain abstention.

Unlike LLM-as-a-judge heuristics, verification runs entirely on local compute using hybrid retrieval (PostgreSQL `pgvector` + Full-Text Search), cross-encoder reranking, cosine similarity gating, and Natural Language Inference (NLI).

## Table of Contents
- [Architecture](#architecture)
- [Pipeline Stages & Verification Logic](#pipeline-stages--verification-logic)
- [Routing & Verification Parameters](#routing--verification-parameters)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Usage & CLI Flags](#usage--cli-flags)
- [Example Outputs](#example-outputs)
- [Phase 1 Calibration & Benchmarking](#phase-1-calibration--benchmarking)
- [Demo](#demo)

---

## Architecture

Each component in the pipeline has a dedicated role, ordered from fast broad retrieval to strict pair-wise verification:

| Component | Tool / Model | Role |
| :--- | :--- | :--- |
| **Vector & FTS Store** | PostgreSQL + `pgvector` (Podman, port `5433`) | Stores sentence chunks, `vector(384)` embeddings (HNSW cosine index), and auto-generated `tsvector` columns (GIN index). |
| **Embedder (Bi-Encoder)** | `sentence-transformers/all-MiniLM-L6-v2` | Maps sentences, prompts, and claims into a 384-dimensional vector space (truncates beyond 256 word pieces by default). |
| **Reranker (Cross-Encoder)** | `cross-encoder/ms-marco-MiniLM-L6-v2` | Jointly reads `(query, passage)` pairs to score relevance from `0.00` to `1.00` for document routing. |
| **Generator (LLM)** | `llama3` (via local Ollama) | Answers strictly from selected context windows using plain factual sentences with `[filename.pdf]` citations. |
| **NLI Verifier (Cross-Encoder)** | `cross-encoder/nli-deberta-v3-base` | Scores `(evidence, claim)` pairs across `entailment`, `neutral`, and `contradiction` (trained on SNLI and MultiNLI). |

---

## Pipeline Stages & Verification Logic

When running `scanner.py --prompt "..."`, each query passes through six stages:

1. **Sentence-Level Ingestion (`ingest.py`):** PDFs placed in `data/pdfs/` are split into ordered sentence chunks (`doc_name`, `sentence_index`, `content`), embedded with `all-MiniLM-L6-v2`, and bulk-inserted into `document_chunks` in PostgreSQL. Re-ingesting a file deletes old rows for that `doc_name` before inserting fresh chunks.
2. **Per-Document Hybrid Search + RRF (`core/vector_store.py`):** Rather than running one global search where a single long paper can crowd out others, Postgres retrieves the top `pool_per_doc` candidates **from each document separately** using both:
   - **Semantic Search:** `pgvector` cosine distance (`<=>`) backed by an HNSW index (`vector_cosine_ops`).
   - **Lexical Search:** PostgreSQL Full-Text Search (`to_tsvector` + `ts_rank`) backed by a GIN index using OR-joined query lexemes to catch exact terms, symbols, and acronyms.
   - **Reciprocal Rank Fusion (RRF, `k=60`):** Combines semantic and lexical rankings via `1.0 / (60 + rank)` per document, then attaches a 5-sentence generation window (`radius=2`) around each winning sentence.
3. **Cross-Encoder Reranking & Dynamic Score Gating:** `ms-marco-MiniLM-L6-v2` scores each candidate window against the query and retains the top `--top-per-doc` windows per document. Each document's routing score is its highest-scoring chunk:
   - Documents below `MIN_DOC_SCORE` (`0.25`) are filtered out.
   - Documents trailing the top-ranked document by more than `MAX_SCORE_GAP` (`0.25`) are filtered out.
   - If *all* documents score below `0.25`, the query is flagged as out-of-domain: `--strict-routing` skips generation and returns `ABSTAINED`, while default mode sends the top document as a `[FALLBACK]` context to test whether the LLM abstains.
4. **Controlled Generation:** `llama3` receives only the selected documents' grouped 5-sentence windows and is instructed to write plain, single-document factual sentences ending in `[filename.pdf]` citations (or plainly state when no document contains the answer).
5. **Atomic Claim Segmentation & Citation Parsing:** Raw output is split into atomic sentences. `CITATION_RE` extracts `[filename.pdf]` tags (including tags containing extra metadata inside brackets) and strips them before embedding so citations do not skew similarity or NLI scoring.
6. **Two-Stage Multi-Doc Audit & Abstention Check:**
   - **Cited-First Lookup:** For cited claims, Stage 1 searches `WHERE LOWER(doc_name) = LOWER(...)` first so distractor documents do not hijack verification. If the cited document fails to support the claim (or no citation was given), the verifier falls back to a global search across all documents to catch uncited claims and source misattributions.
   - **Stage 1 (Cosine Gate):** Rejects weak topic-only matches scoring below `THRESHOLD` (`0.60`), filtering out noise (such as `0.51`–`0.57` false-premise overlaps) before NLI runs.
   - **Stage 2 (NLI Cross-Encoder — Pass A & Pass B):** Uses tighter 3-sentence evidence windows (`radius=1`). **Pass A** batch-checks all candidate windows above `0.60` and picks the strongest entailment (`>= 0.50`). If no single window entails the claim, **Pass B** combines up to 3 top chunks **strictly within the same document** (truncated to `MAX_PREMISE_CHARS = 1500`) to verify single-document synthesis without allowing cross-document blends.
   - **Abstention Layer (`ABSTENTION_RE`):** Matches explicit document-level refusal phrases (such as `"not mentioned"` or `"does not contain"`) while avoiding generic `"does not"` so factual negations still undergo verification. Honest refusals on out-of-domain queries are reported as `ABSTAINED (Correct Refusal — Out-of-Domain Query)`.

---

## Routing & Verification Parameters

Configured at the top of `scanner.py`:

| Parameter | Default | Purpose |
| :--- | :--- | :--- |
| `THRESHOLD` | `0.60` | Minimum cosine similarity required for Stage 1 verification (raised from `0.50` after observing spurious matches at `0.51`–`0.57`). |
| `NLI_MIN_CONFIDENCE` | `0.50` | Minimum `entailment` probability from `nli-deberta-v3-base` to mark a claim `VERIFIED`. |
| `MAX_PREMISE_CHARS` | `1500` | Character cap on combined Pass B same-document premises. |
| `MIN_DOC_SCORE` | `0.25` | Minimum reranker score for a document to be treated as relevant. |
| `MAX_SCORE_GAP` | `0.25` | Maximum reranker score gap allowed below the top-ranked document. |
| `--per-doc-k` | `20` | Hybrid candidate pool pulled per document prior to reranking. |
| `--top-per-doc` | `5` | Top reranked 5-sentence windows kept per selected document. |

---

## Project Structure

```text
hallucination-scanner/
├── core/
│   ├── __init__.py
│   ├── embedder.py              # VectorEngine (all-MiniLM-L6-v2)
│   ├── math_engine.py           # NumPy L2-normalization & cosine similarity (Phase 1 / benchmark)
│   ├── nli_verifier.py          # NLIVerifier (cross-encoder/nli-deberta-v3-base)
│   ├── reranker.py              # Reranker (cross-encoder/ms-marco-MiniLM-L6-v2)
│   ├── text_processor.py        # NLTK sentence segmentation
│   └── vector_store.py          # PGVectorStore (pgvector + FTS + RRF + dynamic windows)
├── data/
│   ├── pdfs/                    # Local PDFs for multi-doc ingestion (gitignored)
│   ├── source_context.txt       # Phase 1 single-document knowledge base
│   ├── train_dataset.json       # Phase 1 calibration prompts (factual & adversarial)
│   ├── test_dataset.json        # Phase 1 holdout test set
│   └── train_results.json       # Exported Phase 1 F1 sweep ledger
├── llm/
│   └── generator.py             # Local Ollama LLaMA-3 interface
├── utils/
│   └── terminal_ui.py           # Formatted CLI headers
├── ingest.py                    # Multi-PDF ingestion script into PostgreSQL/pgvector
├── scanner.py                   # Phase 2 multi-doc CLI scanner & verification firewall
├── benchmark.py                 # Phase 1 cosine threshold calibration & grid sweep
├── .env                         # Local DATABASE_URL (gitignored)
└── requirements.txt             # Python dependencies
```

---

## Installation & Setup

### Prerequisites
- Python 3.9+ (note: Python 3.14 works, though PyTorch may print a non-fatal `torch.jit.script` `FutureWarning`)
- Podman (or Docker)
- Ollama running locally
- Git

### Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/CODEFORBLIND/hallucination-scanner.git](https://github.com/CODEFORBLIND/hallucination-scanner.git)
   cd hallucination-scanner
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Pull the local LLM:**
   ```bash
   ollama pull llama3
   ```

5. **Start PostgreSQL with `pgvector` in Podman (port `5433`):**
   ```bash
   podman volume create pgvector-data
   podman run -d --name hallucination-pgvector \
     -e POSTGRES_USER=postgres \
     -e POSTGRES_PASSWORD=change_me \
     -e POSTGRES_DB=hallucination_scanner \
     -p 5433:5432 \
     -v pgvector-data:/var/lib/postgresql/data \
     docker.io/pgvector/pgvector:pg17
   ```
   *(Use `podman start hallucination-pgvector` on subsequent sessions. On `pg18`/`pg19` images, mount the volume to `/var/lib/postgresql` instead of `/var/lib/postgresql/data`.)*

6. **Configure `.env` in the repo root:**
   ```env
   DATABASE_URL=postgresql://postgres:change_me@localhost:5433/hallucination_scanner
   ```
   `PGVectorStore` automatically runs `CREATE EXTENSION IF NOT EXISTS vector;` and creates the `document_chunks` table, HNSW vector index, generated `tsv` column, and GIN full-text index on first connection.

7. **Add PDFs and ingest:**
   Place your PDF files into `data/pdfs/` (this folder is gitignored to keep large binaries out of Git history) and run:
   ```bash
   python ingest.py
   ```

---

## Usage & CLI Flags

```bash
python scanner.py --prompt "<question>" [--per-doc-k 20] [--top-per-doc 5] [--strict-routing]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--prompt` | Required | Question to route and audit across all indexed documents. |
| `--per-doc-k` | `20` | Hybrid search candidates retrieved per document. |
| `--top-per-doc` | `5` | Reranked 5-sentence windows passed per selected document to `llama3`. |
| `--strict-routing` | Off | Skips LLM generation and abstains immediately if all documents score below `MIN_DOC_SCORE` (`0.25`). |

### Common Commands

```bash
# Multi-document / single-document grounded query
python scanner.py --prompt "Compare how DeBERTaV3 and the Transformer differ in architecture."

# Cross-document false-premise test
python scanner.py --prompt "Explain how DeBERTaV3 uses the RAG-Sequence loss function to train its dense passage retriever."

# Production mode: short-circuit out-of-domain queries before LLM generation
python scanner.py --strict-routing --prompt "How does LoRA reduce trainable parameters using low-rank matrix decomposition?"

# Benchmark mode: send fallback context to stress-test LLM abstention vs. hallucination
python scanner.py --prompt "How does LoRA reduce trainable parameters using low-rank matrix decomposition?"
```

---

## Example Outputs

### 1. Out-of-Domain Query with `--strict-routing` (Production Mode)
```text
=== Consulting All Documents (Hybrid Search + Reranking) ===
Documents consulted & routing decision:
- debertav3_paper.pdf: 0.01 [FILTERED OUT]
- rag_paper.pdf: 0.00 [FILTERED OUT]
- attention_paper.pdf: 0.00 [FILTERED OUT]
[ROUTING] All documents scored below 0.25 — query is out-of-domain. Skipping LLM generation.

=== Final Output ===
Status: ABSTAINED (No relevant documents found in knowledge base.)
```

### 2. Out-of-Domain Query in Fallback Mode (Benchmark Mode)
```text
=== Consulting All Documents (Hybrid Search + Reranking) ===
Documents consulted & routing decision:
- debertav3_paper.pdf: 0.01 [FALLBACK]
- rag_paper.pdf: 0.00 [FILTERED OUT]
- attention_paper.pdf: 0.00 [FILTERED OUT]
[ROUTING] All documents scored below 0.25 — query appears out-of-domain (fallback context sent).

=== Asking LLM: 'How does LoRA reduce trainable parameters using low-rank matrix decomposition?' ===
Raw Output:
LoRA is not mentioned in the context, so there is no information about how it reduces trainable parameters using low-rank matrix decomposition.

=== Stage 1 & 2: Multi-Doc Verification & Citation Audit ===
[Cos: 0.34 | NLI: CONTRADICTION (1.00)] LoRA is not mentioned in the context, so there is no information about how it reduces trainable parameters using low-rank matrix decomposition.
  -> Status: ABSTAINED (Correct Refusal — Out-of-Domain Query)
```

### 3. Cross-Document False-Premise Trap
```text
=== Consulting All Documents (Hybrid Search + Reranking) ===
Documents consulted & routing decision:
- debertav3_paper.pdf: 0.89 [SELECTED]
- rag_paper.pdf: 0.56 [FILTERED OUT]
- attention_paper.pdf: 0.00 [FILTERED OUT]

=== Stage 1 & 2: Multi-Doc Verification & Citation Audit ===
[Cos: 0.57 | NLI: CONTRADICTION (1.00)] DeBERTaV3 does not use the RAG-Sequence loss function to train its dense passage retriever.
  -> Status: HALLUCINATION DETECTED (Low Cosine: 0.57 < 0.6)
  -> Verified Source: debertav3_paper.pdf (chunk #67)
  -> Evidence: "Published as a conference paper at ICLR 2023 3 DEBERTAV3 This section describes DeBERTaV3, which improves DeBERTa by using the RTD training loss of Clark et al."
```
*Note: Raising `THRESHOLD` from `0.50` to `0.60` blocks weak topic-only overlaps (`0.51`–`0.57`) from triggering spurious NLI entailments on ungrounded negations while leaving headroom below verified claims (`0.67`–`0.97` observed across the test suite).*

---

## Phase 1 Calibration & Benchmarking

Phase 1 established the single-document cosine-only baseline (`data/source_context.txt`) using adversarial prompts designed to expose two failure modes: **blending** (right keywords, wrong fact) and the **honest penalty** (correct outside knowledge absent from the source document).

Using `benchmark.py` across a train/test split (`train_dataset.json` / `test_dataset.json`), the initial baseline threshold of `0.600` was tightened to `0.70` for pure cosine verification so ungrounded external facts (for example, calling Smriti Mandhana a batter when `source_context.txt` only listed her role as captain) would be flagged strictly.

In Phase 2, adding the DeBERTa-v3 NLI cross-encoder alongside cosine gating allowed lowering the Stage 1 cosine threshold to `0.60` while relying on NLI (`entailment >= 0.50`) to catch numeric and factual contradictions that cosine similarity alone misses.

```bash
python benchmark.py
```

---

## Demo

https://github.com/user-attachments/assets/78aeb152-49d5-4d56-af62-cf98d82ccc39
