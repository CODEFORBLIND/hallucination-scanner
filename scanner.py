import re
import argparse
from core.embedder import VectorEngine
from core.text_processor import TextProcessor
from core.nli_verifier import NLIVerifier
from core.vector_store import PGVectorStore
from core.reranker import Reranker
from llm.generator import LLMGenerator
from utils.terminal_ui import TerminalUI

THRESHOLD = 0.60
NLI_MIN_CONFIDENCE = 0.50
MAX_PREMISE_CHARS = 1500
MIN_DOC_SCORE = 0.25
MAX_SCORE_GAP = 0.25
CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+\.(?:pdf|txt))[^\]]*\]", re.IGNORECASE)
ABSTENTION_RE = re.compile(
    r"\b("
    r"does not mention|do not mention|not mentioned|"
    r"does not contain|do not contain|not contained|"
    r"none of the (?:provided )?documents|"
    r"no information (?:is )?(?:provided|found|available)|"
    r"not (?:discussed|covered|specified|addressed) in (?:this|the) (?:document|documents|context)"
    r")\b",
    re.IGNORECASE,
)


def format_grouped_context(
    reranked_chunks: list[dict],
) -> tuple[str, list[tuple[str, float, bool]], bool]:
    """Groups reranked windows by source document and filters out clearly lower-scoring distractor docs."""
    grouped: dict[str, dict] = {}
    for c in reranked_chunks:
        doc = c["doc_name"]
        entry = grouped.setdefault(
            doc, {"title": c.get("doc_title", doc), "max_score": c["rerank_score"], "chunks": []}
        )
        entry["max_score"] = max(entry["max_score"], c["rerank_score"])
        entry["chunks"].append(c)

    ordered = sorted(grouped.items(), key=lambda kv: kv[1]["max_score"], reverse=True)
    if not ordered:
        return "", [], False

    top_score = ordered[0][1]["max_score"]
    has_relevant_docs = top_score >= MIN_DOC_SCORE
    sections = []
    summary = []

    for doc_name, info in ordered:
        score = info["max_score"]
        keep = (score >= MIN_DOC_SCORE) and ((top_score - score) <= MAX_SCORE_GAP)
        summary.append((doc_name, score, keep))
        if not keep:
            continue

        passages = "\n".join(
            f"  - (chunk #{ch['sentence_index']}, rel {ch['rerank_score']:.2f}): {ch['window']}"
            for ch in info["chunks"]
        )
        sections.append(
            f"=== DOCUMENT: {doc_name} (opening: \"{info['title']}\") ===\n{passages}"
        )

    # Fallback if every document scored below MIN_DOC_SCORE (so LLM can still abstain cleanly)
    if not sections:
        doc_name, info = ordered[0]
        summary[0] = (doc_name, info["max_score"], True)
        passages = "\n".join(
            f"  - (chunk #{ch['sentence_index']}, rel {ch['rerank_score']:.2f}): {ch['window']}"
            for ch in info["chunks"]
        )
        sections.append(
            f"=== DOCUMENT: {doc_name} (opening: \"{info['title']}\") ===\n{passages}"
        )

    return "\n\n".join(sections), summary, has_relevant_docs


def strip_citations(sentence: str) -> tuple[str, list[str]]:
    cited = [m.lower() for m in CITATION_RE.findall(sentence)]
    cleaned = CITATION_RE.sub("", sentence)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()
    return cleaned, cited


def verify_claim_multi_doc(claim: str, top_matches: list[dict], nli_verifier: NLIVerifier) -> tuple[dict, dict]:
    """
    Pass A: batch-check all candidate 3-sentence windows (above THRESHOLD), not just top_matches[0].
    Pass B: if none entail individually, check combined top chunks strictly within each single document.
    """
    eligible = [m for m in top_matches if m["similarity"] >= THRESHOLD] or top_matches[:1]
    pass_a_results = nli_verifier.verify_pairs([(m["nli_window"], claim) for m in eligible])

    # Return the highest-confidence entailed window if any candidate supports the claim
    entailed = [
        (m, res)
        for m, res in zip(eligible, pass_a_results)
        if res["label"] == "entailment" and res["entailment"] >= NLI_MIN_CONFIDENCE
    ]
    if entailed:
        entailed.sort(key=lambda pair: pair[1]["entailment"], reverse=True)
        return entailed[0]

    # Pass B: multi-chunk synthesis strictly within a single document
    by_doc: dict[str, list[dict]] = {}
    for m in eligible:
        by_doc.setdefault(m["doc_name"], []).append(m)

    candidate_pairs = []
    candidate_meta = []
    for doc_name, doc_hits in by_doc.items():
        if len(doc_hits) < 2:
            continue
        doc_hits_sorted = sorted(doc_hits[:3], key=lambda x: x["sentence_index"])
        combined_premise = " ... ".join(h["closest_sentence"] for h in doc_hits_sorted)[:MAX_PREMISE_CHARS]
        rep_hit = max(doc_hits[:3], key=lambda x: x["similarity"])
        candidate_pairs.append((combined_premise, claim))
        candidate_meta.append(
            {
                "doc_name": doc_name,
                "sentence_index": rep_hit["sentence_index"],
                "closest_sentence": " | ".join(h["closest_sentence"] for h in doc_hits_sorted),
                "similarity": rep_hit["similarity"],
                "nli_window": combined_premise,
            }
        )

    if candidate_pairs:
        extra_results = nli_verifier.verify_pairs(candidate_pairs)
        for meta, nli_res in zip(candidate_meta, extra_results):
            if nli_res["label"] == "entailment" and nli_res["entailment"] >= NLI_MIN_CONFIDENCE:
                return meta, nli_res

    return eligible[0], pass_a_results[0]


def main():
    parser = argparse.ArgumentParser(description="Auto-Routed Multi-Document RAG Hallucination Scanner")
    parser.add_argument("--prompt", type=str, required=True, help="Question to ask across all indexed documents")
    parser.add_argument("--per-doc-k", type=int, default=20, help="Hybrid candidates pulled from each document")
    parser.add_argument("--top-per-doc", type=int, default=5, help="Reranked windows kept per document for LLM")
    parser.add_argument(
        "--strict-routing",
        action="store_true",
        help="Skip LLM generation and abstain immediately if all documents score below MIN_DOC_SCORE",
    )
    args = parser.parse_args()

    TerminalUI.print_header("RAG Hallucination Scanner Initialization")
    embedder = VectorEngine()
    reranker = Reranker()
    processor = TextProcessor()
    llm = LLMGenerator(use_mock=False)
    nli_verifier = NLIVerifier()
    store = PGVectorStore()

    try:
        # 1. Consult every document via Hybrid Search (pgvector + Postgres FTS + RRF)
        TerminalUI.print_header("Consulting All Documents (Hybrid Search + Reranking)")
        prompt_embedding = embedder.embed_sentences([args.prompt])[0]
        candidates = store.retrieve_hybrid_per_document(
            args.prompt, prompt_embedding, per_doc_k=args.per_doc_k
        )
        if not candidates:
            print("[ERROR] No documents found in pgvector. Run ingest.py first.")
            return

        reranked = reranker.rerank(args.prompt, candidates, top_per_doc=args.top_per_doc)
        grouped_context, doc_summary, has_relevant_docs = format_grouped_context(reranked)

        print("Documents consulted & routing decision:")
        for doc_name, max_score, kept in doc_summary:
            if not has_relevant_docs:
                tag = "FILTERED OUT" if args.strict_routing else "FALLBACK" if kept else "FILTERED OUT"
            else:
                tag = "SELECTED" if kept else "FILTERED OUT"
            print(f"  - {doc_name}: {max_score:.2f} [{tag}]")

        if not has_relevant_docs:
            if args.strict_routing:
                print(
                    f"[ROUTING] All documents scored below {MIN_DOC_SCORE:.2f} — "
                    "query is out-of-domain. Skipping LLM generation."
                )
                TerminalUI.print_header("Final Output")
                print("Status: ABSTAINED (No relevant documents found in knowledge base.)")
                return
            print(
                f"[ROUTING] All documents scored below {MIN_DOC_SCORE:.2f} — "
                "query appears out-of-domain (fallback context sent)."
            )

        # 2. Ask LLM to pick the right source internally and cite it in brackets
        routed_prompt = (
            f"Question: {args.prompt}\n\n"
            "Instructions:\n"
            "1. Answer directly using ONLY plain factual sentences. Do NOT repeat the question, do NOT write phrases like 'Reviewing the documents' or 'According to this document', and do NOT add a final summary sentence.\n"
            "2. Keep each sentence about ONE document only—do not combine facts from two different documents in the same sentence.\n"
            "3. Never use a filename as part of the grammar (e.g., do NOT write 'is described in [file.pdf]'). Instead, place the exact filename in brackets strictly at the end of the sentence, e.g., '...uses 8 attention heads [attention_paper.pdf].'\n"
            "4. If none of the documents contain the answer, state that plainly in one sentence."
        )
        TerminalUI.print_header(f"Asking LLM: '{args.prompt}'")
        raw_output = llm.generate_answer(routed_prompt, grouped_context)
        print(f"Raw Output:\n{raw_output}\n")

        # 3. Split claims (preserving any [doc.pdf] tag for citation auditing)
        TerminalUI.print_header("Running NLP Sentence Segmentation")
        raw_sentences = processor.split_into_sentences(raw_output)
        parsed_claims = []
        for s in raw_sentences:
            cleaned, cited = strip_citations(s)
            if len(cleaned.split()) >= 3:
                parsed_claims.append((cleaned, cited))

        print(f"Segmented response into {len(parsed_claims)} atomic claims.")
        if not parsed_claims:
            return

        clean_texts = [c[0] for c in parsed_claims]
        response_embeddings = embedder.embed_sentences(clean_texts)

        # 4. Stage 1 & Stage 2: Cited-first verification with global fallback
        TerminalUI.print_header("Stage 1 & 2: Multi-Doc Verification & Citation Audit")
        for (claim, cited_docs), emb in zip(parsed_claims, response_embeddings):
            match, nli_res = None, None

            # Check cited document(s) first so distractor docs don't hijack Stage 1
            for cited in cited_docs:
                cited_matches = store.search_top_matches_with_windows(emb, top_k=6, doc_name=cited)
                if cited_matches:
                    c_match, c_nli = verify_claim_multi_doc(claim, cited_matches, nli_verifier)
                    if (
                        c_match["similarity"] >= THRESHOLD
                        and c_nli["label"] == "entailment"
                        and c_nli["entailment"] >= NLI_MIN_CONFIDENCE
                    ):
                        match, nli_res = c_match, c_nli
                        break

            # Fallback: global search across all documents (catches uncited claims & misattributions)
            if match is None:
                top_matches = store.search_top_matches_with_windows(emb, top_k=8)
                match, nli_res = verify_claim_multi_doc(claim, top_matches, nli_verifier)

            score = match["similarity"]
            label = nli_res["label"]
            confidence = nli_res[label]

            if ABSTENTION_RE.search(claim):
                if not has_relevant_docs:
                    status = "ABSTAINED (Correct Refusal — Out-of-Domain Query)"
                else:
                    status = "ABSTAINED (LLM Refused Despite Relevant Context)"
            elif score < THRESHOLD:
                status = f"HALLUCINATION DETECTED (Low Cosine: {score:.2f} < {THRESHOLD})"
            elif label != "entailment" or confidence < NLI_MIN_CONFIDENCE:
                status = f"HALLUCINATION DETECTED (NLI: {label.upper()})"
            elif cited_docs and match["doc_name"].lower() not in cited_docs:
                status = (
                    f"HALLUCINATION DETECTED (Source Misattribution: "
                    f"cited {', '.join(cited_docs)}, matched {match['doc_name']})"
                )
            else:
                status = "VERIFIED"

            cited_str = f" | Cited: {', '.join(cited_docs)}" if cited_docs else ""
            print(f"[Cos: {score:.2f} | NLI: {label.upper()} ({confidence:.2f}){cited_str}] {claim}")
            print(f"  -> Status: {status}")
            if not status.startswith("ABSTAINED"):
                print(f"  -> Verified Source: {match['doc_name']} (chunk #{match['sentence_index']})")
                print(f"  -> Evidence: \"{match['closest_sentence']}\"\n")
            else:
                print()
    finally:
        store.close()


if __name__ == "__main__":
    main()
