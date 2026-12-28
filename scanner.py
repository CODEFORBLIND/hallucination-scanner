import os
import argparse
from core.embedder import VectorEngine
from core.text_processor import TextProcessor
from core.math_engine import SimilarityEngine
from core.nli_verifier import NLIVerifier
from llm.generator import LLMGenerator
from utils.terminal_ui import TerminalUI

THRESHOLD = 0.50


def main():
    parser = argparse.ArgumentParser(description="RAG Hallucination Scanner")
    parser.add_argument("--doc", type=str, required=True, help="Path to the source text file")
    parser.add_argument("--prompt", type=str, required=True, help="Question to ask the LLM")
    args = parser.parse_args()
    TerminalUI.print_header("RAG Hallucination Scanner Initialization")

    embedder = VectorEngine()
    text_processor = TextProcessor()
    llm = LLMGenerator(use_mock=False)
    math_engine = SimilarityEngine()
    nli_verifier = NLIVerifier()

    with open(args.doc, 'r', encoding='utf-8') as f:
        source_context = f.read()

    TerminalUI.print_header(f"Asking LLM: '{args.prompt}'")

    llm_response = llm.generate_answer(args.prompt, source_context)

    print(f"Raw Output:\n{llm_response}\n")
    TerminalUI.print_header("Running NLP Sentence Segmentation")
    context_sentences = text_processor.split_into_sentences(source_context)
    generated_sentences = text_processor.split_into_sentences(llm_response)
    print(f"Segmented context into {len(context_sentences)} atomic claims.")
    print(f"Segmented response into {len(generated_sentences)} atomic claims.")

    TerminalUI.print_header("Executing Vector Space Mapping")
    C_matrix = embedder.embed_sentences(context_sentences)
    S_matrix = embedder.embed_sentences(generated_sentences)
    print(f"Context Matrix Shape: {C_matrix.shape}")
    print(f"Response Matrix Shape: {S_matrix.shape}")

    TerminalUI.print_header("Stage 1: Computing Cosine Similarity Matrix")
    support_scores, best_indices = math_engine.compute_best_matches(S_matrix, C_matrix)

    TerminalUI.print_header("Stage 2: Running NLI Logical Verification")
    pairs = [
        (" ".join(context_sentences[max(0, idx - 1): idx + 2]), sentence)
        for idx, sentence in zip(best_indices, generated_sentences)
    ]
    nli_results = nli_verifier.verify_pairs(pairs)

    TerminalUI.print_header("Final Hallucination Audit")
    for sentence, score, idx, nli_res in zip(generated_sentences, support_scores, best_indices, nli_results):
        label = nli_res["label"]
        confidence = nli_res[label]

        if score < THRESHOLD:
            status = f"HALLUCINATION DETECTED (Low Cosine: {score:.2f} < {THRESHOLD})"
        elif label != "entailment":
            status = f"HALLUCINATION DETECTED (NLI: {label.upper()})"
        else:
            status = "VERIFIED"

        print(f"[Cos: {score:.2f} | NLI: {label.upper()} ({confidence:.2f})] {sentence}")
        print(f"  -> Status: {status}")
        print(f"  -> Closest Source: \"{context_sentences[idx]}\"\n")
    print("\n")


if __name__ == "__main__":
    main()
