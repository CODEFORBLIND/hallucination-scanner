import torch
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        print(f"[SYSTEM] Booting Cross-Encoder Reranker: {model_name}...")
        self.model = CrossEncoder(model_name, activation_fn=torch.nn.Sigmoid())
        print("[SYSTEM] Reranker Online.")

    def rerank(self, query: str, candidates: list[dict], top_per_doc: int = 3) -> list[dict]:
        """Scores (query, title + 3-sentence window) jointly and deduplicates nearby chunks per doc."""
        if not candidates:
            return []

        pairs = [
            (query, f"{c.get('doc_title', c['doc_name'])} | {c['window']}")
            for c in candidates
        ]
        scores = self.model.predict(pairs)

        for cand, score in zip(candidates, scores):
            cand["rerank_score"] = float(score)

        by_doc: dict[str, list[dict]] = {}
        for cand in candidates:
            by_doc.setdefault(cand["doc_name"], []).append(cand)

        kept = []
        for doc_name, items in by_doc.items():
            items.sort(key=lambda x: x["rerank_score"], reverse=True)
            picked = []
            for item in items:
                # Avoid wasting slots on overlapping neighbor windows from the same section
                if any(abs(p["sentence_index"] - item["sentence_index"]) <= 1 for p in picked):
                    continue
                picked.append(item)
                if len(picked) >= top_per_doc:
                    break
            kept.extend(picked)

        kept.sort(key=lambda x: x["rerank_score"], reverse=True)
        return kept
