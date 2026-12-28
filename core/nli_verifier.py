import numpy as np
from sentence_transformers import CrossEncoder


class NLIVerifier:
    LABEL_MAPPING = ["contradiction", "entailment", "neutral"]

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        print(f"[SYSTEM] Booting NLI Cross-Encoder: {model_name}...")
        self.model = CrossEncoder(model_name)
        print("[SYSTEM] NLI Verifier Online.")

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)

    def verify_pairs(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """
        Args:
            pairs: list of (premise_source_sentence, hypothesis_llm_claim)
        Returns:
            list of dicts with predicted label and entailment/contradiction/neutral probabilities
        """
        if not pairs:
            return []

        logits = self.model.predict(pairs)
        probs = self._softmax(np.atleast_2d(logits))

        results = []
        for row in probs:
            pred_idx = int(np.argmax(row))
            results.append({
                "label": self.LABEL_MAPPING[pred_idx],
                "contradiction": float(row[0]),
                "entailment": float(row[1]),
                "neutral": float(row[2]),
            })
        return results


if __name__ == "__main__":
    verifier = NLIVerifier()
    test_pairs = [
        (
            "On the same day as the Sonnet 5 launch, a US export-control suspension on Claude Fable 5 that had been in place since June 12, 2026, was lifted for all customers.",
            "The US imposed an export-control suspension on Claude Fable 5, which was lifted on August 31, 2026, due to concerns about its potential use or implications on national security."
        ),
        (
            "Vera Rubin entered full production at GTC Taipei on June 1, 2026.",
            "Vera Rubin began full production on June 1, 2026 at GTC Taipei."
        ),
    ]
    for (src, claim), res in zip(test_pairs, verifier.verify_pairs(test_pairs)):
        print(f"\nClaim: {claim}")
        print(f"Verdict: {res['label'].upper()} (entail={res['entailment']:.2f}, contra={res['contradiction']:.2f}, neutral={res['neutral']:.2f})")
