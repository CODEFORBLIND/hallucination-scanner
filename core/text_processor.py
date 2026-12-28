import nltk
import re
from nltk.tokenize import sent_tokenize

def _ensure_punkt_downloaded():
    """Ensures sentence boundary models are present in the local cache."""
    try:
        nltk.data.find('tokenizers/punkt')
    except (LookupError, OSError):  
        nltk.download('punkt', quiet=True)
        
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except (LookupError, OSError):  
        nltk.download('punkt_tab', quiet=True)

class TextProcessor:
    def __init__(self):
        _ensure_punkt_downloaded()

    @staticmethod
    def split_into_sentences(text: str) -> list[str]:
        """
        Splits raw text into individual atomic sentence claims.
        Handles newlines, strips markdown bullets, and removes empty strings.
        """
        sentences = []
        for line in text.splitlines():
            cleaned = re.sub(r"^\s*[-*•]\s+", "", line).strip()
            if cleaned:
                sentences.extend(s.strip() for s in sent_tokenize(cleaned) if s.strip())
        return sentences


if __name__ == "__main__":
    processor = TextProcessor()
    
    sample_text = (
        "Database node-01 crashed at 02:14 UTC. The outage was traced to an OOM killer event. "
        "Dr. Smith verified the heap allocation exceeded 64GB."
    )
    
    sentences = processor.split_into_sentences(sample_text)
    print("\n--- Text Processor Test ---")
    print(f"Extracted {len(sentences)} atomic sentences:")
    for idx, sentence in enumerate(sentences, 1):
        print(f"  [{idx}] {sentence}")
