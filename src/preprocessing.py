"""Text normalization shared by training and inference."""
from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


@lru_cache(maxsize=1)
def _resources() -> tuple[set[str], PorterStemmer]:
    """Load English stopwords and initialize the Porter stemmer."""
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
        except Exception as exc:  # pragma: no cover - network-dependent fallback
            raise RuntimeError(
                "NLTK English stopwords are missing. Run "
                "'python -m nltk.downloader stopwords' and restart the app."
            ) from exc
    return words, PorterStemmer()


def preprocess_text(text: str) -> str:
    """Apply the text normalization used by the project notebook."""
    if not isinstance(text, str):
        raise TypeError("News text must be a string.")

    normalized = text.lower()
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"<.*?>", " ", normalized)
    normalized = re.sub(r"[^a-z\s]", " ", normalized)

    stop_words, stemmer = _resources()
    tokens = [
        stemmer.stem(token)
        for token in normalized.split()
        if token not in stop_words and len(token) > 1
    ]
    return " ".join(tokens)
