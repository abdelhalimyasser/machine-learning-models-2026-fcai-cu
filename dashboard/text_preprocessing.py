"""Arabic NLP preprocessing matching notebooks/c_text_classification/03_nlp_preprocessing.ipynb."""

from __future__ import annotations

import functools
import re

import nltk
import spacy
from nltk.corpus import stopwords


def normalize_arabic(text: str) -> str:
    """Apply exact Arabic normalization, cleaning, and token-level filtering rules."""
    text = str(text)

    # Remove Tashkeel
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)

    # Normalize 'ا'
    text = re.sub(r"[أإآٱ]", "ا", text)

    # Normalize 'ى'
    text = re.sub(r"ى", "ي", text)

    # Normalize 'ة'
    text = re.sub(r"ة", "ه", text)

    # Keep Arabic letters, Arabic/English digits and spaces
    text = re.sub(
        r"[^\u0621-\u064A\u0660-\u0669\u06F0-\u06F9\d\s]",
        " ",
        text,
    )

    # Remove 'نوفمبر' from all text as it is too much repeated
    text = re.sub(r"نوفمبر", "", text)

    # Remove '2026' from all text as it is too much repeated
    text = re.sub(r"2026", "", text)

    # Remove extra spaces
    return re.sub(r"\s+", " ", text).strip()


@functools.lru_cache(maxsize=1)
def get_arabic_stopwords() -> frozenset[str]:
    """Load and normalize NLTK Arabic stopwords (downloading once if absent)."""
    try:
        raw_words = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        raw_words = stopwords.words("arabic")

    return frozenset(normalize_arabic(word) for word in raw_words)


@functools.lru_cache(maxsize=1)
def get_arabic_nlp():
    """Return a cached blank spaCy Arabic tokenizer."""
    return spacy.blank("ar")


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter normalized Arabic stopwords from a list of tokens."""
    arabic_stopwords = get_arabic_stopwords()
    return [token for token in tokens if token not in arabic_stopwords]


def preprocess_text(text: str) -> str:
    """Preprocess an Arabic news summary without stemming for inference."""
    normalized = normalize_arabic(text)
    if not normalized:
        return ""

    nlp = get_arabic_nlp()
    doc = nlp(normalized)
    tokens = [token.text for token in doc if not token.is_space]
    tokens = remove_stopwords(tokens)
    return " ".join(tokens)
