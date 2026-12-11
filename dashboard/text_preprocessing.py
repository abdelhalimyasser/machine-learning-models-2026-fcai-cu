"""Arabic NLP preprocessing matching 01_data_preprocessing.ipynb and 03_nlp_preprocessing.ipynb."""

from __future__ import annotations

import functools
import re
from html.parser import HTMLParser

import nltk
import spacy
from nltk.corpus import stopwords

EXTRA_STOPWORDS = frozenset({"اليوم", "خلال", "وذلك", "ضمن", "محمد", "احمد"})


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(self._parts)


def clean_text_pipeline(text: str) -> str:
    """Strip HTML tags, URLs, punctuation, and extra whitespace matching 01_data_preprocessing.ipynb."""
    parser = _HTMLTextExtractor()
    parser.feed(str(text))
    parser.close()
    cleaned = parser.get_text()
    cleaned = re.sub(r"http\S+|[^\w\s]", "", cleaned)
    return " ".join(cleaned.split())


def normalize_arabic(text: str) -> str:
    """Apply exact Arabic normalization and letter-separation rules from 03_nlp_preprocessing.ipynb."""
    text = str(text)
    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[^\u0621-\u064Aa-zA-Z\s]", " ", text)
    text = re.sub(r"([\u0621-\u064A])([a-zA-Z])", r"\1 \2", text)
    text = re.sub(r"([a-zA-Z])([\u0621-\u064A])", r"\1 \2", text)
    text = re.sub(r"نوفمبر", "", text)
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
    """Filter normalized NLTK Arabic stopwords and notebook extra stopwords."""
    arabic_stopwords = get_arabic_stopwords()
    return [
        token for token in tokens
        if token not in arabic_stopwords and token not in EXTRA_STOPWORDS
    ]


def preprocess_text(text: str) -> str:
    """Run full 01 + 03 non-stemmed Arabic preprocessing pipeline for inference."""
    cleaned = clean_text_pipeline(text)
    normalized = normalize_arabic(cleaned)
    if not normalized:
        return ""
    doc = get_arabic_nlp()(normalized)
    tokens = [token.text for token in doc if not token.is_space]
    return " ".join(remove_stopwords(tokens))
