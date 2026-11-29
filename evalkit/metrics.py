import re
import unicodedata
import string
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as _cosine


def normalize(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def token_f1(prediction: str, reference: str) -> float:
    """Word-overlap F1 between one answer and its reference."""
    pred = normalize(prediction).split()
    ref = normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def tfidf_cosine(prediction: str, reference: str) -> float:
    """Cosine similarity of TF-IDF vectors for the two answers."""
    a, b = normalize(prediction), normalize(reference)
    if not a or not b:
        return 0.0
    try:
        matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform([a, b])
    except ValueError:
        return 0.0
    return float(_cosine(matrix[0], matrix[1])[0][0])


def score_all(predictions: list[str], references: list[str]) -> dict:
    n = len(references)
    if n == 0 or len(predictions) != n:
        raise ValueError("predictions and references must be non-empty and equal length")
    pairs = list(zip(predictions, references))
    return {
        "count": n,
        "accuracy": sum(exact_match(p, r) for p, r in pairs) / n,
        "mean_f1": sum(token_f1(p, r) for p, r in pairs) / n,
        "mean_cosine": sum(tfidf_cosine(p, r) for p, r in pairs) / n,
    }