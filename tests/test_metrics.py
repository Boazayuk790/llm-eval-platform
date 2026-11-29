import pytest

from evalkit.metrics import exact_match, normalize, score_all, tfidf_cosine, token_f1


def test_normalize_strips_case_punctuation_articles():
    assert normalize("The Eiffel Tower!") == "eiffel tower"


def test_exact_match_ignores_case_and_punctuation():
    assert exact_match("Paris.", "paris") == 1.0
    assert exact_match("Lyon", "Paris") == 0.0


def test_token_f1_partial_overlap():
    assert token_f1("William Shakespeare wrote it", "William Shakespeare") == pytest.approx(2 / 3)


def test_token_f1_no_overlap_is_zero():
    assert token_f1("Lyon", "Paris") == 0.0


def test_cosine_identical_and_disjoint():
    assert tfidf_cosine("2", "2") == pytest.approx(1.0)
    assert tfidf_cosine("apple pie", "green tea") == 0.0


def test_empty_prediction_scores_zero():
    assert exact_match("", "Paris") == 0.0
    assert token_f1("", "Paris") == 0.0
    assert tfidf_cosine("", "Paris") == 0.0


def test_score_all_averages():
    result = score_all(["Paris", "Lyon"], ["Paris", "Paris"])
    assert result["count"] == 2
    assert result["accuracy"] == 0.5
    assert result["mean_f1"] == 0.5


def test_score_all_rejects_length_mismatch():
    with pytest.raises(ValueError):
        score_all(["a"], ["a", "b"])

def test_exact_match_handles_unicode_subscripts():
    assert exact_match("H\u2082O", "H2O") == 1.0
