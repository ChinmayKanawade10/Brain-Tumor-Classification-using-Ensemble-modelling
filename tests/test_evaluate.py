import numpy as np
import pytest

import evaluate


def test_score_counts_right_answers_and_recall_per_class():
    truth = np.array([0, 0, 1, 1, 3, 3, 3, 3])
    s = evaluate.score(truth, np.array([0, 1, 1, 1, 3, 3, 3, 2]))
    assert (s["correct"], s["scans"], s["accuracy"]) == (6, 8, 0.75)
    assert s["recall"] == {"glioma": 0.5, "meningioma": 1.0, "pituitary": 0.75}
    assert s["low"] < 0.75 < s["high"]


def test_comparison_uses_the_same_scans():
    truth = np.zeros(100, int)
    a, b = truth.copy(), truth.copy()
    a[:5], b[:20] = 1, 1          # both wrong on 5, only b wrong on 15
    c = evaluate.compare(truth, a, b)
    assert (c["only_a"], c["only_b"]) == (15, 0)
    assert c["points"] == pytest.approx(15)
    assert 0 < c["low"] < 15 < c["high"]


def test_equal_models_show_no_difference():
    truth = np.arange(40) % 4
    c = evaluate.compare(truth, truth, truth)
    assert (c["points"], c["low"], c["high"]) == (0, 0, 0)


def test_interval_has_the_width_that_theory_gives():
    values = np.r_[np.ones(900), np.zeros(100)].astype("float32")
    low, high = evaluate.interval(values)
    expected = 1.96 * np.sqrt(0.9 * 0.1 / 1000)
    assert high - low == pytest.approx(2 * expected, rel=0.05)


def answers(confidence, right):
    """Probabilities of a model that is always equally sure of class 0, and right for the first scans."""
    probabilities = np.full((100, 4), (1 - confidence) / 3)
    probabilities[:, 0] = confidence
    return np.where(np.arange(100) < right, 0, 1), probabilities


def test_a_model_that_is_too_sure_shows_a_gap():
    t = evaluate.trust(*answers(confidence=0.95, right=80))
    assert (t["stated"], t["right"], t["gap"]) == (pytest.approx(95), pytest.approx(80), pytest.approx(15))
    assert 0 < t["low"] < 15 < t["high"]
    assert (t["sure"], t["sure_wrong"]) == (100, 20)


def test_a_model_that_is_as_good_as_it_says_shows_none():
    t = evaluate.trust(*answers(confidence=0.8, right=80))
    assert t["gap"] == pytest.approx(0, abs=1e-9)
    assert t["low"] < 0 < t["high"]
    assert (t["sure"], t["sure_wrong"]) == (0, 0)
