import numpy as np
import pytest
from scipy.sparse import csr_matrix

from triage.evaluate import macro_f1
from triage.features import Tfidf, char_ngrams, word_ngrams
from triage.linear import MajorityClass, SoftmaxRegression
from triage.massive import labels, load, masked, split


def test_masking_removes_digits():
    assert "12" not in masked("set an alarm for 12")
    assert "<num>" in masked("set an alarm for 12")
    assert masked("no numbers here") == "no numbers here"


def test_word_and_char_ngrams():
    assert "wake_up" in word_ngrams("wake up now")
    pieces = char_ngrams("wake up", low=3, high=3)
    assert "wak" in pieces and "ake" in pieces


def test_tfidf_vocabulary_comes_from_training_text_only():
    vectoriser = Tfidf(word_ngrams, min_df=1).fit(["book a flight", "play music"])
    matrix = vectoriser.transform(["book a flight", "unseen sentence about weather"])
    assert matrix.shape[0] == 2
    assert matrix[1].nnz < matrix[0].nnz
    assert "weather" not in vectoriser.vocabulary


def test_tfidf_rows_are_normalised():
    vectoriser = Tfidf(char_ngrams, min_df=1).fit(["wake me up at five", "play the song"])
    matrix = vectoriser.transform(["wake me up at five"])
    assert matrix.multiply(matrix).sum() == pytest.approx(1.0, abs=1e-4)


def test_softmax_learns_a_separable_problem():
    matrix = csr_matrix(np.array([[1.0, 0.0, 0.0], [1.1, 0.0, 0.0],
                                  [0.0, 1.0, 0.0], [0.0, 1.1, 0.0]], dtype=np.float32))
    model = SoftmaxRegression(["a", "b"], epochs=40, learning_rate=2.0, batch=2).fit(
        matrix, ["a", "a", "b", "b"])
    assert model.predict(matrix) == ["a", "a", "b", "b"]


def test_majority_baseline():
    matrix = csr_matrix(np.zeros((3, 2), dtype=np.float32))
    model = MajorityClass().fit(matrix, ["x", "y", "y"])
    assert model.predict(matrix) == ["y", "y", "y"]


def test_macro_f1_ignores_classes_without_support():
    score = macro_f1(["a", "b"], ["a", "a"], ["a", "b", "c"])
    assert score["per_label"]["c"]["support"] == 0
    assert score["macro_f1"] == pytest.approx((score["per_label"]["a"]["f1"] +
                                               score["per_label"]["b"]["f1"]) / 2, abs=1e-3)


def test_massive_splits_and_labels():
    rows = load()
    train, dev, test = split(rows, "train"), split(rows, "dev"), split(rows, "test")
    assert len(train) > 20000 and len(dev) > 3000 and len(test) > 5000
    assert len(labels(train, "intent")) == 60
    assert len(labels(train, "scenario")) == 18
    assert {row["locale"] for row in rows} == {"en", "ar"}


def test_cached_predictions_align_with_the_test_partition():
    import json
    import pathlib
    rows = split(load(), "test")
    payload = json.loads(pathlib.Path("data/predictions_intent.json").read_text())
    assert len(payload["test"]["gold"]) == len(rows)
    assert len(payload["test"]["softmax"]) == len(rows)
    assert payload["classes"] == labels(split(load(), "train"), "intent")
