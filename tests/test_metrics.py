import pytest

from src.training.metrics import evaluate

Y_TRUE = [0, 0, 0, 0, 1, 1]
SCORES = [0.1, 0.2, 0.3, 0.8, 0.7, 0.9]


def test_no_false_alarms_allowed():
    result = evaluate(Y_TRUE, SCORES, max_fpr=0.0)

    assert result["recall"] == 0.5
    assert result["precision"] == 1.0


def test_some_false_alarms_allowed():
    result = evaluate(Y_TRUE, SCORES, max_fpr=0.25)

    assert result["recall"] == 1.0
    assert result["precision"] == pytest.approx(2 / 3)