import numpy as np

from src.training.threshold import best_threshold, total_cost

Y = np.array([0, 0, 1, 1])
AMOUNTS = np.array([50.0, 60.0, 900.0, 3.0])
PROBABILITIES = np.array([0.02, 0.30, 0.80, 0.05])


def test_total_cost():
    # flags two payments (2 reviews) and misses the $3 fraud
    assert total_cost(Y, AMOUNTS, PROBABILITIES, 0.2, review_cost=5.0) == 13.0


def test_costlier_reviews_raise_the_threshold():
    cheap = best_threshold(Y, AMOUNTS, PROBABILITIES, review_cost=1.0)
    costly = best_threshold(Y, AMOUNTS, PROBABILITIES, review_cost=100.0)

    assert costly > cheap