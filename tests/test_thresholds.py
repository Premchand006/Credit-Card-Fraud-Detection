import numpy as np
import pytest

from fraud_detection.thresholds import apply_threshold, cost_curve, find_cost_optimal_threshold


def brute_force_min_cost(y, s, cost_fn, cost_fp):
    best = np.inf
    for t in np.r_[np.unique(s), np.inf]:
        pred = s >= t
        fn = np.sum((y == 1) & ~pred)
        fp = np.sum((y == 0) & pred)
        best = min(best, cost_fn * fn + cost_fp * fp)
    return best


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("costs", [(10, 1), (1, 1), (1, 10), (50, 3)])
def test_matches_brute_force(seed, costs):
    rng = np.random.default_rng(seed)
    y = (rng.random(300) < 0.1).astype(int)
    s = np.round(np.clip(rng.normal(0.3 + 0.4 * y, 0.2), 0, 1), 2)  # many ties
    threshold, cost = find_cost_optimal_threshold(y, s, *costs)
    assert cost == brute_force_min_cost(y, s, *costs)
    # The returned threshold actually achieves the reported cost.
    pred = apply_threshold(s, threshold)
    realised = costs[0] * np.sum((y == 1) & (pred == 0)) + costs[1] * np.sum((y == 0) & (pred == 1))
    assert realised == cost


def test_perfect_separation_threshold_between_classes():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, cost = find_cost_optimal_threshold(y, s, 10, 1)
    assert cost == 0
    assert 0.3 < threshold <= 0.8
    assert threshold == pytest.approx(0.55)  # midpoint, not glued to a training score


def test_flag_nothing_when_false_alarms_dominate():
    y = np.array([0, 0, 1, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6])
    threshold, cost = find_cost_optimal_threshold(y, s, cost_fn=1, cost_fp=100)
    assert cost == 1
    assert apply_threshold(s, threshold).sum() == 0


def test_adjacent_float_scores_do_not_break_counts():
    a = 0.5
    b = np.nextafter(a, 0)
    y = np.array([1, 0])
    s = np.array([a, b])
    threshold, cost = find_cost_optimal_threshold(y, s, 1, 1)
    assert cost == 0
    assert apply_threshold(s, threshold).tolist() == [1, 0]


def test_curve_is_monotone_in_errors():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    curve = cost_curve(y, rng.random(200), 1, 1)
    assert np.all(np.diff(curve.thresholds) < 0)
    assert np.all(np.diff(curve.false_negatives) <= 0)
    assert np.all(np.diff(curve.false_positives) >= 0)


@pytest.mark.parametrize(
    ("y", "s", "costs"),
    [([], [], (1, 1)), ([0, 1], [0.5], (1, 1)), ([0, 1], [0.2, 0.8], (-1, 1))],
)
def test_invalid_inputs(y, s, costs):
    with pytest.raises(ValueError):
        cost_curve(np.array(y), np.array(s), *costs)
