import numpy as np

from demand_forecasting_model.metrics import (
    bias,
    conformal_quantile,
    coverage,
    cqr_scores,
    demand_class,
    mase,
    mase_scale,
    wape,
)


def test_mase_equals_one_for_naive_on_a_random_walk_scale():
    hist = np.array([[1.0, 3.0, 2.0, 4.0]])
    scale = mase_scale(hist)
    assert scale[0] == (2 + 1 + 2) / 3
    actual = np.array([[4.0, 6.0]])
    fc = np.array([[4.0, 4.0]])
    assert np.isclose(mase(actual, fc, scale)[0], 1.0 / scale[0])


def test_wape_and_bias_signs():
    a = np.array([10.0, 10.0])
    assert wape(a, np.array([12.0, 8.0])) == 0.2
    assert bias(a, np.array([12.0, 12.0])) == 0.2
    assert bias(a, np.array([8.0, 8.0])) == -0.2


def test_coverage_counts_edges_as_inside():
    a = np.array([0.0, 5.0, 10.0, 11.0])
    assert coverage(a, np.zeros(4), np.full(4, 10.0)) == 0.75


def test_demand_classes():
    smooth = np.full(52, 10.0) + np.tile([0.0, 1.0], 26)
    lumpy = np.zeros(52)
    lumpy[::4] = np.tile([1.0, 50.0], 7)[:13]
    intermittent = np.zeros(52)
    intermittent[::3] = 5.0
    erratic = np.tile([1.0, 40.0], 26)
    classes = demand_class(np.vstack([smooth, lumpy, intermittent, erratic]))
    assert list(classes) == ["smooth", "lumpy", "intermittent", "erratic"]


def test_conformal_quantile_finite_sample():
    scores = np.arange(1.0, 10.0)  # n = 9
    # ceil(10 * 0.8) = 8, so the 8th smallest score
    assert conformal_quantile(scores, 0.8) == 8.0


def test_cqr_scores_negative_inside_positive_outside():
    s = cqr_scores(np.array([5.0, 12.0, -1.0]), np.zeros(3), np.full(3, 10.0))
    assert list(s) == [-5.0, 2.0, 1.0]
