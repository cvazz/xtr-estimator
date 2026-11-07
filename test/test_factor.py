"""Prediction / compact-path unit tests (no maps, no figure).

Covers the object returned by ``xtr_factor_estimation`` in compact mode
(``plot_extrapolation_estimate(compact=True)`` returns exactly what
``locate_prediction`` produces) plus the heuristic quality thresholds and the
curated log line.
"""

import numpy as np

from xtr_estimator.factor import (
    Prediction,
    RATIO_ESTIMATION_RANGE_MIN,
    RELATIVE_STD_MAX,
    VARIATION_RANGE_MIN,
    _log_prediction,
    locate_prediction,
)


def test_prediction_none_has_no_prediction():
    p = Prediction.none()
    assert not p.has_prediction
    assert p.breaches() == []


def test_prediction_breaches_each_threshold():
    bad = Prediction(
        estimate=1.0,
        std=0.6,
        relative_std=RELATIVE_STD_MAX + 0.1,
        sigma_at_estimate=-1.0,
        ratio_estimation_range=RATIO_ESTIMATION_RANGE_MIN - 0.1,
        variation_range=VARIATION_RANGE_MIN - 0.1,
    )
    assert set(bad.breaches()) == {
        "variation_range",
        "ratio_estimation_range",
        "relative_std",
    }

    good = Prediction(
        estimate=1.0,
        std=0.1,
        relative_std=0.1,
        sigma_at_estimate=-1.0,
        ratio_estimation_range=2.0,
        variation_range=0.9,
    )
    assert good.breaches() == []

    # all three log variants must run without raising
    _log_prediction(bad)
    _log_prediction(good)
    _log_prediction(Prediction.none())


def _cummean(bottom_from: int = 8, n: int = 12, skip: int = 1) -> dict:
    """Synthetic cumulative-mean dict; mask turns True at ``bottom_from``."""
    return {
        "pseudo_sort": np.linspace(1.0, 2.0, n),
        "pseudo_std": np.full(n, 0.05),
        "thresh_line": np.where(np.arange(n) < bottom_from, 1e9, 0.0),
        "diff_sigma": np.linspace(0.1, 1.2, n),
        "diff_sorted": np.linspace(0.1, 1.2, n),
        "number_sym_ops": skip,
    }


def test_locate_prediction_finite():
    p = locate_prediction(_cummean(), std_cutoff=3.0)
    assert isinstance(p, Prediction)
    assert p.has_prediction and np.isfinite(p.estimate)


def test_locate_prediction_no_middle():
    # mask never turns True -> bottom=0 -> no middle -> Prediction.none()
    p = locate_prediction(_cummean(bottom_from=99), std_cutoff=3.0)
    assert not p.has_prediction
