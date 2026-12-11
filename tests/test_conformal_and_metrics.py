import numpy as np

from src.conformal import MondrianConformalPD
from src.economics import expected_profit
from src.metrics import calc_ece, calc_psi_numeric


def test_mondrian_conformal_finite_sample_coverage():
    rng = np.random.default_rng(42)
    n = 4000
    p = rng.uniform(0.05, 0.95, size=n)
    y = rng.binomial(1, p)

    p_calib, y_calib = p[:2000], y[:2000]
    p_test, y_test = p[2000:], y[2000:]

    alpha = 0.20
    cp = MondrianConformalPD(alpha=alpha).fit(p_calib, y_calib)
    metrics = cp.evaluate(p_test, y_test)

    assert metrics["coverage_overall"] >= (1.0 - alpha) - 0.03
    assert metrics["coverage_class_0"] >= (1.0 - alpha) - 0.04
    assert metrics["coverage_class_1"] >= (1.0 - alpha) - 0.04


def test_conformal_decision_routing_bounds():
    cp = MondrianConformalPD(alpha=0.25, q0_=0.35, q1_=0.72)

    cset_low, dec_low = cp.predict_single(0.10)
    assert cset_low == [0]
    assert dec_low == "AUTO_APPROVE"

    cset_mid, dec_mid = cp.predict_single(0.32)
    assert cset_mid == [0, 1]
    assert dec_mid == "MANUAL_REVIEW"

    cset_high, dec_high = cp.predict_single(0.60)
    assert cset_high == [1]
    assert dec_high == "AUTO_REJECT"


def test_ece_and_psi_sanity():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert calc_ece(y, p) == 0.0

    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(2.0, 1.0, size=1000)

    assert calc_psi_numeric(ref, same) < 0.05
    assert calc_psi_numeric(ref, shifted) > 0.25


def test_expected_profit_monotonic_in_pd():
    ep = expected_profit(
        pd_hat=np.array([0.05, 0.50]),
        amount=np.array([1000.0, 1000.0]),
        interest_pct=np.array([25.0, 25.0]),
        lgd=0.65,
        cost_of_funds=0.08,
        k_bal=0.85,
    )
    assert ep[0] > 0
    assert ep[1] < 0
