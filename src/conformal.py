from dataclasses import dataclass

import numpy as np
import pandas as pd


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile on empty calibration scores.")
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return 1.0
    sorted_scores = np.sort(scores)
    return float(sorted_scores[max(0, rank - 1)])


@dataclass
class MondrianConformalPD:
    """Class-conditional (Mondrian) split conformal predictor for binary PD."""

    alpha: float = 0.25
    q0_: float = 1.0
    q1_: float = 1.0

    def fit(self, p_calib: np.ndarray, y_calib: np.ndarray) -> "MondrianConformalPD":
        p = np.asarray(p_calib, dtype=float)
        y = np.asarray(y_calib, dtype=int)

        # Nonconformity scores: s(x, 0) = p_hat, s(x, 1) = 1 - p_hat
        scores_0 = p[y == 0]
        scores_1 = 1.0 - p[y == 1]

        self.q0_ = _finite_sample_quantile(scores_0, self.alpha)
        self.q1_ = _finite_sample_quantile(scores_1, self.alpha)
        return self

    def predict_sets(self, p_hat: np.ndarray) -> pd.DataFrame:
        p = np.asarray(p_hat, dtype=float)
        in_0 = p <= self.q0_
        in_1 = (1.0 - p) <= self.q1_

        sets = np.empty(len(p), dtype=object)
        decisions = np.empty(len(p), dtype=object)

        approve_mask = in_0 & (~in_1)
        reject_mask = (~in_0) & in_1
        gray_mask = in_0 & in_1
        empty_mask = (~in_0) & (~in_1)

        sets[approve_mask] = "{0}"
        sets[reject_mask] = "{1}"
        sets[gray_mask] = "{0, 1}"
        sets[empty_mask] = "{}"

        decisions[approve_mask] = "AUTO_APPROVE"
        decisions[reject_mask] = "AUTO_REJECT"
        decisions[gray_mask | empty_mask] = "MANUAL_REVIEW"

        return pd.DataFrame(
            {
                "in_0": in_0,
                "in_1": in_1,
                "conformal_set": sets,
                "decision": decisions,
            }
        )

    def predict_single(self, p_val: float) -> tuple[list[int], str]:
        in_0 = p_val <= self.q0_
        in_1 = (1.0 - p_val) <= self.q1_
        cset = []
        if in_0:
            cset.append(0)
        if in_1:
            cset.append(1)

        if cset == [0]:
            decision = "AUTO_APPROVE"
        elif cset == [1]:
            decision = "AUTO_REJECT"
        else:
            decision = "MANUAL_REVIEW"
        return cset, decision

    def evaluate(self, p_hat: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        y = np.asarray(y_true, dtype=int)
        pred_df = self.predict_sets(p_hat)
        in_0 = pred_df["in_0"].to_numpy()
        in_1 = pred_df["in_1"].to_numpy()
        decisions = pred_df["decision"].to_numpy()

        covered = np.where(y == 0, in_0, in_1)
        app_m = decisions == "AUTO_APPROVE"
        rev_m = decisions == "MANUAL_REVIEW"
        rej_m = decisions == "AUTO_REJECT"

        return {
            "alpha": self.alpha,
            "target_coverage": round(1.0 - self.alpha, 4),
            "q0_threshold": round(self.q0_, 4),
            "upper_pd_auto_approve": round(1.0 - self.q1_, 4),
            "coverage_overall": round(float(covered.mean()), 4),
            "coverage_class_0": round(float(covered[y == 0].mean()), 4) if (y == 0).any() else 0.0,
            "coverage_class_1": round(float(covered[y == 1].mean()), 4) if (y == 1).any() else 0.0,
            "auto_approve_pct": round(float(app_m.mean()) * 100.0, 2),
            "manual_review_pct": round(float(rev_m.mean()) * 100.0, 2),
            "auto_reject_pct": round(float(rej_m.mean()) * 100.0, 2),
            "auto_approve_bad_rate": round(float(y[app_m].mean()) * 100.0, 2) if app_m.any() else 0.0,
            "manual_review_bad_rate": round(float(y[rev_m].mean()) * 100.0, 2) if rev_m.any() else 0.0,
            "auto_reject_bad_rate": round(float(y[rej_m].mean()) * 100.0, 2) if rej_m.any() else 0.0,
        }


def sweep_conformal_alphas(
    p_calib: np.ndarray,
    y_calib: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    alphas: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate conformal coverage and gray-zone share across significance levels alpha."""
    if alphas is None:
        alphas = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    rows = []
    for alpha in alphas:
        cp = MondrianConformalPD(alpha=alpha).fit(p_calib, y_calib)
        rows.append(cp.evaluate(p_test, y_test))
    return pd.DataFrame(rows)
