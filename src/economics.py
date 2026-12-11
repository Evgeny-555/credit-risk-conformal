import numpy as np
import pandas as pd


def compute_profit_components(
    amount: np.ndarray,
    interest_pct: np.ndarray,
    lgd: float = 0.65,
    cost_of_funds: float = 0.08,
    k_bal: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 12M profit if repaid and loss if defaulted for each loan."""
    amount = np.asarray(amount, dtype=float)
    rate = np.asarray(interest_pct, dtype=float) / 100.0
    profit_if_good = amount * np.maximum(rate - cost_of_funds, 0.0) * k_bal
    loss_if_bad = amount * lgd * k_bal
    return profit_if_good, loss_if_bad


def expected_profit(
    pd_hat: np.ndarray,
    amount: np.ndarray,
    interest_pct: np.ndarray,
    lgd: float = 0.65,
    cost_of_funds: float = 0.08,
    k_bal: float = 0.85,
) -> np.ndarray:
    """Compute expected 12M profit given calibrated PD."""
    p_hat = np.asarray(pd_hat, dtype=float)
    p0, l1 = compute_profit_components(
        amount, interest_pct, lgd=lgd, cost_of_funds=cost_of_funds, k_bal=k_bal
    )
    return (1.0 - p_hat) * p0 - p_hat * l1


def realized_profit(
    y_true: np.ndarray,
    amount: np.ndarray,
    interest_pct: np.ndarray,
    lgd: float = 0.65,
    cost_of_funds: float = 0.08,
    k_bal: float = 0.85,
) -> np.ndarray:
    """Compute realized 12M profit from observed default outcomes."""
    y = np.asarray(y_true, dtype=int)
    p0, l1 = compute_profit_components(
        amount, interest_pct, lgd=lgd, cost_of_funds=cost_of_funds, k_bal=k_bal
    )
    return np.where(y == 0, p0, -l1)


def find_best_pd_cutoff(
    calib_df: pd.DataFrame,
    pd_col: str = "p_platt",
    lgd: float = 0.65,
    cost_of_funds: float = 0.08,
    k_bal: float = 0.85,
) -> float:
    """Find single PD cutoff maximizing total realized profit on calibration split."""
    rp = realized_profit(
        calib_df["default_12m"].to_numpy(),
        calib_df["Amount"].to_numpy(),
        calib_df["Interest"].to_numpy(),
        lgd=lgd,
        cost_of_funds=cost_of_funds,
        k_bal=k_bal,
    )
    pd_vals = calib_df[pd_col].to_numpy()
    cutoffs = np.arange(0.10, 0.62, 0.02)
    profits = [float(rp[pd_vals <= c].sum()) for c in cutoffs]
    return round(float(cutoffs[int(np.argmax(profits))]), 2)


def evaluate_policies(
    df_eval: pd.DataFrame,
    best_cutoff: float,
    pd_col: str = "p_platt",
    lgd: float = 0.65,
    cost_of_funds: float = 0.08,
    k_bal: float = 0.85,
) -> pd.DataFrame:
    """Compare Approve All, Flat PD Cutoff, and Risk-Based EP > 0 policies."""
    rp = realized_profit(
        df_eval["default_12m"].to_numpy(),
        df_eval["Amount"].to_numpy(),
        df_eval["Interest"].to_numpy(),
        lgd=lgd,
        cost_of_funds=cost_of_funds,
        k_bal=k_bal,
    )
    ep = expected_profit(
        df_eval[pd_col].to_numpy(),
        df_eval["Amount"].to_numpy(),
        df_eval["Interest"].to_numpy(),
        lgd=lgd,
        cost_of_funds=cost_of_funds,
        k_bal=k_bal,
    )
    masks = {
        "Approve All": np.ones(len(df_eval), dtype=bool),
        f"Flat Cutoff (PD<={best_cutoff:.2f})": df_eval[pd_col].to_numpy() <= best_cutoff,
        "Risk-Based (EP > 0)": ep > 0.0,
    }
    rows = []
    for name, mask in masks.items():
        n_app = int(mask.sum())
        tot_prof = float(rp[mask].sum()) if n_app > 0 else 0.0
        bad_rate = float(df_eval.loc[mask, "default_12m"].mean()) * 100.0 if n_app > 0 else 0.0
        rows.append(
            {
                "policy": name,
                "approved_count": n_app,
                "approval_rate_pct": round(float(mask.mean()) * 100.0, 2),
                "bad_rate_pct": round(bad_rate, 2),
                "total_profit_eur": round(tot_prof, 0),
                "profit_per_loan_eur": round(tot_prof / max(1, n_app), 2),
            }
        )
    return pd.DataFrame(rows)
