import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)


def calc_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error over uniform probability bins."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def eval_risk_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute core credit risk ranking and calibration metrics."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    auc = float(roc_auc_score(y_true, y_prob))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "roc_auc": round(auc, 4),
        "gini": round(2.0 * auc - 1.0, 4),
        "ks": round(float(np.max(tpr - fpr)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "ece": round(calc_ece(y_true, y_prob), 4),
    }


def approval_bad_curve(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    levels: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute realized bad rate across approval rate quantiles sorted from lowest PD."""
    if levels is None:
        levels = np.linspace(0.1, 1.0, 19)
    order = np.argsort(p_pred)
    y_sorted = np.asarray(y_true)[order]
    n = len(y_sorted)
    rows = []
    for app_rate in levels:
        k = max(1, int(round(float(app_rate) * n)))
        rows.append((float(app_rate) * 100.0, float(y_sorted[:k].mean()) * 100.0))
    return pd.DataFrame(rows, columns=["approval_rate", "bad_rate"])


def calc_psi_numeric(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index using reference quantile edges."""
    exp_clean = pd.Series(expected).dropna().to_numpy(dtype=float)
    act_clean = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp_clean, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_clean, bins=edges)
    act_counts, _ = np.histogram(act_clean, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp_clean)), eps, None)
    act_pct = np.clip(act_counts / max(1, len(act_clean)), eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def calc_psi_categorical(
    expected: pd.Series,
    actual: pd.Series,
    eps: float = 1e-4,
) -> float:
    """Compute PSI/CSI for categorical features including Missing as an explicit bucket."""
    exp_s = expected.astype("object").where(expected.notna(), "__MISSING__").astype(str)
    act_s = actual.astype("object").where(actual.notna(), "__MISSING__").astype(str)

    cats = sorted(set(exp_s.unique()).union(set(act_s.unique())))
    exp_dist = exp_s.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()
    act_dist = act_s.value_counts(normalize=True).reindex(cats, fill_value=0.0).to_numpy()

    exp_pct = np.clip(exp_dist, eps, None)
    act_pct = np.clip(act_dist, eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_csi_table(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
) -> pd.DataFrame:
    """Calculate Characteristic Stability Index (CSI) across all model features."""
    cat_set = set(cat_cols)
    rows = []
    for col in feature_cols:
        if col in cat_set:
            csi = calc_psi_categorical(ref_df[col], curr_df[col])
            ftype = "categorical"
        else:
            csi = calc_psi_numeric(ref_df[col].to_numpy(), curr_df[col].to_numpy())
            ftype = "numeric"

        if csi < 0.10:
            status = "stable"
        elif csi < 0.25:
            status = "moderate_shift"
        else:
            status = "significant_shift"

        rows.append(
            {
                "feature": col,
                "type": ftype,
                "csi": round(csi, 4),
                "status": status,
                "ref_null_pct": round(float(ref_df[col].isna().mean()) * 100.0, 2),
                "curr_null_pct": round(float(curr_df[col].isna().mean()) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)
