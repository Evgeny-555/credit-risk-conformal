import json
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from optbinning import BinningProcess
from scipy.special import logit
from sklearn.calibration import CalibrationDisplay
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.config import load_config, resolve_path
from src.conformal import MondrianConformalPD, sweep_conformal_alphas
from src.data import (
    apply_category_mapping,
    build_clean_dataset,
    fit_category_mapping,
    get_feature_columns,
    make_oot_split,
    prepare_woe_categoricals,
)
from src.drift import run_drift_report
from src.economics import evaluate_policies, expected_profit, find_best_pd_cutoff
from src.metrics import approval_bad_curve, eval_risk_metrics


def train_pipeline() -> dict:
    """Run full reproducible pipeline: data prep, WoE baseline, LGBM+Platt, Conformal, SHAP, Drift."""
    plt.switch_backend("Agg")
    cfg = load_config()
    raw_path = resolve_path(cfg["paths"]["raw_csv"])
    clean_path = resolve_path(cfg["paths"]["clean_parquet"])
    bundle_path = resolve_path(cfg["paths"]["model_bundle"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    if clean_path.exists():
        df = pd.read_parquet(clean_path)
    else:
        df = build_clean_dataset(
            raw_csv_path=raw_path,
            clean_parquet_path=clean_path,
            allowed_features=cfg["features"]["allowed"],
            maturation_cutoff=cfg["target"]["maturation_cutoff"],
            horizon_days=cfg["target"]["horizon_days"],
        )

    train_df, val_df, calib_df, oot_df = make_oot_split(df, cfg["splits"])
    feature_cols = get_feature_columns(cfg)
    cat_cols = list(cfg["features"]["categorical"])

    # 1. Classic banking baseline: WoE / IV + Logistic Regression
    tr_w, va_w, ca_w, oo_w = prepare_woe_categoricals(
        [train_df[feature_cols], val_df[feature_cols], calib_df[feature_cols], oot_df[feature_cols]],
        cat_cols=cat_cols,
    )
    bp = BinningProcess(
        variable_names=feature_cols,
        categorical_variables=cat_cols,
        selection_criteria={"iv": {"min": 0.02, "max": 0.8}},
    )
    bp.fit(tr_w, train_df["default_12m"].to_numpy())
    x_tr_woe = bp.transform(tr_w, metric="woe").fillna(0.0)
    x_oo_woe = bp.transform(oo_w, metric="woe").fillna(0.0)
    logreg = LogisticRegression(max_iter=1000, C=1.0).fit(x_tr_woe, train_df["default_12m"].to_numpy())
    p_oot_woe = logreg.predict_proba(x_oo_woe)[:, 1]

    # 2. Main model: LightGBM with Train-frozen categories and Val early stopping
    cat_mapping = fit_category_mapping(train_df, cat_cols)
    x_train = apply_category_mapping(train_df[feature_cols], cat_mapping)
    x_val = apply_category_mapping(val_df[feature_cols], cat_mapping)
    x_calib = apply_category_mapping(calib_df[feature_cols], cat_mapping)
    x_oot = apply_category_mapping(oot_df[feature_cols], cat_mapping)

    y_train = train_df["default_12m"].to_numpy()
    y_val = val_df["default_12m"].to_numpy()
    y_calib = calib_df["default_12m"].to_numpy()
    y_oot = oot_df["default_12m"].to_numpy()

    lgbm_cfg = dict(cfg["model"]["lgbm"])
    early_stop = lgbm_cfg.pop("early_stopping_rounds")
    lgbm = lgb.LGBMClassifier(**lgbm_cfg, random_state=cfg["model"]["seed"], n_jobs=-1, verbose=-1)
    lgbm.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(early_stop, verbose=False)],
    )

    p_val_raw = lgbm.predict_proba(x_val)[:, 1]
    p_calib_raw = lgbm.predict_proba(x_calib)[:, 1]
    p_oot_raw = lgbm.predict_proba(x_oot)[:, 1]

    # 3. Calibration on Calib split (Platt Scaling vs Isotonic Regression)
    z_calib = logit(np.clip(p_calib_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    z_oot = logit(np.clip(p_oot_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    platt = LogisticRegression().fit(z_calib, y_calib)
    p_calib_platt = platt.predict_proba(z_calib)[:, 1]
    p_oot_platt = platt.predict_proba(z_oot)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(p_calib_raw, y_calib)
    p_calib_iso = iso.transform(p_calib_raw)
    p_oot_iso = iso.transform(p_oot_raw)

    # Collect risk metrics
    mask_b = oot_df["bench_PD"].notna().to_numpy()
    metrics_table = {
        "oot_woe_logreg": eval_risk_metrics(y_oot, p_oot_woe),
        "val_lgbm_raw": eval_risk_metrics(y_val, p_val_raw),
        "calib_lgbm_raw": eval_risk_metrics(y_calib, p_calib_raw),
        "calib_lgbm_platt": eval_risk_metrics(y_calib, p_calib_platt),
        "calib_lgbm_iso": eval_risk_metrics(y_calib, p_calib_iso),
        "oot_lgbm_raw": eval_risk_metrics(y_oot, p_oot_raw),
        "oot_lgbm_platt": eval_risk_metrics(y_oot, p_oot_platt),
        "oot_lgbm_iso": eval_risk_metrics(y_oot, p_oot_iso),
        "oot_bondora_pd": eval_risk_metrics(y_oot[mask_b], oot_df.loc[mask_b, "bench_PD"].to_numpy()),
    }

    # Plot calibration curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, title, yt, pr, ppl, pis in [
        (axes[0], "Calibration Split (2019 H2)", y_calib, p_calib_raw, p_calib_platt, p_calib_iso),
        (axes[1], "OOT Test Split (2020 COVID)", y_oot, p_oot_raw, p_oot_platt, p_oot_iso),
    ]:
        CalibrationDisplay.from_predictions(yt, pr, n_bins=10, name="LGBM Raw", ax=ax)
        CalibrationDisplay.from_predictions(yt, ppl, n_bins=10, name="Platt", ax=ax)
        CalibrationDisplay.from_predictions(yt, pis, n_bins=10, name="Isotonic", ax=ax)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "03_calibration_curve.png", dpi=150)
    plt.close(fig)

    # 4. Business economics & Approval vs Bad Rate
    econ_cfg = cfg["economics"]
    calib_eval = calib_df[["LoanId", "Amount", "Interest", "default_12m", "bench_PD"]].copy()
    calib_eval["p_platt"] = p_calib_platt
    oot_eval = oot_df[["LoanId", "LoanDate", "Country", "Amount", "Interest", "default_12m", "bench_PD"]].copy()
    oot_eval["p_platt"] = p_oot_platt

    best_cutoff = find_best_pd_cutoff(
        calib_eval,
        lgd=econ_cfg["lgd"],
        cost_of_funds=econ_cfg["cost_of_funds"],
        k_bal=econ_cfg["k_bal"],
    )
    policies_df = evaluate_policies(
        oot_eval,
        best_cutoff=best_cutoff,
        lgd=econ_cfg["lgd"],
        cost_of_funds=econ_cfg["cost_of_funds"],
        k_bal=econ_cfg["k_bal"],
    )

    curve_lgbm = approval_bad_curve(y_oot, p_oot_platt)
    curve_bondora = approval_bad_curve(y_oot[mask_b], oot_df.loc[mask_b, "bench_PD"].to_numpy())
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(curve_lgbm["approval_rate"], curve_lgbm["bad_rate"], marker="o", linewidth=2, label="LGBM Platt (ours)")
    ax.plot(curve_bondora["approval_rate"], curve_bondora["bad_rate"], marker="s", linestyle="--", linewidth=2, label="Bondora PD (benchmark)")
    ax.axhline(float(y_oot.mean()) * 100.0, color="gray", linestyle=":", label="Approve All")
    ax.set_xlabel("Approval Rate (%)")
    ax.set_ylabel("Realized 12M Bad Rate among Approved (%)")
    ax.set_title("OOT Trade-off: Approval Rate vs Bad Rate (2020)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "04_approval_vs_bad_rate.png", dpi=150)
    plt.close(fig)

    # 5. Mondrian Split Conformal Prediction
    alpha = float(cfg["conformal"]["alpha"])
    conformal = MondrianConformalPD(alpha=alpha).fit(p_calib_platt, y_calib)
    conformal_oot_eval = conformal.evaluate(p_oot_platt, y_oot)
    alpha_sweep = sweep_conformal_alphas(p_calib_platt, y_calib, p_oot_platt, y_oot)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(alpha_sweep["target_coverage"] * 100, alpha_sweep["coverage_overall"] * 100, marker="o", label="Realized OOT Coverage (%)")
    ax.plot(alpha_sweep["target_coverage"] * 100, alpha_sweep["manual_review_pct"], marker="s", linestyle="--", label="Manual Review / Gray Zone (%)")
    ax.plot(alpha_sweep["target_coverage"] * 100, alpha_sweep["auto_approve_pct"], marker="^", linestyle=":", label="Auto-Approve (%)")
    ax.set_xlabel("Target Coverage 1 - alpha (%)")
    ax.set_ylabel("Share / Coverage (%)")
    ax.set_title("Conformal Underwriting on OOT: Coverage vs Gray Zone Share")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "05_conformal_gray_zone.png", dpi=150)
    plt.close(fig)

    # 6. SHAP summary + Error Analysis on OOT sample
    rng = np.random.default_rng(cfg["model"]["seed"])
    sample_idx = rng.choice(len(x_oot), size=min(2000, len(x_oot)), replace=False)
    x_shap = x_oot.iloc[sample_idx]
    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(x_shap)
    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    elif getattr(shap_values, "ndim", 2) == 3:
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = shap_values

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, x_shap, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "06_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Error analysis: top high-confidence FP & FN + conformal decisions
    pred_sets = conformal.predict_sets(p_oot_platt)
    oot_eval["conformal_decision"] = pred_sets["decision"].to_numpy()
    oot_eval["expected_profit"] = expected_profit(
        p_oot_platt,
        oot_eval["Amount"].to_numpy(),
        oot_eval["Interest"].to_numpy(),
        lgd=econ_cfg["lgd"],
        cost_of_funds=econ_cfg["cost_of_funds"],
        k_bal=econ_cfg["k_bal"],
    )
    high_conf_fn = oot_eval[oot_eval["default_12m"] == 1].sort_values("p_platt", ascending=True).head(10).assign(error_type="high_conf_false_negative")
    high_conf_fp = oot_eval[oot_eval["default_12m"] == 0].sort_values("p_platt", ascending=False).head(10).assign(error_type="high_conf_false_positive")
    error_df = pd.concat([high_conf_fn, high_conf_fp], ignore_index=True)
    error_df.to_csv(reports_dir / "error_analysis.csv", index=False)

    # 7. Save model bundle for inference API
    model_version = "lgbm_platt_conformal_v1"
    bundle = {
        "model_version": model_version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "lgbm_model": lgbm,
        "platt_calibrator": platt,
        "conformal": conformal,
        "feature_cols": feature_cols,
        "cat_mapping": cat_mapping,
        "economics": econ_cfg,
        "best_pd_cutoff": best_cutoff,
    }
    joblib.dump(bundle, bundle_path)

    # 8. Drift report (Calib vs OOT)
    score_psi, _ = run_drift_report(ref_split="calib", save_artifacts=True)

    summary = {
        "model_version": model_version,
        "best_iteration": int(lgbm.best_iteration_),
        "splits": {
            "train_n": len(train_df),
            "val_n": len(val_df),
            "calib_n": len(calib_df),
            "oot_n": len(oot_df),
        },
        "risk_metrics": metrics_table,
        "best_pd_cutoff_calib": best_cutoff,
        "oot_policies": policies_df.to_dict(orient="records"),
        "conformal_oot": conformal_oot_eval,
        "conformal_sweep": alpha_sweep.to_dict(orient="records"),
        "score_psi_calib_vs_oot": score_psi,
    }
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Training Complete ===")
    print(f"Best iteration: {lgbm.best_iteration_} | Score PSI (Calib->OOT): {score_psi:.4f}")
    print("\n--- Risk Metrics ---")
    print(pd.DataFrame(metrics_table).T)
    print(f"\n--- Business Policies on OOT (Calib best cutoff={best_cutoff:.2f}) ---")
    print(policies_df.to_string(index=False))
    print("\n--- Conformal Underwriting on OOT ---")
    print(json.dumps(conformal_oot_eval, indent=2))
    return summary


if __name__ == "__main__":
    train_pipeline()
