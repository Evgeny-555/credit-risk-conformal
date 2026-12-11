import argparse

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit

from src.config import load_config, resolve_path
from src.data import apply_category_mapping, get_feature_columns, make_oot_split
from src.metrics import calc_psi_numeric, compute_csi_table


def run_drift_report(
    ref_split: str = "calib",
    save_artifacts: bool = True,
) -> tuple[float, pd.DataFrame]:
    """Compare score PSI and feature CSI between reference split (train/calib) and OOT."""
    plt.switch_backend("Agg")
    cfg = load_config()
    clean_path = resolve_path(cfg["paths"]["clean_parquet"])
    bundle_path = resolve_path(cfg["paths"]["model_bundle"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])

    df = pd.read_parquet(clean_path)
    train_df, _, calib_df, oot_df = make_oot_split(df, cfg["splits"])
    ref_df = calib_df if ref_split == "calib" else train_df

    bundle = joblib.load(bundle_path)
    feature_cols = bundle["feature_cols"]
    cat_mapping = bundle["cat_mapping"]
    lgbm = bundle["lgbm_model"]
    platt = bundle["platt_calibrator"]

    def _predict_platt(part: pd.DataFrame) -> np.ndarray:
        x_part = apply_category_mapping(part[feature_cols], cat_mapping)
        p_raw = lgbm.predict_proba(x_part)[:, 1]
        z = logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
        return platt.predict_proba(z)[:, 1]

    ref_pd = _predict_platt(ref_df)
    oot_pd = _predict_platt(oot_df)
    score_psi = round(calc_psi_numeric(ref_pd, oot_pd, n_bins=10), 4)

    csi_df = compute_csi_table(
        ref_df,
        oot_df,
        feature_cols=get_feature_columns(cfg),
        cat_cols=cfg["features"]["categorical"],
    )

    if save_artifacts:
        reports_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)
        csi_df.to_csv(reports_dir / "drift_report.csv", index=False)

        top_csi = csi_df.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        colors = [
            "crimson" if v >= 0.25 else ("darkorange" if v >= 0.10 else "steelblue")
            for v in top_csi["csi"]
        ]
        ax.barh(top_csi["feature"], top_csi["csi"], color=colors)
        ax.axvline(0.10, color="darkorange", linestyle="--", linewidth=1, label="Moderate (0.10)")
        ax.axvline(0.25, color="crimson", linestyle="--", linewidth=1, label="Significant (0.25)")
        ax.set_xlabel("CSI")
        ax.set_title(f"Feature Drift ({ref_split} vs OOT 2020) | Score PSI = {score_psi:.4f}")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(figures_dir / "07_drift_psi.png", dpi=150)
        plt.close(fig)

    return score_psi, csi_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute PSI/CSI drift report against OOT.")
    parser.add_argument("--ref", choices=["train", "calib"], default="calib")
    args = parser.parse_args()

    score_psi, csi_df = run_drift_report(ref_split=args.ref, save_artifacts=True)
    print(f"Score PSI ({args.ref} vs OOT): {score_psi:.4f}")
    print("\nTop-15 drifted features (CSI):")
    print(csi_df.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
