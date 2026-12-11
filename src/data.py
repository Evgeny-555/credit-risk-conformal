from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def build_clean_dataset(
    raw_csv_path: Path,
    clean_parquet_path: Path,
    allowed_features: list[str],
    maturation_cutoff: str = "2020-07-20",
    horizon_days: int = 365,
) -> pd.DataFrame:
    """Filter matured loans, build binary 12M default target, and drop post-origination columns."""
    df = pd.read_csv(raw_csv_path, low_memory=False)
    df["LoanDate"] = pd.to_datetime(df["LoanDate"])
    df["DefaultDate"] = pd.to_datetime(df["DefaultDate"])

    df = df[df["LoanDate"] <= pd.Timestamp(maturation_cutoff)].copy()
    days_to_default = (df["DefaultDate"] - df["LoanDate"]).dt.days
    df["default_12m"] = ((days_to_default.notna()) & (days_to_default <= horizon_days)).astype(int)

    missing = set(allowed_features) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected origination features: {sorted(missing)}")

    clean_df = df[["LoanId", "LoanDate", "default_12m"] + allowed_features].copy()
    clean_df["bench_Rating"] = df["Rating"]
    clean_df["bench_PD"] = df["ProbabilityOfDefault"]

    clean_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_parquet(clean_parquet_path, index=False)
    return clean_df


def make_oot_split(
    df: pd.DataFrame,
    splits_cfg: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset strictly by LoanDate into Train, Val, Calib, and OOT Test."""
    df = df[df["LoanDate"] >= splits_cfg["min_date"]].sort_values("LoanDate").reset_index(drop=True)

    val_start = pd.Timestamp(splits_cfg["val_start"])
    calib_start = pd.Timestamp(splits_cfg["calib_start"])
    oot_start = pd.Timestamp(splits_cfg["oot_start"])

    train_df = df[df["LoanDate"] < val_start].copy()
    val_df = df[(df["LoanDate"] >= val_start) & (df["LoanDate"] < calib_start)].copy()
    calib_df = df[(df["LoanDate"] >= calib_start) & (df["LoanDate"] < oot_start)].copy()
    oot_df = df[df["LoanDate"] >= oot_start].copy()
    return train_df, val_df, calib_df, oot_df


def fit_category_mapping(train_df: pd.DataFrame, cat_cols: list[str]) -> dict[str, list[str]]:
    """Record allowed string categories from Train only."""
    mapping: dict[str, list[str]] = {}
    for col in cat_cols:
        mapping[col] = sorted(train_df[col].dropna().astype(str).unique().tolist())
    return mapping


def apply_category_mapping(
    df: pd.DataFrame,
    cat_mapping: dict[str, list[str]],
) -> pd.DataFrame:
    """Cast categorical columns using Train categories; unseen categories become NaN."""
    out = df.copy()
    for col, cats in cat_mapping.items():
        dtype = pd.CategoricalDtype(categories=cats)
        s = out[col].where(out[col].isna(), out[col].astype(str))
        out[col] = s.astype(dtype)
    return out


def prepare_woe_categoricals(
    dfs: list[pd.DataFrame],
    cat_cols: list[str],
) -> list[pd.DataFrame]:
    """Cast categorical columns to object strings while preserving NaNs for optbinning."""
    result = []
    for part in dfs:
        p = part.copy()
        for col in cat_cols:
            s = p[col].astype("object")
            mask = s.notna()
            s[mask] = s[mask].astype(str)
            p[col] = s.where(mask, np.nan)
        result.append(p)
    return result


def get_feature_columns(cfg: dict[str, Any]) -> list[str]:
    return list(cfg["features"]["allowed"])
