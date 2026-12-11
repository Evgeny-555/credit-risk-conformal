import pandas as pd

from src.config import load_config, resolve_path
from src.data import apply_category_mapping, fit_category_mapping, make_oot_split


def test_no_leakage_columns_in_allowed_features():
    cfg = load_config()
    allowed = set(cfg["features"]["allowed"])
    forbidden = set(cfg["features"]["forbidden_leakage"])
    overlap = allowed & forbidden
    assert overlap == set(), f"Leakage columns found in allowed features: {overlap}"
    assert "bench_PD" not in allowed
    assert "bench_Rating" not in allowed
    assert "default_12m" not in allowed
    assert "LoanDate" not in allowed


def test_oot_split_has_strict_temporal_order():
    cfg = load_config()
    dates = pd.date_range("2013-01-01", "2020-07-15", freq="15D")
    df = pd.DataFrame(
        {
            "LoanId": [f"id_{i}" for i in range(len(dates))],
            "LoanDate": dates,
            "default_12m": [i % 2 for i in range(len(dates))],
        }
    )

    train_df, val_df, calib_df, oot_df = make_oot_split(df, cfg["splits"])

    assert train_df["LoanDate"].min() >= pd.Timestamp(cfg["splits"]["min_date"])
    assert train_df["LoanDate"].max() < val_df["LoanDate"].min()
    assert val_df["LoanDate"].max() < calib_df["LoanDate"].min()
    assert calib_df["LoanDate"].max() < oot_df["LoanDate"].min()
    assert set(train_df["LoanId"]).isdisjoint(set(oot_df["LoanId"]))


def test_category_mapping_masks_future_unseen_categories():
    train_df = pd.DataFrame({"Country": ["EE", "FI", None]})
    oot_df = pd.DataFrame({"Country": ["EE", "DE", None]})

    mapping = fit_category_mapping(train_df, ["Country"])
    oot_mapped = apply_category_mapping(oot_df, mapping)

    assert oot_mapped["Country"].iloc[0] == "EE"
    assert pd.isna(oot_mapped["Country"].iloc[1])
    assert pd.isna(oot_mapped["Country"].iloc[2])


def test_processed_parquet_maturation_if_present():
    cfg = load_config()
    clean_path = resolve_path(cfg["paths"]["clean_parquet"])
    if not clean_path.exists():
        return

    df = pd.read_parquet(clean_path, columns=["LoanDate"])
    cutoff = pd.Timestamp(cfg["target"]["maturation_cutoff"])
    assert pd.to_datetime(df["LoanDate"]).max() <= cutoff
