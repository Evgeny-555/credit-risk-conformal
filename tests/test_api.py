import lightgbm as lgb
import pandas as pd
from fastapi.testclient import TestClient
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src.api import LoanApplication, create_app
from src.config import load_config
from src.conformal import MondrianConformalPD
from src.data import apply_category_mapping, fit_category_mapping


def _sample_payload(**overrides) -> dict:
    data = {
        "AppliedAmount": 2500.0,
        "Amount": 2500.0,
        "Interest": 24.5,
        "LoanDuration": 36,
        "Age": 34,
    }
    data.update(overrides)
    return LoanApplication(**data).model_dump()


def _make_dummy_bundle():
    cfg = load_config()
    feature_cols = cfg["features"]["allowed"]
    cat_cols = cfg["features"]["categorical"]

    rows = []
    for i in range(120):
        rows.append(
            _sample_payload(
                Interest=float(10.0 + (i % 40)),
                IncomeTotal=float(600.0 + i * 15),
            )
        )

    df = pd.DataFrame(rows)[feature_cols]
    cat_mapping = fit_category_mapping(df, cat_cols)
    x_train = apply_category_mapping(df, cat_mapping)
    num_cols = [c for c in feature_cols if c not in cat_mapping]
    x_train[num_cols] = x_train[num_cols].astype(float)
    y_train = (df["Interest"].to_numpy() > 28).astype(int)

    lgbm = lgb.LGBMClassifier(n_estimators=10, min_child_samples=5, random_state=42, verbose=-1)
    lgbm.fit(x_train, y_train)

    p_raw = lgbm.predict_proba(x_train)[:, 1]
    z = logit(p_raw.clip(1e-6, 1.0 - 1e-6)).reshape(-1, 1)
    platt = LogisticRegression().fit(z, y_train)
    p_cal = platt.predict_proba(z)[:, 1]
    conformal = MondrianConformalPD(alpha=0.25).fit(p_cal, y_train)

    return {
        "model_version": "test_bundle_v1",
        "lgbm_model": lgbm,
        "platt_calibrator": platt,
        "conformal": conformal,
        "feature_cols": feature_cols,
        "cat_mapping": cat_mapping,
        "economics": cfg["economics"],
    }


def test_api_health_and_predict():
    app = create_app(bundle=_make_dummy_bundle())
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        payload = _sample_payload()
        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        data = pred_resp.json()
        assert 0.0 <= data["pd_calibrated"] <= 1.0
        assert data["decision"] in {"AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"}
        assert data["model_version"] == "test_bundle_v1"

        sparse_payload = _sample_payload(
            MonthlyPayment=None,
            CreditScoreEeMini=None,
            PreviousRepaymentsBeforeLoan=None,
            PreviousEarlyRepaymentsBefoleLoan=None,
        )
        sparse_resp = client.post("/predict", json=sparse_payload)
        assert sparse_resp.status_code == 200


def test_api_rejects_invalid_age_and_negative_amount():
    app = create_app(bundle=_make_dummy_bundle())
    with TestClient(app) as client:
        bad_payload = _sample_payload()
        bad_payload["Age"] = 16
        bad_payload["Amount"] = -100.0
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422
