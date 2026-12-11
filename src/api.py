from contextlib import asynccontextmanager
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy.special import logit

from src.config import load_config, resolve_path
from src.data import apply_category_mapping
from src.economics import expected_profit


class LoanApplication(BaseModel):
    AppliedAmount: float = Field(gt=0, examples=[2500.0])
    Amount: float = Field(gt=0, examples=[2500.0])
    Interest: float = Field(ge=0, le=200, examples=[24.5])
    LoanDuration: int = Field(gt=0, le=120, examples=[36])
    MonthlyPayment: float | None = Field(default=98.5, ge=0)
    UseOfLoan: int = Field(default=2)
    NewCreditCustomer: bool = Field(default=True)
    VerificationType: float | None = Field(default=4.0)

    Age: int = Field(ge=18, le=100, examples=[34])
    Gender: float | None = Field(default=0.0)
    Country: str = Field(default="EE", examples=["EE"])
    LanguageCode: int = Field(default=1)
    Education: float | None = Field(default=4.0)
    MaritalStatus: float | None = Field(default=1.0)
    NrOfDependants: str | None = Field(default="0")
    HomeOwnershipType: float | None = Field(default=1.0)

    EmploymentStatus: float | None = Field(default=3.0)
    EmploymentDurationCurrentEmployer: str | None = Field(default="MoreThan5Years")
    WorkExperience: str | None = Field(default="5To10Years")
    OccupationArea: float | None = Field(default=1.0)

    IncomeFromPrincipalEmployer: float = Field(default=1400.0, ge=0)
    IncomeFromPension: float = Field(default=0.0, ge=0)
    IncomeFromFamilyAllowance: float = Field(default=0.0, ge=0)
    IncomeFromSocialWelfare: float = Field(default=0.0, ge=0)
    IncomeFromLeavePay: float = Field(default=0.0, ge=0)
    IncomeFromChildSupport: float = Field(default=0.0, ge=0)
    IncomeOther: float = Field(default=0.0, ge=0)
    IncomeTotal: float = Field(default=1400.0, ge=0)

    ExistingLiabilities: int = Field(default=1, ge=0)
    LiabilitiesTotal: float = Field(default=300.0, ge=0)
    RefinanceLiabilities: int = Field(default=0, ge=0)
    DebtToIncome: float = Field(default=21.4, ge=0)
    FreeCash: float = Field(default=450.0)
    MonthlyPaymentDay: int = Field(default=10, ge=1, le=31)
    ApplicationSignedHour: int = Field(default=14, ge=0, le=23)
    ApplicationSignedWeekday: int = Field(default=3, ge=1, le=7)

    CreditScoreEsMicroL: str | None = Field(default=None)
    CreditScoreEsEquifaxRisk: str | None = Field(default=None)
    CreditScoreFiAsiakasTietoRiskGrade: str | None = Field(default=None)
    CreditScoreEeMini: float | None = Field(default=1000.0)

    NoOfPreviousLoansBeforeLoan: float = Field(default=0.0, ge=0)
    AmountOfPreviousLoansBeforeLoan: float = Field(default=0.0, ge=0)
    PreviousRepaymentsBeforeLoan: float | None = Field(default=None, ge=0)
    PreviousEarlyRepaymentsBefoleLoan: float | None = Field(default=None, ge=0)
    PreviousEarlyRepaymentsCountBeforeLoan: float = Field(default=0.0, ge=0)


class PredictionResponse(BaseModel):
    pd_calibrated: float
    expected_profit_eur: float
    conformal_set: list[int]
    decision: Literal["AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"]
    model_version: str


def _load_default_bundle() -> dict[str, Any] | None:
    cfg = load_config()
    bundle_path = resolve_path(cfg["paths"]["model_bundle"])
    if bundle_path.exists():
        return joblib.load(bundle_path)
    return None


def create_app(bundle: dict[str, Any] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if not hasattr(app_instance.state, "bundle") or app_instance.state.bundle is None:
            app_instance.state.bundle = bundle if bundle is not None else _load_default_bundle()
        yield

    app_instance = FastAPI(
        title="Credit Risk 12M PD & Conformal Underwriting API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app_instance.state.bundle = bundle

    @app_instance.get("/health")
    def health() -> dict[str, Any]:
        loaded = app_instance.state.bundle is not None
        version = app_instance.state.bundle["model_version"] if loaded else None
        return {"status": "ok" if loaded else "model_not_loaded", "model_version": version}

    @app_instance.post("/predict", response_model=PredictionResponse)
    def predict(application: LoanApplication) -> PredictionResponse:
        active_bundle = app_instance.state.bundle
        if active_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="Model bundle not loaded. Run `python -m src.train` first.",
            )

        feature_cols = active_bundle["feature_cols"]
        cat_mapping = active_bundle["cat_mapping"]
        num_cols = [c for c in feature_cols if c not in cat_mapping]
        row_df = pd.DataFrame([application.model_dump()])[feature_cols]
        x_in = apply_category_mapping(row_df, cat_mapping)
        x_in[num_cols] = x_in[num_cols].astype(float)

        p_raw = float(active_bundle["lgbm_model"].predict_proba(x_in)[:, 1][0])
        z = logit(np.clip([p_raw], 1e-6, 1.0 - 1e-6)).reshape(-1, 1)
        p_cal = float(active_bundle["platt_calibrator"].predict_proba(z)[:, 1][0])

        econ = active_bundle["economics"]
        ep = float(
            expected_profit(
                np.array([p_cal]),
                np.array([application.Amount]),
                np.array([application.Interest]),
                lgd=econ["lgd"],
                cost_of_funds=econ["cost_of_funds"],
                k_bal=econ["k_bal"],
            )[0]
        )

        conformal_set, decision = active_bundle["conformal"].predict_single(p_cal)
        return PredictionResponse(
            pd_calibrated=round(p_cal, 4),
            expected_profit_eur=round(ep, 2),
            conformal_set=conformal_set,
            decision=decision,
            model_version=active_bundle["model_version"],
        )

    return app_instance


app = create_app()
