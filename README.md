# Consumer Credit 12M PD Scoring & Conformal Underwriting

End-to-end credit risk scoring system on European P2P lending data (Bondora, 2009–2021) with strict Out-of-Time (OOT) validation, probability calibration, Mondrian Split Conformal Prediction for manual underwriting routing ("gray zone"), expected-profit decisioning, drift monitoring (PSI/CSI), and a FastAPI + Docker inference service.

## TL;DR

- **Task & Target:** Binary 12-month Probability of Default (`default_12m`) defined using observed `DefaultDate` within 365 days of `LoanDate`, evaluated only on matured cohorts (`LoanDate <= 2020-07-20` against snapshot `ReportAsOfEOD = 2021-07-20`, `N = 148,783`, base 12M PD = `28.94%`).
- **Leakage Protection:** Excluded all post-origination payment/recovery/delinquency columns and Bondora's internal risk outputs (`ProbabilityOfDefault`, `Rating`, `ExpectedLoss`, `LossGivenDefault`, `Bids*`), leaving 45 strict origination-time features.
- **Temporal Validation (no random splits):**
  - `Train` (`2014-01-01` .. `2018-12-31`): `69,051` loans (`12M PD = 31.36%`)
  - `Val` (`2019-01-01` .. `2019-06-30`): `19,925` loans (`12M PD = 30.49%`) — early stopping
  - `Calib` (`2019-07-01` .. `2019-12-31`): `35,914` loans (`12M PD = 29.39%`) — Platt/Isotonic calibration, PD cutoff, and conformal quantiles
  - `OOT Test` (`2020-01-01` .. `2020-07-20`): `18,651` loans (`12M PD = 21.08%`) — blind future test covering COVID-19 tightening
- **OOT Discrimination & Calibration (`2020`):** Calibrated `LightGBM + Platt` achieves `ROC-AUC = 0.7239` (`Gini = 0.4478`, `KS = 0.3477`, `Brier = 0.1531`, `ECE = 0.0558`), beating both the classical `WoE + LogReg` scorecard (`ROC-AUC = 0.6989`) and Bondora's internal `ProbabilityOfDefault` benchmark (`ROC-AUC = 0.6632`, `Brier = 0.1570`).
- **Business Impact (`OOT`):** Under unit-economics assumptions (`cost = 8%`, `k_bal = 0.85`, `LGD = 0.65`), `Flat Cutoff (PD <= 0.30)` cuts OOT bad rate from `21.08%` to `11.76%` (`+166,832 EUR` profit), while risk-based pricing (`Expected Profit > 0`) increases total profit by **`+197,988 EUR` (`+9.6%`)** at `62.08%` approval rate.
- **Conformal Underwriting (`alpha = 0.25`):** Achieves `79.12%` overall OOT coverage (`75%` target) while isolating **`17.73%`** of applications into a `MANUAL_REVIEW` gray zone (`28.80%` bad rate), leaving `58.69%` `AUTO_APPROVE` (`11.31%` bad rate) and `23.59%` `AUTO_REJECT` (`39.60%` bad rate).

---

## 1. Risk Metrics (OOT Test: 2020-01-01 to 2020-07-20)

| Model | ROC-AUC | Gini | KS | PR-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Bondora PD (benchmark) | 0.6632 | 0.3264 | 0.2480 | 0.3420 | 0.1570 | 0.0409 |
| WoE + LogReg (baseline) | 0.6989 | 0.3978 | 0.3113 | 0.3420 | 0.1630 | 0.0969 |
| LightGBM (Raw, `best_iter=567`) | 0.7239 | 0.4478 | 0.3477 | 0.3649 | 0.1623 | 0.0977 |
| **LightGBM + Platt (selected)** | **0.7239** | **0.4478** | **0.3477** | **0.3649** | **0.1531** | **0.0558** |
| LightGBM + Isotonic | 0.7240 | 0.4480 | 0.3467 | 0.3623 | 0.1529 | 0.0572 |

### Vintage Cohorts & Calibration Shift

![Quarterly Vintage Volume vs 12M Default Rate](artifacts/figures/01_vintage_volume_default.png)

![12M Default Rate by Country and Year](artifacts/figures/02_default_by_country_year.png)

![Calibration Reliability Diagram](artifacts/figures/03_calibration_curve.png)

**Key EDA & Calibration Findings:**
1. **Target Definition Trap:** In raw data, `10,743` loans marked `Repaid` actually had a non-null `DefaultDate` (defaulted first, repaid later), while `8,064` `Late` loans had no `DefaultDate`. Using fixed 12-month `DefaultDate` on matured cohorts avoids both mislabeling cured defaults and right-censoring bias from active `Current` loans.
2. **Geographical Regime Differences:** 12M default rates differ sharply across markets (`EE` ~13–22%, `FI` ~22–51%, `ES` ~42–65%), making country/bureau features (`Interest` IV=0.650, `LanguageCode` IV=0.607, `Country` IV=0.600, `CreditScoreEeMini` IV=0.559) primary drivers.
3. **Prior Shift in 2020:** Originations fell sharply in `2020Q2` and realized 12M default rate dropped from `29.39%` (`Calib`) to `21.08%` (`OOT`). Platt scaling cuts OOT `ECE` from `0.0977` to `0.0558`, though residual over-prediction remains under regime shift.

---

## 2. Business Economics & Approval Policy Optimization

Assumptions for 12-month horizon: `cost_of_funds = 8%`, average balance factor `k_bal = 0.85`, `LGD = 0.65` (with LGD sensitivity checked in `05_business_economics.ipynb`).

| Policy (OOT 2020) | Approved Loans | Approval Rate | Realized Bad Rate | Total Profit (EUR) | Profit / Loan (EUR) |
|---|---:|---:|---:|---:|---:|
| Approve All | 18,651 | 100.00% | 21.08% | 2,056,049 | 110.24 |
| Flat Cutoff (`PD <= 0.30`, tuned on `Calib`) | 11,439 | 61.33% | **11.76%** | 2,222,881 | 194.32 |
| **Risk-Based (`Expected Profit > 0`)** | 11,578 | 62.08% | 17.98% | **2,254,037** | **194.68** |

![OOT Trade-off: Approval Rate vs Bad Rate](artifacts/figures/04_approval_vs_bad_rate.png)

Why `Risk-Based (EP > 0)` earns more profit (`+31,156 EUR` over `Flat Cutoff`) despite a higher bad rate (`17.98%` vs `11.76%`): higher-rate loans (`Interest > 35%`) remain net-profitable at higher PD levels, whereas low-rate loans can become unprofitable even below `PD = 0.30`.

---

## 3. Mondrian Conformal Underwriting ("Gray Zone")

Class-conditional (Mondrian) Split Conformal Prediction computes separate finite-sample nonconformity quantiles `q_0`, `q_1` on `Calib` (`s(x, 0) = p_hat`, `s(x, 1) = 1 - p_hat`) and routes OOT applicants at `alpha = 0.25` (`target coverage = 75%`, `upper_pd_auto_approve = 0.2843`, `q0_threshold = 0.3879`):

| Decision Bucket | Conformal Set | OOT Share | Realized 12M Bad Rate |
|---|---|---:|---:|
| `AUTO_APPROVE` | `{0}` | 58.69% | **11.31%** |
| `MANUAL_REVIEW` (Gray Zone) | `{0, 1}` | 17.73% | 28.80% |
| `AUTO_REJECT` | `{1}` | 23.59% | **39.60%** |

- Realized OOT coverage: **`79.12%` overall**, `81.95%` on non-defaults (`y=0`), `68.51%` on defaults (`y=1`) — illustrating finite-sample coverage sensitivity to conditional distribution shift in `y=1` during 2020.

![Conformal Underwriting Coverage vs Gray Zone Share](artifacts/figures/05_conformal_gray_zone.png)

---

## 4. Explainability, Error Analysis & Drift Monitoring

![SHAP Feature Importance Summary](artifacts/figures/06_shap_summary.png)

![Feature Drift CSI and Score PSI](artifacts/figures/07_drift_psi.png)

- **SHAP Drivers:** `Country`, `Interest`, `LanguageCode`, `CreditScoreEeMini`, `PreviousRepaymentsBeforeLoan`, `HomeOwnershipType`, `Age`, and `LoanDuration` dominate predictions.
- **Error Analysis (`artifacts/reports/error_analysis.csv`):**
  - Top 10 high-confidence False Positives (`p_platt ~ 0.65–0.68`, repaid) are **all Finnish (`FI`) loans** with `36.6–40.2%` interest from early 2020 — reflecting Finland's sharp default drop in 2020 (`~22%`) vs 2017–2018 (`~50%`).
  - Top 10 high-confidence False Negatives (`p_platt ~ 0.035–0.065`, defaulted) are **Estonian (`EE`) low-rate loans** (`9.9%–23.7%`, except one `38.2%`) where Bondora's own PD was also very low (`0.022–0.139`) — idiosyncratic defaults in the safest segment.
- **Drift (`Calib 2019 H2 -> OOT 2020`):** Aggregate Score `PSI = 0.0806` (`< 0.10`), yet feature-level CSI reveals major underlying changes masked by the aggregate score: `AppliedAmount` (`CSI = 0.860`), `Amount` (`CSI = 0.839`), and `Interest` (`CSI = 0.367`) all exceed the `0.25` significant-shift threshold.

---

## Repository Structure

```text
├── configs/
│   └── config.yaml               # Splits, feature whitelist, forbidden leakage list, model & economic params
├── data/
│   ├── raw/                      # LoanData_Bondora.csv (ignored by git)
│   └── processed/                # bondora_clean.parquet (ignored by git)
├── notebooks/
│   ├── 01_eda_and_cohorts.ipynb
│   ├── 03_baseline_woe_logreg.ipynb
│   ├── 04_lgbm_and_calibration.ipynb
│   ├── 05_business_economics.ipynb
│   └── 06_conformal_shap_errors.ipynb
├── src/
│   ├── config.py                 # YAML config loader & path resolver
│   ├── data.py                   # Maturation target, OOT split, Train-frozen categories
│   ├── metrics.py                # AUC, Gini, KS, PR-AUC, Brier, ECE, PSI, CSI
│   ├── economics.py              # Expected/realized 12M profit and policy comparison
│   ├── conformal.py              # Mondrian split conformal prediction & alpha sweep
│   ├── drift.py                  # Standalone PSI/CSI drift report CLI
│   ├── train.py                  # End-to-end training & artifact/report/figure generation
│   └── api.py                    # FastAPI inference service + Pydantic validation
├── tests/
│   ├── test_leakage.py           # Leakage whitelist & strict temporal ordering checks
│   ├── test_conformal_and_metrics.py
│   └── test_api.py               # FastAPI /health and /predict contract tests
├── artifacts/
│   ├── figures/                  # Plots embedded in README
│   ├── models/                   # Serialized model bundle (ignored by git)
│   └── reports/                  # metrics.json, drift_report.csv, error_analysis.csv
├── .github/workflows/ci.yml      # Ruff lint + pytest CI
├── Dockerfile                    # Lightweight serving container (requirements-serve.txt)
├── pyproject.toml
├── requirements.txt
└── requirements-serve.txt
```

---

## Quickstart

### 1. Environment Setup
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```
Place `LoanData_Bondora.csv` into `data/raw/`.

### 2. Run Full Training, Economics, Conformal, SHAP & Drift Pipeline
```powershell
python -m src.train
python -m src.drift --ref calib
```

### 3. Run Linter & Tests
```powershell
ruff check src tests
pytest -q
```

### 4. Serve Inference API (Local or Docker)
```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Or via Docker (after running `python -m src.train`):
```powershell
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```
Swagger UI is available at `http://localhost:8000/docs`.

---

## Limitations & Next Steps

1. **Prior / Concept Shift in 2020:** Under COVID-era tightening, realized 12M PD fell from `29.39%` to `21.08%`, reducing class-1 conformal coverage from `75%` to `68.51%`. Production deployment requires rolling recalibration of Platt parameters and conformal quantiles.
2. **Interest Rate Endogeneity:** `Interest` (`IV = 0.650`) reflects Bondora's own risk-based pricing at origination. If this model were deployed to set interest rates rather than score pre-priced offers, `Interest` would need to be excluded or modeled jointly.
3. **Unit-Economics Assumptions:** Without per-loan recovery cash-flow timelines in the production request, 12M profit relies on fixed portfolio-level `LGD = 0.65`, `cost_of_funds = 8%`, and `k_bal = 0.85`.
4. **Repeat Borrowers:** `UserName` was excluded from features; future iterations could add explicit borrower-level temporal grouping to measure out-of-borrower vs out-of-time generalization separately.
