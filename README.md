# Medical Appointment No-Show Prediction — End-to-End ML on Microsoft Fabric

An experimental end-to-end machine learning solution built entirely on **Microsoft Fabric**, demonstrating the full ML lifecycle: from data ingestion in a Lakehouse, through model training and comparison, to deployment and monitoring. Using a medical appointment no-show dataset.

## Business Problem

Missed medical appointments cost healthcare systems billions annually. This solution predicts the likelihood of a patient not showing up for their scheduled appointment, enabling clinics to overbook intelligently, send targeted reminders, or reallocate resources.

## Dataset

**Source:** [Kaggle — Medical Appointment No-Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments)  
**Files:**
- `data/NoShow-KaggleV2-May-2016.csv` — Original dataset (~110K records, 14 columns), used in Phases 1–6
- `data/NoShow-KaggleV2-May-2016_retrain.csv` — Extended dataset (~293K records, same 14 columns), used by the Phase 7 retrain pipeline to simulate accumulated historical data

| Column | Description |
|---|---|
| PatientId | Unique patient identifier |
| AppointmentID | Unique appointment identifier |
| Gender | M / F |
| ScheduledDay | Timestamp when the appointment was booked |
| AppointmentDay | Date of the actual appointment |
| Age | Patient age |
| Neighbourhood | Clinic location |
| Scholarship | Enrolled in Bolsa Família welfare program (0/1) |
| Hipertension | Has hypertension (0/1) |
| Diabetes | Has diabetes (0/1) |
| Alcoholism | Has alcoholism (0/1) |
| Handcap | Has a handicap (0–4 scale) |
| SMS_received | Received SMS reminder (0/1) |
| **No-show** | **Target — "Yes" = missed, "No" = attended** |

---

## Solution Architecture

```mermaid
flowchart LR
    subgraph Fabric["Microsoft Fabric Workspace"]
        direction LR

        Pipeline["Data Pipeline\n(Ingest)"] --> Lakehouse["Lakehouse\n(Delta Tables)"]
        Lakehouse --> Notebooks["Notebooks\n(EDA / Train)"]
        Notebooks --> Registry["ML Model\nRegistry"]
        Registry --> Deployed["Deployed\nModel"]

        Deployed --> Predict["PREDICT()\nSpark / Power BI"]
        Predict --> MLOps["MLOps Pipeline\nRetrain · Validate · Promote"]
        MLOps --> Monitoring["Monitoring\nData drift · Performance · Prediction logs"]
        Monitoring -.->|drift / degradation| MLOps
        MLOps -.->|activate validated version| Deployed
    end
```

---

## Phases & Artifacts

The solution is implemented across **8 phases**, each with its own Fabric notebook and supporting artifacts.

### Phase 1 — Data Ingestion & Lakehouse Setup
> **Fabric capabilities:** Lakehouse, Data Pipelines, Spark

| What | Details |
|---|---|
| Goal | Upload CSV to Lakehouse, create a Delta table |
| Notebook | `notebooks/01_data_ingestion.ipynb` |
| Key activities | Create Lakehouse → Upload CSV → Load into Spark DataFrame → Write as Delta table → Validate row counts |
| Fabric features | Lakehouse file upload, `spark.read.csv`, Delta Lake tables |

### Phase 2 — Data Exploration, Cleanup & Feature Engineering
> **Fabric capabilities:** Notebooks (PySpark + pandas), Data Wrangler

| What | Details |
|---|---|
| Goal | Understand the data, fix quality issues, engineer predictive features |
| Notebook | `notebooks/02_data_exploration_and_features.ipynb` |
| Key activities | |
| — Exploration | Distribution plots, class balance analysis (target ~80/20), age distribution, no-show rate by categorical features |
| — Cleanup | Fix column name typos (`Hipertension`→`Hypertension`, `Handcap`→`Handicap`, `No-show`→`NoShow`), remove invalid ages (< 0 or > 115), parse datetimes |
| — Target encoding | Convert `NoShow` from string ("Yes"/"No") to binary int (1/0) — required for all ML frameworks |
| — Feature: `WaitingDays` | Days between scheduling and appointment date — longer waits → higher no-show |
| — Feature: `AppointmentYear`, `AppointmentMonth`, `AppointmentDate` | Year, month, and day-of-month from appointment date (`AppointmentYear` is dropped before saving — only one year in the dataset) |
| — Feature: `DayOfWeek` | Day of week from appointment date (0=Mon, 6=Sun) — `IsWeekend` removed (SHAP=0.000) |
| — Feature: `ScheduledHour`, `ScheduledPartOfDay` | Hour and part of day (Morning/Afternoon/Evening/Night) from scheduling timestamp |
| — Feature: `AgeGroup` | Ages bucketed into Infant/Child/Teen/YoungAdult/Adult/Senior/Elderly |
| — Feature: `PriorNoShows` | Cumulative count of prior no-shows for this patient — `HasPriorNoShow` removed (redundant binary subset) |
| — Feature: `PriorAppointments`, `NoShowRate_PerPatient` | Number of prior appointments and historical no-show rate per patient — distinguishes a 2/2 no-show patient from a 2/20 patient |
| — Feature: `ConditionCount` | Sum of chronic conditions (Hypertension + Diabetes + Alcoholism + Handicap) |
| — Feature: `WaitingDays_Binned` | Waiting days bucketed into SameDay/Short/Medium/Long/VeryLong — captures non-linear wait-time effect for linear models |
| — Feature: `Neighbourhood_TE` | K-fold target-encoded neighbourhood no-show rate — converts ~80 unique locations into a single numeric feature without leakage (smoothed Bayesian prior) |
| — One-hot encoding | `ScheduledPartOfDay`, `AgeGroup`, `Gender`, `WaitingDays_Binned` one-hot encoded (`drop_first=True` to avoid multicollinearity) |
| — Correlation analysis | Heatmap of all numeric features + ranked correlation with target |
| Output | Clean Delta table `dbo.noshow_features` in Lakehouse |

### Phase 3 — Model Development
> **Fabric capabilities:** Notebooks, MLflow (native integration), Fabric ML experiment tracking

| What | Details |
|---|---|
| Goal | Train two contrasting models, with and without SMOTE, and log all runs with MLflow |
| Notebook | `notebooks/03_model_training.ipynb` |
| Key activities | |
| — Experiment setup | Create Fabric ML Experiment, configure MLflow autologging |
| — Model 1: LightGBM | Gradient boosting model — handles non-linear relationships, mixed feature types, and class imbalance natively |
| — Model 2: XGBoost | Second tree-based gradient booster — regularisation options and scale_pos_weight for imbalanced classes |
| — Train/test split | Stratified 80/20 split to preserve class balance |
| — SMOTE comparison | Train each model **twice**: once without SMOTE (raw imbalanced data) and once with SMOTE oversampling on the training set only. This produces **4 MLflow runs** (2 models × 2 sampling strategies) to quantify the impact of rebalancing |
| — Logging | Log parameters (incl. `smote=True/False`), metrics (**F1 as primary**, plus accuracy, precision, recall, AUC-ROC), confusion matrix, and model artifacts for all 4 runs |
| — Initial comparison | Side-by-side metric comparison in MLflow — does SMOTE improve F1 for the minority (no-show) class? |
| Framework | scikit-learn, imbalanced-learn (SMOTE), LightGBM, XGBoost, MLflow |

### Phase 4 — Model Evaluation & Feature Selection
> **Fabric capabilities:** MLflow experiment UI, Notebooks

| What | Details |
|---|---|
| Goal | Rigorously evaluate the best models from Phase 3 using F1 as the primary metric |
| Notebook | `notebooks/04_model_evaluation.ipynb` |
| Key activities | |
| — Primary metric | **F1-score** (balances precision and recall — critical when both false positives and false negatives carry business cost) |
| — Classification reports | Per-model classification report (precision, recall, F1 per class) |
| — SMOTE impact analysis | Compare F1, precision, and recall between SMOTE and non-SMOTE variants of each model |
| — Threshold tuning | Optimize decision threshold to maximize F1 per model |
| — Cross-validation | Stratified k-fold CV to assess F1 stability across folds |
| — Feature importance | SHAP values (bar + beeswarm plots) for model interpretability |
| — Feature reduction | Drop bottom 20% SHAP features → retrain → compare F1; log lean model to MLflow if viable |
| — Bias analysis | Per-group F1/precision/recall across Gender, Age, Scholarship |
| — Fairness mitigation | Per-group threshold tuning to reduce F1 gap across demographic groups |

### Phase 5 — Model Comparison & Final Selection
> **Fabric capabilities:** MLflow experiment comparison UI, Notebooks

| What | Details |
|---|---|
| Goal | Compare multiple algorithms and select the best performer |
| Notebook | `notebooks/05_model_comparison.ipynb` |
| Key activities | |
| — Candidate models | LightGBM and XGBoost — both trained fresh with per-model SMOTE strategy and feature selection from Phase 4 |
| — Hyperparameter tuning | Optuna Bayesian optimization (50 trials per model, 100 total) with 3-fold CV and SMOTE inside imblearn pipeline — tunes each candidate independently |
| — SMOTE strategy | Per-model: Phase 4 recommendations are applied individually so each model enters Optuna tuning with its optimal setup |
| — Fair comparison | Same train/test split, same preprocessing pipeline, same CV folds |
| — MLflow comparison | All runs logged to same experiment → use Fabric UI to compare side-by-side |
| — Selection | Pick best model based on **F1-score** (primary) with AUC-ROC as tiebreaker |
| — Registration | Register winning model in Fabric ML Model Registry |

### Phase 6 — Batch Scoring & Real-Time Endpoint
> **Fabric capabilities:** ML Model Registry, PREDICT function, ML Model Endpoints (Preview), Power BI integration

| What | Details |
|---|---|
| Goal | Deploy the model for batch predictions and real-time serving |
| Notebook | `notebooks/06_scoring_and_serving.ipynb` |
| Key activities | |
| — Load registered model | Load winning model from Fabric ML Model Registry (no retraining) |
| — Batch scoring | Score full dataset → predictions + probabilities + risk tiers |
| — Risk tiers | High (≥0.40) / Medium (≥0.25) / Low (<0.25) — configurable thresholds for operational actions |
| — Predictions table | Write `dbo.noshow_predictions` Delta table — ready for Power BI |
| — Fabric PREDICT | Demonstrate `MLFlowTransformer` (PySpark) for Fabric PREDICT |
| — Real-time endpoint | Serve predictions from the active Fabric ML model endpoint version → REST API for instant predictions (Preview) |
| — Scheduling | Guidance for Data Pipeline automation (nightly batch + on-demand real-time) |

**Deployment methods:**

| Method | Type | Details |
|---|---|---|
| `model.predict()` | Batch (notebook) | Python-based scoring in notebook, write to Delta table |
| `MLFlowTransformer` | Batch (PySpark) | Fabric PREDICT via `synapse.ml.predict` — works on Spark DataFrames |
| **ML Model Endpoint** | **Real-time (REST API)** | Built-in endpoint per model version — Sklearn, LightGBM, XGBoost, Keras supported (Preview) |
| Scheduled Pipeline | Automated batch | Data Pipeline triggers notebook on schedule |
| Power BI | Reporting | Direct model binding in Power BI semantic models |

### Phase 7 — Productionalization & MLOps Pipeline
> **Fabric capabilities:** ML Model Registry, ML model endpoints, Data Pipelines, Fabric Environments, Notebooks

| What | Details |
|---|---|
| Goal | Transform the manual ML workflow into an automated, production-grade system |
| Notebook | `notebooks/07_productionalization.ipynb` |
| Key activities | |
| — Environment management | Fabric Environment with pinned library versions for reproducibility |
| — Endpoint version control | Production serving resolves the active endpoint version at runtime |
| — Prediction audit logging | Every prediction logged to `dbo.noshow_prediction_log` with model version, timestamp, feature hash |
| — Data ingestion (retrain) | `pipeline/a_retrain_data_ingestion.ipynb` — load the extended retrain CSV (~293K rows) into `dbo.noshow_retrain_raw` |
| — Feature engineering (retrain) | `pipeline/b_feature_engineering.ipynb` — transform raw → `dbo.noshow_retrain_features` (mirrors NB 02) |
| — Automated retraining | `pipeline/c_retrain.ipynb` — XGBoost retrain on the extended dataset + CalibratedClassifierCV + threshold tuning, register candidate version |
| — Validation gate | `pipeline/d_validate.ipynb` — compare active vs candidate on F1 improvement, AUC, ECE, Brier, threshold-aware CV F1, and bias checks; output go/no-go decision |
| — Model promotion | `pipeline/e_promote.ipynb` — activate candidate endpoint version on approval, keep active version on rejection |
| — End-to-end pipeline | Fabric Data Pipeline: Ingest → Feature Eng. → Retrain → Validate → Promote → Score |
| — Scheduling & triggers | Weekly retrain, daily scoring, event-driven triggers |
| — Error handling | Fail-safe defaults — active endpoint version never changed on unexpected failure |
| — Lineage & reproducibility | Full traceability from data → model → predictions via MLflow + Delta tables |

**Pipeline notebooks** (in `notebooks/pipeline/` folder):

| Notebook | Purpose |
|---|---|
| `pipeline/a_retrain_data_ingestion.ipynb` | Ingest extended retrain CSV (~293K rows) into `dbo.noshow_retrain_raw` |
| `pipeline/b_feature_engineering.ipynb` | Transform `dbo.noshow_retrain_raw` → `dbo.noshow_retrain_features` (same steps as NB 02, no EDA) |
| `pipeline/c_retrain.ipynb` | XGBoost retrain on extended dataset + CalibratedClassifierCV + threshold tuning, register candidate |
| `pipeline/d_validate.ipynb` | Compare candidate vs active endpoint version, output PROMOTE/REJECT |
| `pipeline/e_promote.ipynb` | Activate candidate endpoint version or keep current active version |

### Fabric REST Helper Logic (Self-contained)

To make execution robust in Fabric UI and pipeline runs, endpoint-discovery helper logic is now embedded directly in each consumer notebook.

Each helper block provides:

- bearer token acquisition from notebook runtime context
- workspace ID resolution (runtime helpers + context fallback)
- model ID resolution in workspace registry
- endpoint version listing and active-version detection
- robust version extraction across API schema variants

Notebooks with local helper blocks:

- `notebooks/06_scoring_and_serving.ipynb`
- `notebooks/07_productionalization.ipynb`
- `notebooks/pipeline/c_retrain.ipynb`
- `notebooks/pipeline/d_validate.ipynb`
- `notebooks/pipeline/e_promote.ipynb`

Maintenance rule:

- Keep helper behavior aligned across notebooks 06, 07, and pipeline c/d/e when making endpoint-discovery changes.

**Production pipeline flow:**

```mermaid
flowchart TD
    classDef pipeline fill:#4A90D9,stroke:#2C5F8A,color:#fff
    classDef decision fill:#F5A623,stroke:#C47D1A,color:#fff
    classDef success fill:#7ED321,stroke:#5CA018,color:#fff
    classDef reject fill:#D0021B,stroke:#9B0114,color:#fff
    classDef data fill:#9B59B6,stroke:#6C3483,color:#fff
    classDef monitor fill:#1ABC9C,stroke:#148F77,color:#fff
    classDef manual fill:#E74C3C,stroke:#C0392B,color:#fff

    T(("Trigger<br/>schedule / event")):::pipeline

    T --> S1["1. Ingest CSV<br/>pipeline/a_retrain_data_ingestion<br/>CSV → dbo.noshow_retrain_raw"]:::pipeline
    S1 --> S1b["2. Feature Engineering<br/>pipeline/b_feature_engineering<br/>raw → dbo.noshow_retrain_features"]:::pipeline
    S1b --> S3["3. Retrain Model<br/>pipeline/c_retrain<br/>XGBoost + calibrate + threshold"]:::pipeline
    S3 --> S3a[("Register candidate<br/>version")]:::data
    S3a --> S4["4. Validate<br/>pipeline/d_validate<br/>F1 - AUC - ECE - Bias checks"]:::decision

    S4 -->|"All checks pass"| S5["5a. Promote Candidate<br/>pipeline/e_promote<br/>Activate candidate endpoint version"]:::success
    S4 -->|"Any check fails"| S6["5b. Reject and Log<br/>pipeline/e_promote<br/>Keep current active version"]:::reject

    S6 --> S6a["MANUAL: Investigate<br/>rejection reason"]:::manual

    S5 --> S5a[("candidate version<br/>becomes active<br/>endpoint version")]:::data
    S5a --> S7["6. Batch Score<br/>06_scoring_and_serving<br/>Using new active version"]:::pipeline
    S6a -.-> S7b["6. Batch Score<br/>06_scoring_and_serving<br/>Using current active version"]:::pipeline

    S7 --> S8["7. Log Predictions<br/>audit table"]:::data
    S7b --> S8

    S8 --> S9["8. Monitoring<br/>08_monitoring<br/>Drift - Performance - Alerts"]:::monitor
    S9 -.->|"Drift detected"| T
    S9 -.->|"Degradation"| S9a["MANUAL: Review<br/>and decide action"]:::manual
    S9a -.-> T
```

### Phase 8 — Monitoring & Observability
> **Fabric capabilities:** Notebooks, Data Pipelines, Power BI, Eventhouse (optional)

| What | Details |
|---|---|
| Goal | Track model health, data quality, and prediction behaviour over time |
| Notebook | `notebooks/08_monitoring.ipynb` |
| Key activities | |
| — Feature drift (PSI) | Compare feature distributions (training baseline vs. current data) using Population Stability Index per feature. **New** thresholds: PSI > 0.10 warning, > 0.20 alert |
| — Feature drift (KS test) | Kolmogorov–Smirnov two-sample test on continuous features. **New** threshold: α = 0.01 |
| — Prediction drift | Monitor mean probability, positive-prediction rate, and risk-tier proportions over time. **New** thresholds: probability shift > 5pp, risk tier shift > 10pp |
| — Scoring volume & health | Daily throughput, model-version distribution, batch vs. real-time breakdown. **New** threshold: volume drop > 50% vs 7-day average |
| — Performance tracking | If ground truth available: F1, AUC, precision, recall over time. **New** threshold: `MONITORING_F1_DROP_ALERT = 0.02` (different from promotion gate `MIN_F1_IMPROVEMENT = 0.0`) |
| — Calibration monitoring | Reliability diagrams, ECE, Brier trends. **Reused** thresholds: `MAX_ECE = 0.08`, `MAX_BRIER_DELTA = 0.003` (from NB 07 / `d_validate`) |
| — Fairness monitoring | Per-group positive-prediction rates and F1. **Reused** thresholds: `MAX_BIAS_GAP = 0.10`, `MIN_GROUP_CV_F1 = 0.40` (from NB 07 / `d_validate`) |
| — Promotion history | Version timeline, PROMOTE/REJECT decisions, F1 progression across candidates |
| — Monitoring log | Persist summary per run to **new** `dbo.noshow_monitoring_log` Delta table for Power BI dashboards |
| — Alerting | Pipeline exit value for conditional branching → Teams webhook / Data Activator / Power BI alerts |

---

## What Fabric Covers vs. What Needs Workarounds

| ML Lifecycle Stage | Fully in Fabric? | Notes |
|---|---|---|
| Data storage & Delta tables | ✅ Yes | Lakehouse + Delta Lake |
| Data exploration & EDA | ✅ Yes | Notebooks + Data Wrangler |
| Feature engineering | ✅ Yes | PySpark / pandas in notebooks |
| Experiment tracking | ✅ Yes | MLflow natively integrated |
| Model training | ✅ Yes | scikit-learn, LightGBM, XGBoost in notebooks |
| Model comparison | ✅ Yes | MLflow experiment UI |
| Model registry | ✅ Yes | Fabric ML Model Registry |
| Batch scoring | ✅ Yes | PREDICT function (Spark, Power BI) |
| Real-time REST API endpoint | ✅ Yes (Preview) | ML model endpoints — built-in REST API per model version, auto-scaling, auto-sleep |
| Endpoint version management | ✅ Yes | Fabric ML model endpoint activation + version control |
| Automated retraining | ✅ Yes | Data Pipelines + scheduled notebooks |
| Validation gates | ✅ Yes | Custom notebook with go/no-go logic |
| Data drift monitoring | ✅ Yes | Custom notebook + Power BI dashboard |
| Model performance monitoring | ✅ Yes | Custom notebook + Delta log tables |
| Alerting on degradation | ⚠️ Partial | Pipeline + Data Activator (preview) or external (Logic Apps) |

---

## Repository Structure

```
fabric-ml-noshow/
├── README.md                              ← This file
├── data/
│   ├── NoShow-KaggleV2-May-2016.csv       ← Original dataset (~110K rows)
│   └── NoShow-KaggleV2-May-2016_retrain.csv ← Extended dataset (~293K rows) for retrain pipeline
├── notebooks/
│   ├── 01_data_ingestion.ipynb                 ← Phase 1: CSV → Lakehouse Delta table
│   ├── 02_data_exploration_and_features.ipynb  ← Phase 2: EDA + feature engineering
│   ├── 03_model_training.ipynb                 ← Phase 3: Baseline models + MLflow
│   ├── 04_model_evaluation.ipynb               ← Phase 4: Deep evaluation & feature selection
│   ├── 05_model_comparison.ipynb               ← Phase 5: Multi-model comparison & final selection
│   ├── 06_scoring_and_serving.ipynb            ← Phase 6: Batch scoring + real-time endpoint
│   ├── 07_productionalization.ipynb            ← Phase 7: MLOps pipeline + endpoint-based promotion
│   ├── 08_monitoring.ipynb                     ← Phase 8: Drift detection, performance tracking & alerting
│   └── pipeline/
│       ├── a_retrain_data_ingestion.ipynb ← Ingest extended retrain CSV (~293K rows) → dbo.noshow_retrain_raw
│       ├── b_feature_engineering.ipynb    ← Raw → dbo.noshow_retrain_features (mirrors NB 02)
│       ├── c_retrain.ipynb                ← Automated retraining (called by pipeline)
│       ├── d_validate.ipynb               ← Candidate vs active endpoint validation gate
│       └── e_promote.ipynb                ← Model promotion or rejection
├── .gitignore
└── requirements.txt                        ← Python dependencies (Fabric + local dev)
```

---

## Scaling to Larger Datasets

This solution uses `toPandas()` to convert Spark DataFrames to pandas for exploration and plotting. At ~110K rows this is instantaneous, but for larger datasets you'll need to adapt:

| Dataset Size | Approach | Details |
|---|---|---|
| Up to ~5M rows | **Works as-is** | `toPandas()` fits in Spark driver memory with default settings |
| 1M–50M rows | **Sample first** | `df.sample(fraction=0.1).toPandas()` — use a random sample for EDA, keep full data in Spark for training |
| 50M+ rows | **Stay in PySpark** | Use `df.describe()`, `df.groupBy().agg()`, and Fabric's built-in `display()` for charts — no pandas needed |
| Any size | **pandas API on Spark** | `import pyspark.pandas as ps` — pandas syntax that runs as distributed Spark operations behind the scenes |
| Any size | **Spark-native plotting** | Fabric's `display(df)` renders interactive charts directly from Spark DataFrames |
| If pandas is required | **Increase driver memory** | Configure `spark.driver.memory` in Fabric environment settings (e.g., `8g` → `16g`) |

The notebooks are structured so the pandas-dependent sections (EDA plots, feature engineering) are isolated. For a production pipeline on large data, replace those sections with PySpark equivalents while keeping the rest (Delta I/O, MLflow logging, deployment) unchanged.

---

## Prerequisites

- Microsoft Fabric workspace (start with F4 or F8)
- Fabric-enabled capacity with ML workloads enabled
- Python 3.10+ (Fabric runtime)
- Libraries: scikit-learn, lightgbm, xgboost, mlflow, shap, matplotlib, seaborn

---

## Getting Started

1. **Create a Fabric Workspace** with Fabric capacity connected
2. **Create a Lakehouse** — Named `noshow_lakehouse`
3. **Upload the datasets** — Upload `data/NoShow-KaggleV2-May-2016.csv` and `data/NoShow-KaggleV2-May-2016_retrain.csv` to the Lakehouse Files section
4. **Import notebooks** — Upload all notebooks from `notebooks/` to the workspace
5. **Run Phase 1–7** sequentially — Each notebook builds on the previous phase's outputs

## Recommended Run Order

Use this order for a clean first-time walkthrough in Fabric.

### A) One-time setup / baseline build

1. `notebooks/01_data_ingestion.ipynb`
2. `notebooks/02_data_exploration_and_features.ipynb`
3. `notebooks/03_model_training.ipynb`
4. `notebooks/04_model_evaluation.ipynb`
5. `notebooks/05_model_comparison.ipynb`
6. `notebooks/06_scoring_and_serving.ipynb`
7. `notebooks/07_productionalization.ipynb`
8. `notebooks/08_monitoring.ipynb`

### B) Retrain pipeline order (can be scheduled based on retrain data)

1. `notebooks/pipeline/a_retrain_data_ingestion.ipynb`
2. `notebooks/pipeline/b_feature_engineering.ipynb`
3. `notebooks/pipeline/c_retrain.ipynb`
4. `notebooks/pipeline/d_validate.ipynb`
5. `notebooks/pipeline/e_promote.ipynb`
6. `notebooks/06_scoring_and_serving.ipynb` (batch scoring with active endpoint version)
7. `notebooks/08_monitoring.ipynb`

### C) Important execution notes

- Notebooks 06, 07, and pipeline c/d/e include local endpoint-discovery helper code; no cross-notebook helper loading dependency is required.
- Run each notebook top-to-bottom in a single session when possible to avoid missing state.
- If running only the pipeline notebooks, make sure baseline assets (model registry + endpoint setup from Phase 7) already exist.

---

## Optional — Validation Notifications

The validation gate (`pipeline/d_validate.ipynb`) writes every decision to the `dbo.noshow_promotion_log` Delta table. If you also want push notifications when a model is validated, you can extend the notebook with one of the approaches below.

### Option A: Teams Webhook (Adaptive Card)

Send a color-coded Adaptive Card to a Teams channel with the validation decision and per-check results.

**Setup:**

1. In Microsoft Teams, go to the target channel → **⋯** → **Connectors** → **Incoming Webhook** → **Configure**
2. Name it (e.g. `ML Validation Bot`), create it, and copy the webhook URL
3. In `d_validate.ipynb`, add a code cell after the "Write Validation Result" cell:

```python
import requests as _requests

TEAMS_WEBHOOK_URL = ""  # paste your webhook URL here

if TEAMS_WEBHOOK_URL:
    card_payload = {
        "type": "message",
        "attachments": [{
            "contentType": "application/vnd.microsoft.card.adaptive",
            "content": {
                "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                "type": "AdaptiveCard",
                "version": "1.4",
                "body": [
                    {
                        "type": "Container",
                        "style": "Good" if decision == "PROMOTE" else "Attention",
                        "items": [{"type": "TextBlock", "size": "Large", "weight": "Bolder",
                                   "text": f"{'🟢' if decision == 'PROMOTE' else '🔴'} Model Validation: {decision}"}],
                        "bleed": True,
                    },
                    {
                        "type": "FactSet",
                        "facts": [
                            {"title": "Candidate version", "value": f"v{cand_metrics['version']}"},
                            {"title": "Candidate F1",      "value": f"{cand_metrics['f1']:.4f}"},
                            {"title": "Decision",          "value": decision},
                        ],
                    },
                ],
            },
        }],
    }
    resp = _requests.post(TEAMS_WEBHOOK_URL, json=card_payload, timeout=15)
    print(f"Teams: HTTP {resp.status_code}")
```

### Option B: Email via Microsoft Graph API

Send a formatted HTML email as the notebook-running user. An example on how to e-mail through a Python notebook can be found [here](https://github.com/Ventilios/notebooks/blob/main/email_using_graph_api.ipynb).

**Prerequisites:** Be aware that the Fabric identity that is used needs the `Mail.Send` Microsoft Graph [permission](https://learn.microsoft.com/en-us/graph/api/user-sendmail?view=graph-rest-1.0&tabs=http). When more granular permissions are needed review [Role Based Access Control for Applications in Exchange Online](https://learn.microsoft.com/en-us/exchange/permissions-exo/application-rbac).

### Option C: External (Logic App / Power Automate)

For environments where Graph permissions are restricted, trigger an HTTP-based Logic App or Power Automate flow from the notebook and let it handle the email/Teams routing.

---

## License & Warning

This project is provided as a learning sample showcasing Fabric capabilities. 
The dataset is from [Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) under CC BY 4.0.
