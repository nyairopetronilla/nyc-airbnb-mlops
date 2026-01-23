# NYC Airbnb End-to-End MLOps Demo
This repository is a fully runnable, end-to-end MLOps demo built on the **NYC Airbnb Open Data** dataset. The goal is to show the complete machine learning lifecycle in a clear and reproducible way, using open-source tools and producing concrete artifacts at every stage.

The core of the project is a **Metaflow pipeline (`nyc_airbnb_flow.py`)** that implements **Stages 1–9**:
1.Business Problem & Data Understanding
2.Data Engineering Pipeline
3.EDA & Experimentation
4.Model Development & Training
5.Model Validation & Testing
6.Model Packaging & Containerization
7.Model Deployment (FastAPI + BentoML)
8.Monitoring & Drift Detection (Evidently)
9.Continuous Retraining Trigger

A lightweight **FastAPI service** loads the exported model bundle and exposes a JSON inference endpoint with Swagger UI.

## Deliverables Included
1. **`nyc_airbnb_flow.py`**  
   Complete Metaflow flow implementing all 9 stages end-to-end.

2. **Notebook: `notebooks/metaflow_run_inspection.ipynb`**  
   Shows how to inspect runs, read artifacts, and capture evidence of Cards/artifacts for reporting.

3. **Inference endpoint (FastAPI)**  
   Service loads the exported model bundle and exposes:
   - `GET /health`
   - `POST /predict`
   - Swagger UI: `http://127.0.0.1:3000/docs`

4. **Monitoring artifacts**
   - `reports/drift_report.html` (HTML drift report)
   - `reports/retrain_flag.json` (retrain decision output)

5. **Artifacts & bundles**
   - `artifacts/model_pipeline.joblib`
   - `artifacts/model_metadata.json`
   - `serving/` bundle for deployment (model + metadata + sample request JSON)

---

## Project Goals (What This Demonstrates)

- A complete **9-stage MLOps workflow** that runs end-to-end with one command
- Reproducible data processing and training (seeded split, stored artifacts)
- Avoid training/serving skew by packaging preprocessing + model as one sklearn Pipeline
- Model artifacts and metadata saved to disk for traceability
- A working local inference API with a clear JSON contract
- Drift monitoring comparing reference vs current data and producing a retrain signal

---

## Success Criteria (How to Verify the Demo)

This demo is considered successful if:
- The flow runs from `start` to `end` without failing:
  - `python nyc_airbnb_flow.py run`
- Artifacts exist:
  - `artifacts/model_pipeline.joblib`
  - `artifacts/model_metadata.json`
- Deployment bundle exists:
  - `serving/model_pipeline.joblib`
  - `serving/model_metadata.json`
  - `serving/sample_request.json`
- Drift outputs exist:
  - `reports/drift_report.html`
  - `reports/retrain_flag.json`
- The FastAPI server starts and `/predict` returns:
  - `predicted_log1p`
  - `predicted_price`

---

## Repository Structure:
- `nyc_airbnb_flow.py`  
  Metaflow pipeline implementing stages 1–9.

- `data/raw/`  
  Local dataset directory (not committed).

- `artifacts/`  
  Exported trained model + metadata (output of packaging stage).

- `serving/`  
  Serving-ready bundle consumed by FastAPI:
  model + metadata + sample request.

- `services/fastapi_app.py`  
  FastAPI service that loads `serving/model_pipeline.joblib`.

- `reports/`  
  Evidence artifacts:
  EDA plot(s), drift report HTML, retrain decision JSON.

- `notebooks/metaflow_run_inspection.ipynb`  
  Run inspection notebook.

- `requirements.txt`  
  Dependencies for local reproducibility.

- `.gitignore`  
  Excludes dataset and local output folders if needed (recommended).

---

## Setup and Running the Project
### Prerequisites

- Python 3.10.x
- pip
- Git
- Browser (for Swagger UI + drift report)

### Dataset Requirement
CSV can be found here: https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

