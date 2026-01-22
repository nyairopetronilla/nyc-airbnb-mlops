# NYC Airbnb MLOps Demo (Metaflow + BentoML + Evidently)

End-to-end open-source MLOps demo on NYC Airbnb Open Data.

## Deliverables
- `nyc_airbnb_flow.py` – Metaflow pipeline
- Notebook – run inspection + Metaflow cards
- `drift_report.html` + FastAPI inference endpoint (BentoML)
- README – screenshots + explanation of 9 stages

## Quickstart
```bash
pip install -r requirements.txt
python nyc_airbnb_flow.py run

## Dataset
Place the NYC Airbnb Open Data CSV at:

`data/raw/AB_NYC_2019.csv`

(Kept out of git by design.)
