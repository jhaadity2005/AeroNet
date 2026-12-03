# AeroNet ANN — Air Quality Prediction System

A full-stack Air Quality Index (AQI) forecasting and health-risk screening system powered by a **Dual-Head Deep Artificial Neural Network (ANN)** (`10 -> 64 -> 32 -> [Regression AQI, 6-Class Softmax Category]`), paired with official **India CPCB National AQI** sub-index calculations and **WHO 2021 Global Air Quality Guideline** exceedance checks.

## Features
- **Dual-Head Deep ANN (`ml/ann_model.py`)**: Pure vectorized NumPy `float32` MLP with He initialization, ReLU + Dropout, L2 weight decay, Mini-Batch Adam, and chronological 70/15/15 train/validation/test splitting.
- **Real Open Dataset Support**: Train directly on [UCI Beijing Multi-Site Air Quality (420,768 rows, CC BY 4.0)](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) or [Kaggle Air Quality Data in India 2015–2024 (CC0)](https://www.kaggle.com/datasets/ankushpanday1/air-quality-data-in-india-2015-2024/) via `--csv`.
- **FastAPI Backend (`backend/main.py`)**: Serves `index.html` at `GET /`, live ANN inference at `POST /api/predict` with Pydantic sensor-bound validation, and model metrics at `GET /api/metrics`.
- **GitHub Pages Ready (`index.html`)**: Includes exported ANN weights for instant offline browser inference when hosted statically, and automatically switches to live `POST /api/predict` when run via FastAPI.

## Quick Start
```bash
pip install -r requirements.txt

# 1. Train on real CSV (recommended) or run the 100k-row synthetic stress-test benchmark
python -m ml.ann_model --benchmark-rows 100000 --epochs 15
# python -m ml.ann_model --csv data/city_day.csv --epochs 25

# 2. Run automated tests
python -m unittest discover -s backend/tests -v

# 3. Launch the live web app + API
uvicorn backend.main:app --reload --port 8000
```

## Standards & References
- [CPCB National Air Quality Index (India, 2014)](https://www.pib.gov.in/newsite/printrelease.aspx?relid=110654)
- [WHO Global Air Quality Guidelines (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12052406/)
- [UCI Beijing Multi-Site Air-Quality Data Set (#501)](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- [Kaggle Air Quality Data in India (2015–2024)](https://www.kaggle.com/datasets/ankushpanday1/air-quality-data-in-india-2015-2024/)
