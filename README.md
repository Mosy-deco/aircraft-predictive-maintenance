# ✈️ Aircraft Engine Predictive Maintenance

> Predicting **Remaining Useful Life (RUL)** of turbofan engines using sensor telemetry and machine learning.

---

## Overview

Aircraft engines generate thousands of sensor readings per flight cycle. This project builds a machine-learning pipeline that ingests multi-sensor time series data and predicts **how many flight cycles remain** before a maintenance event is required.

This directly addresses one of aviation's costliest problems: **unplanned engine downtime** costs airlines an estimated $150,000–$500,000 per event.

The dataset structure mirrors the **NASA C-MAPSS Turbofan Engine Degradation Simulation** benchmark, widely used in prognostics and health management (PHM) research.

---

## Results

| Model             | MAE (cycles) | RMSE | R² Score |
|-------------------|:------------:|:----:|:--------:|
| Random Forest     | **0.47**     | 0.84 | **0.998** |
| Gradient Boosting | 2.21         | 2.79 | 0.982    |
| XGBoost           | 2.56         | 3.27 | 0.976    |
| Ridge Regression  | 11.84        | 14.0 | 0.553    |

---

## Features & Approach

### Data
- 100 simulated turbofan engines across 3 operating conditions
- 21 sensors: temperatures, pressures, fan/core speeds, fuel flow ratio
- ~26,000 training cycles; evaluation on held-out truncated sequences

### Feature Engineering
| Feature type | Description |
|---|---|
| **Baseline delta** | Each sensor minus its cycle-1 value — removes inter-engine variation |
| **Rolling mean/std** | 10- and 30-cycle windows — captures recent degradation trend |
| **Slope** | Linear regression slope over last 30 cycles — degradation rate |
| **Absolute cycle** | Raw cycle count — strong prior for remaining life |

### Target
RUL is clipped at 125 cycles (piecewise-linear target). Engines with RUL > 125 are treated as "healthy" — the model focuses on the critical degradation window.

---

## Project Structure

```
aircraft-predictive-maintenance/
├── src/
│   ├── generate_data.py   # Synthetic C-MAPSS dataset generator
│   ├── features.py        # Feature engineering pipeline
│   └── train.py           # Model training & evaluation
├── dashboard/
│   └── app.py             # Streamlit interactive dashboard
├── data/
│   ├── raw/               # Generated train/test CSV files
│   └── processed/         # Model predictions & processed features
├── models/                # Serialized models + metrics.json
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
python src/generate_data.py

# 3. Train models
python src/train.py

# 4. Launch dashboard
streamlit run dashboard/app.py
```

---

## Dashboard

The Streamlit dashboard provides:
- **Model comparison** — MAE / R² across all 4 models
- **Predicted vs Actual** scatter plot
- **Engine degradation explorer** — sensor trends over time per engine
- **Fleet risk overview** — traffic-light classification (Critical / Warning / Healthy)

---

## Why This Matters

| Problem | This project addresses |
|---|---|
| Unplanned downtime | Predict failures before they happen |
| Over-maintenance | Only service when truly needed |
| Fleet risk visibility | Real-time health dashboard per engine |

---

## References

- Saxena, A. et al. (2008). *Damage propagation modeling for aircraft engine run-to-failure simulation.* NASA Ames Research Center.
- [NASA C-MAPSS Dataset](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
