![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/Status-Pre--Alpha_-orange) 
![Dev](https://img.shields.io/badge/Active_Development-Yes-brightgreen)

**Version:** 0.1.0

A forecasting engine designed to predict Scrub Typhus caseloads using historical clinical data and biological covariates (rainfall, humidity, temperature).

## 🏗️ Architecture & Design

Built with **Modern MLOps Principles**, this system features:
* **Phase 0-3 Architecture:** Strict Data Validation → Statistical Baselines → Feature Engineering → Hyperparameter Tuning.
* **Separation of Concerns:** Distinct pipelines for **Training** (artifact generation) and **Inference** (low-latency prediction).
* **State-of-the-Art Models:** Utilizes Nixtla's `StatsForecast` (AutoARIMA, ETS) and `MLForecast` (LightGBM with recursive lag generation).
* **Type Safety:** Powered by `Pydantic` v2 and `Pandera` for robust runtime validation.

---

## :rocket: Quick Start

### 1. Installation
Ensure you have Python 3.10+. We recommend using `uv` or `pip`.

```bash
# Clone the repository
git clone [https://github.com/your-org/stforecast1.git](https://github.com/your-org/stforecast1.git)
cd stforecast1

# Install dependencies
pip install -e .
```

