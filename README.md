# 📈 Sales Forecasting Dashboard
### Time Series Forecasting with ARIMA, SARIMA, Prophet and Gemini AI

![Python](https://img.shields.io/badge/Python-3.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![Prophet](https://img.shields.io/badge/Prophet-Meta-orange)
![Gemini](https://img.shields.io/badge/Gemini_AI-Google-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📌 Project Overview

Retail businesses need reliable sales forecasts to plan inventory, staffing, and
marketing budgets 3–6 months ahead. A missed forecast in either direction means
either stockouts (lost revenue) or overstock (wasted capital).

This project builds an end-to-end monthly sales forecasting pipeline on the
Superstore retail dataset, comparing three progressively sophisticated models —
ARIMA, SARIMA, and Prophet — and deploying the best-performing model as an
interactive Streamlit dashboard with Gemini AI integration for business-readable
narrative insights.

**Business question answered:** *"Will we hit our Q4 revenue target, and which
months should we plan our peak inventory around?"*

---

## 🧑‍💼 Author Background

**Himanshu Renwal** — transitioning from 8+ years of Business Development
(Banking, EdTech, IT Recruitment) to Data Science.

This project bridges that transition deliberately. The business framing — inventory
planning, Q4 peak forecasting, stakeholder-readable summaries — comes from lived BD
experience. The technical pipeline — stationarity testing, seasonal decomposition,
ARIMA parameter selection, Prophet holiday modelling — comes from this project.

The combination is the point: a data scientist who understands what the numbers mean
for a business is more valuable than one who only knows the mathematics.

---

## 🗂️ Project Structure

```
sales-forecasting/
├── app.py                    ← Streamlit dashboard (6 tabs + Gemini AI)
├── sales_forecasting.ipynb   ← Full analysis notebook (EDA → modelling → evaluation)
├── generate_test_data.py     ← Script to generate synthetic test data
├── requirements.txt          ← All dependencies
├── .env.example              ← API key template (copy to .env and add your key)
├── .gitignore                ← Excludes .env, CSV files, __pycache__
└── README.md                 ← This file
```

---

## 📊 Dataset

**Sample Superstore Sales Dataset** — Kaggle

- 9,994 retail transactions · January 2014 to December 2017
- Columns used: `Order Date`, `Sales`
- Aggregated from daily transactions to **48 monthly data points**
- Download from:
  `https://www.kaggle.com/datasets/vivek468/superstore-dataset-final`
- Save as `superstore.csv` in the project root

> The dataset is not included in this repository (Kaggle redistribution policy).

---

## 🔬 Methodology

### Phase 1 — Exploratory Data Analysis
- Monthly aggregation using `resample('MS')`
- Rolling 12-month average to visualise trend
- Seasonal decomposition (`additive`, `period=12`)
- ADF stationarity test → confirmed non-stationary → `d=1` required
- ACF and PACF plots → lag-1 and lag-12 spikes → ARIMA starting parameters

### Phase 2 — Model Building (Iterative)

Three models built in sequence, each addressing a gap identified in the previous:

| Step | Model | Key Decision |
|------|-------|-------------|
| 1 | ARIMA(1,1,1) | Baseline — short-term lag structure only |
| 2 | ARIMA(0,1,1) | AR term removed — p-value 0.703, statistically insignificant |
| 3 | SARIMA(1,1,1)(1,1,1,12) | Seasonal layer added — directly models lag-12 pattern |
| 4 | Prophet + US Holidays | Flexible trend, automatic seasonality, holiday regressors |

### Phase 3 — Evaluation

All models evaluated on the same 12-month holdout (2017), never seen during training.

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| ARIMA(1,1,1) | $23,451 | $27,208 | 54.1% |
| ARIMA(0,1,1) | $24,905 | $28,847 | 60.0% |
| SARIMA(1,1,1)(1,1,1,12) | $13,580 | $16,261 | 26.8% |
| **Prophet + US Holidays** | **$11,397** | **$13,314** | **19.6%** ✅ |

**Key findings:**
- Adding the seasonal layer reduced MAE by **42%** vs plain ARIMA
- SARIMA MAPE dropped **50.5%** vs plain ARIMA
- Prophet crossed below the 20% MAPE benchmark — acceptable for monthly retail planning
- Lower AIC (ARIMA 0,1,1 vs 1,1,1) did not guarantee better forecast accuracy —
  a real-world finding documented in the notebook

---

## 🤖 Gemini AI Integration

Prophet handles the forecasting. Gemini handles the communication.

Three LLM features are integrated, all following the same core design principle:
**Gemini only narrates numbers computed by Prophet — it never generates forecasts
or invents figures.**

| Feature | What it does |
|---------|-------------|
| **Narrative insights** | Converts forecast table into a 3-4 sentence executive summary |
| **Anomaly explainer** | Flags months with >20% forecast error and generates business hypotheses |
| **Ask AI** | Lightweight RAG-style Q&A — user asks questions, Gemini answers from actual data |

**Why this design matters:** The LLM is used for language generation, not for
prediction. All numerical output comes from statistical models. This prevents
hallucination of figures and makes the pipeline auditable — a principle called
*grounding* in LLM engineering.

---

## 🖥️ Streamlit Dashboard — 6 Tabs

| Tab | Content |
|-----|---------|
| 📊 Data Overview | Transaction summary, monthly sales chart, rolling average |
| 🔍 Trend & Seasonality | Decomposition plot, ADF stationarity test |
| 🧪 Model Comparison | ARIMA vs SARIMA vs Prophet table, forecast vs actual chart, AI anomaly explainer |
| 🔮 Forecast | Future forecast chart, month-by-month table, CSV download, AI narrative |
| 💡 Business Insights | Key metrics, plain-English business takeaways |
| 🤖 Ask AI | Natural language Q&A grounded in actual sales data |

---

## ⚙️ Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Him402/sales-forecasting.git
cd sales-forecasting
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download from Kaggle:
`https://www.kaggle.com/datasets/vivek468/superstore-dataset-final`

Save as `superstore.csv` in the project root.

### 4. Set up your Gemini API key

Get a free API key (no credit card required) at `https://aistudio.google.com`

```bash
# Copy the template
cp .env.example .env

# Open .env and add your key
GEMINI_API_KEY=your_actual_key_here
```

> Never commit your `.env` file. It is blocked by `.gitignore`.

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🧪 Testing With Synthetic Data

To test the app without downloading from Kaggle:

```bash
python generate_test_data.py
```

This generates `synthetic_superstore.csv` with:
- 4 years of realistic daily sales data (2014–2017)
- Upward trend + yearly seasonality + US holiday spikes
- Deliberate anomalies in the 2017 test period for anomaly explainer testing

Upload `synthetic_superstore.csv` in the app sidebar.

---

## 📦 Requirements

```
streamlit
pandas
numpy
matplotlib
statsmodels
prophet
scikit-learn
python-dotenv
google-generativeai
```

Install all with: `pip install -r requirements.txt`

---

## 🔐 Security Note

API keys are managed via environment variables — `.env` locally,
Streamlit Secrets in production — and are never committed to version control.
See `.env.example` for the required configuration format.

The Gemini free tier (gemini-2.5-flash) provides 25 requests/day at no cost.
For higher volume, `gemini-1.5-flash` offers 1,500 requests/day free.

---

## 📁 Related Project

**Project 1 — Customer Churn Prediction**
`https://github.com/Him402/customer-churn-prediction`

Binary classification using Logistic Regression and Random Forest with
GridSearchCV, SHAP explainability, profit-curve threshold optimisation,
and a Streamlit deployment.

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 🙏 Acknowledgements

- Superstore dataset — Kaggle (vivek468)
- Prophet — Meta Open Source
- Gemini API — Google AI Studio
- Streamlit — Streamlit Inc.
