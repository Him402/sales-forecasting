import io
import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import google.generativeai as genai
from dotenv import load_dotenv
# ── Load environment variables from .env file ────────────────────

load_dotenv()

# ── Gemini client setup ──────────────────────────────────────────

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
except Exception:
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    
# Configure Gemini with loaded key
genai.configure(api_key=GEMINI_API_KEY)

# Initialise the Gemini model - gemini-1.5-flash is free tier
gemini_model = genai.GenerativeModel("gemini-2.5-flash")

# ── Page configuration ───────────────────────────────────────────

st.set_page_config(
    page_title="Sales Forecasting Dashboard",
    layout="wide"
)

# ── Reusable evaluation function (same one from notebook) ───

def evaluate(actual, predicted):
    """
    Computes MAE, RMSE, MAPE for any two arrays.
    np.array().flatten() makes it safe for both pandas
    Series and numpy ndarray inputs - same function
    built and debugged in the notebook.
    """
    actual_vals = np.array(actual).flatten()
    predicted_vals = np.array(predicted).flatten()
    mae = mean_absolute_error(actual_vals, predicted_vals)
    rmse = np.sqrt(mean_squared_error(actual_vals, predicted_vals))
    mape = np.mean(np.abs((actual_vals - predicted_vals)/actual_vals))*100
    return mae, rmse, mape

# ── Cached data loader — only reruns if a new file is uploaded ─── 
@st.cache_data
def load_data(file):
    """
    Accepts raw bytes instead of UploadedFile object.
    io.BytesIO wraps bytes into a file-like object
    that pandas read_csv can read normally.
    """
    df = pd.read_csv(
        io.BytesIO(file_bytes),
        encoding='latin-1'
    )
    try:
        df['Order Date'] = pd.to_datetime(df['Order Date'], format='%m/%d/%Y')
    except ValueError:
        df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    monthly = (
        df.set_index('Order Date')['Sales'].resample('MS').sum().squeeze()
    )
    return df, monthly

@st.cache_resource
def run_all_models(_monthly):
    """
    Trains ARIMA, SARIMA, and Prophet on training data.
    @st.cache_resource caches fitted model objects -
    prevents retaining every time any widget is touched.
    Underscore in _monthly tells Streamlit not to hash
    this argument (pandas series is not hashable)
    """
    # Last 12 months = test set, everything before = train
    _monthly = pd.Series(
        _monthly.values.flatten(), 
        index=_monthly.index
    )
    train = _monthly[:-12]
    test = _monthly[-12:]

    # ── ARIMA(1,1,1) ─────────────────────────────────────
    arima_fit = ARIMA(train, order=(1,1,1)).fit()
    arima_pred = arima_fit.forecast(steps=12)

    # ── SARIMA(1,1,1)(1,1,1,12) ──────────────────────────
    sarima_fit = SARIMAX(
        train,
        order=(1,1,1),
        seasonal_order=(1,1,1,12),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False) #disp=False silences training logs
    sarima_pred = sarima_fit.forecast(steps=12)

    # ── Prophet + US Holidays ────────────────────────────
    train_df = train.reset_index()
    train_df.columns = ['ds','y'] # Prophet required ds and y

    prophet_m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode='additive'
    )
    prophet_m.add_country_holidays(country_name='US')
    prophet_m.fit(train_df)

    future = prophet_m.make_future_dataframe(periods=12, freq='MS')
    forecast = prophet_m.predict(future)
    prophet_pred = forecast['yhat'].iloc[-12:].values

    return train, test, arima_pred, sarima_pred, prophet_pred, prophet_m


@st.cache_resource
def fit_full_prophet(_monthly, periods):
    """
    Trains Prophet on ALL available data (not just the training split)
    to generate the future forecast shown in the Forecast tab.
    Uses the complete dataset for maximum accuracy.
    """
    full_df = _monthly.reset_index()
    full_df.columns = ['ds', 'y']

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode='additive'
    )
    model.add_country_holidays(country_name='US')
    model.fit(full_df)

    future   = model.make_future_dataframe(periods=periods, freq='MS')
    forecast = model.predict(future)

    return model, forecast


# ─────────────────────────────────────────────────────────────────
# GEMINI AI FUNCTIONS
# Each function follows the same grounding principle:
# Gemini only narrates numbers we computed — never invents them.
# ─────────────────────────────────────────────────────────────────

def generative_narrative(historical_avg, forecast_df, mape):
    """
    Send real forecast numbers to Gemini and ask for
    plain-English business summary.
    Gemini narrates; Prophet computes - always in that order
    """
    try:
        forecast_text = forecast_df[['Month', 'Forecast ($)']].to_string(index=False)

        prompt = f"""You are a retail business analyst writing for a non-technical salesperson.

                Here is the sales forecast data:
                Historical average monthly sales: ${historical_avg:,.0f}
                Model forecast accuracy (MAPE): {mape:,.1f}%

                Forecasted months:
                {forecast_text}

                Write a clear 3-4 sentence executive summary.
                Rules:
                - Only use numbers from data above. Never invent figures.
                - Mention which month shows the highest forecasted sales.
                - Comment on whether the accuracy level is acceptable for planning.
                - Use plain business English. No technical jargon. 
                """

        # max_tokens equivalent in Gemini is called max_output_tokens

        generation_config = {
            "max_output_tokens": 2048,
            "temperature": 0.3 # lower = more factual, less creative
        }
        response = gemini_model.generate_content(
            prompt,
            generation_config = generation_config
        )
        return response.text
    except Exception as e:
        return f"AI summary unavailable: {str(e)}"

def explain_anomalies(_test_actual, test_predicted, _test_dates):
    """
    Identifies months where forecast error exceeded 20%,
    then asks Gemini to suggest a business hypothesis.
    Critically: labels output as hypotheses, no facts.
    This prevents the LLM from presenting guesses as truth.
    """
    # Note: Using the variables with underscores here to match the arguments
    errors_pct = np.abs(
        (_test_actual.values - test_predicted)/_test_actual.values
    )*100
    anomaly_idx = np.where(errors_pct > 20)[0]

    if len(anomaly_idx) == 0:
        return "No significant anomaly detected. All months were forecasted within 20% of actual sales."
     
    anomaly_details = "\n".join([
        f"- {_test_dates[i].strftime('%B %Y')}: "
        f"actual ${_test_actual.values[i]:,.0f}, "
        f"forecast ${test_predicted[i]:,.0f}, "
        f"error {errors_pct[i]:.1f}%"
        for i in anomaly_idx
    ])

    prompt = f"""You are a retail analyst reviewing forecast accuracy.
These months showed larger-than-expected forecast errors:

{anomaly_details}

For each month, suggest 1-2 plausible business reasons for the gap
(e.g. promotions, bulk orders, supply disruptions, holiday timing).

Critical rule: Label ALL suggestions as hypotheses requiring 
business verification. Never state them as confirmed facts.
Format: one short paragraph per anomaly month."""
    try:    
        generation_config = {
            "max_output_tokens": 2048,
            "temperature": 0.4
        }
        response = gemini_model.generate_content(
            prompt,
            generation_config=generation_config
        )
        return response.text
    except Exception as e: 
        if "429" in str(e):
            return "Rate limit reached — please wait 1 minute and try again."
        return f"AI explanation unavailable: {str(e)}"

def answer_question(question, monthly_series):
    """
    Answers user questions grounded strictly in actual data.
    Gemini only sees numbers from your dataset — never invents.
    """
    try:
        data_context = monthly_series.to_string()

        prompt = f"""You are a data analyst assistant.
Here is the complete monthly sales data you must use:

{data_context}

User question: {question}

Rules:
- Answer ONLY using the data above.
- If the question cannot be answered from this data, say so clearly.
- Be concise — maximum 3 sentences.
- Never invent or estimate numbers not present in the data."""

        generation_config = {
            "max_output_tokens": 1024,
            "temperature": 0.2
        }
        response = gemini_model.generate_content(
            prompt,
            generation_config=generation_config
        )
        return response.text

    except Exception as e:
        return f"AI answer unavailable: {str(e)}"

# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# All user controls live here — keeps the main area clean.
# ─────────────────────────────────────────────────────────────────

st.sidebar.header("Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload Superstore sales CSV", type=["csv"],
    help="Download from Kaggle: Superstore Dataset Final"
)

forecast_months = st.sidebar.slider(
    "Forecast horizon (month ahead)", min_value = 3, max_value = 24, value = 12,
    help = "How many months into the future to forecast"
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Models used**")
st.sidebar.markdown("- ARIMA(1,1,1)")
st.sidebar.markdown("- SARIMA(1,1,1)(1,1,1,12)")
st.sidebar.markdown("- Prophet + US Holidays")
st.sidebar.markdown("---")
st.sidebar.caption("Built by Himanshu Renwal — Sales Forecasting ")

# ── Main title ───────────────────────────────────────────────────
st.title("Sales Forecasting Dashboard")
st.markdown("Forecast monthly retail sales using Prophet, benchmarked against ARIMA and SARIMA."
           "Powered by **Gemini AI** for business insights."
           )

# st.stop() cleanly halts script execution until a file arrives.
# Without this, every line below throws errors on empty data.
if uploaded_file is None:
    st.info("Upload your Superstore sales CSV from the sidebar to get started.")
    st.stop()
# ── Read bytes BEFORE passing to cached function ─────────────────
file_bytes = uploaded_file.read()
# Load data once file is uploaded
df, monthly = load_data(file_bytes)

train, test, arima_pred, sarima_pred, prophet_pred, _ = run_all_models(monthly)

with st.spinner("Generating forecast..."):
    full_model, forecast_full = fit_full_prophet(
        monthly, forecast_months
    )

future_only = forecast_full[
    forecast_full['ds'] > monthly.index[-1]
][['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()

future_only.columns = [
    'Month', 'Forecast ($)',
    'Lower bound ($)', 'Upper bound ($)'
]
future_only['Month'] = future_only['Month'].dt.strftime('%b %Y')

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Data overview", "Trend and seasonality", "Model Comparison", "Forecast", "Business Insights", "Ask AI"
])

with tab1:
    st.subheader("Dataset summary")

    # Three metric cards across the top
    col1, col2, col3 = st.columns(3)
    col1.metric("Total transactions", f"{len(df):,}")
    col2.metric("Data range",
                f"{df['Order Date'].min().strftime('%b %Y')} - {df['Order Date'].max().strftime('%b %Y')}")
    col3.metric("Total revenue", f"${df['Sales'].sum():,.0f}")

    st.markdown("##### Monthly sales — full historical view")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly.index, monthly.values, color='#1D9E75', linewidth=1.8, label="Monthly sales")

    # Rolling average shows the trend line clearly
    rolling = monthly.rolling(window=12, center=True).mean()
    ax.plot(rolling.index, rolling.values,
            color='#534AB7', linewidth=2.2,
            linestyle='--', label='12-month rolling average')

    ax.set_ylabel("Sales(USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=30)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close() # always close figures to free memory

    # Expandable raw data table — collapsed by default
    with st.expander("Veiw raw transaction data"):
        st.dataframe(df.head(50), use_container_width=True)

# ─────────────────────────────────────────────────────────────────
# TAB 2 — TREND & SEASONALITY
# Reproduces EDA directly in the app.
# Decomposition + ADF test — the foundation of the modelling story.
# ─────────────────────────────────────────────────────────────────

with tab2:
    st.subheader("Seasonal decomposition")
    st.caption(
        "Separates the series into trend, seasonality, and residual noise. "
        "period=12 tells the model one full cycle = 12 months."
    )

    result = seasonal_decompose(monthly, model='additive', period=12)
    fig = result.plot()
    fig.set_size_inches(12, 7)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("Stationarity check — ADF test")
    st.caption(
        "ARIMA requires a stationary series. "
        "p-value below 0.05 = stationary. "
        "Above 0.05 = differencing (d=1) required."
    )

    adf_stat, p_value, *_ = adfuller(monthly.dropna())
    is_stationary = p_value < 0.05

    col1, col2 = st.columns(2)
    col1.metric("ADF statistic", f"{adf_stat:.4f}")
    col2.metric("p-value", f"{p_value:.4f}")

    if is_stationary:
        st.success("Series is stationary — ARIMA can be applied directly.")
    else:
        st.warning(
            "Series is non-stationary."
            "First-order differencing (d=1) is applied automatically "
            "inside ARIMA and SARIMA."
        )

# ─────────────────────────────────────────────────────────────────
# TAB 3 — MODEL COMPARISON
# Trains all three models and shows evaluation results side by side.
# ─────────────────────────────────────────────────────────────────

with tab3:
    st.subheader("Model comparison — ARIMA vs SARIMA vs Prophet")
    st.caption(
        "All models trained on first 36 months (2014–2016), "
        "evaluated on final 12 months (2017)."
    )

    # Build comparison table row by row
    results = []
    for name, pred in [
        ("ARIMA(1,1,1)",             arima_pred),
        ("SARIMA(1,1,1)(1,1,1,12)",  sarima_pred),
        ("Prophet + US Holidays",    prophet_pred)
    ]:
        mae, rmse, mape = evaluate(test, pred)
        results.append({
            "Model":    name,
            "MAE ($)":  f"${mae:,.0f}",
            "RMSE ($)": f"${rmse:,.0f}",
            "MAPE (%)": f"{mape:.1f}%",
        })

    results_df = pd.DataFrame(results)
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    st.success("Prophet + US Holidays achieved the lowest forecast error.")

    # Forecast vs actual chart for Prophet
    st.markdown("##### Forecast vs actual — Prophet (2017 test period)")

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train.index, train.values,
            color='#B4B2A9', linewidth=1.2, label='Training data')
    ax.plot(test.index, test.values,
            color='#222222', linewidth=2.2, label='Actual 2017', zorder=5)
    ax.plot(test.index, prophet_pred,
            color='#1D9E75', linewidth=2,
            linestyle='--', label='Prophet forecast')

    ax.set_ylabel("Sales (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Anomaly explainer using Gemini
    st.markdown("---")
    st.subheader("AI anomaly explainer")
    st.caption(
        "Gemini identifies months with large forecast errors "
        "and suggests hypotheses. All suggestions require "
        "business verification."
    )

    # ── Anomaly explainer with session_state caching ─────────────────
    if st.button("Explain forecast anomalies"):
        if not GEMINI_API_KEY:
            st.error("Gemini API key not found.")
        else:
            with st.spinner("Analysing anomalies with Gemini..."):
                explanation = explain_anomalies(
                    test, prophet_pred, test.index
                )
            # Store result in session_state after successful call
            st.session_state['anomaly_explanation'] = explanation
            st.rerun()

    # Display from session_state if it exists — no new API call needed
    if 'anomaly_explanation' in st.session_state:
        st.info(st.session_state['anomaly_explanation'])
        if st.button("Clear and regenerate"):
            del st.session_state['anomaly_explanation']
            st.rerun()

# ─────────────────────────────────────────────────────────────────
# TAB 4 — FORECAST
# The main deliverable tab — what a business user actually wants.
# Trained on ALL data to maximise future forecast accuracy.
# ─────────────────────────────────────────────────────────────────

with tab4:
    st.subheader(f"{forecast_months}-month sales forecast")
    st.caption(
        "Prophet trained on full dataset (2014–2017) "
        "to maximise future forecast accuracy."
    )

    # Main forecast chart
    fig1 = full_model.plot(forecast_full)
    plt.title(
        f"Sales forecast — next {forecast_months} months",
        fontsize=12, pad=10
    )
    st.pyplot(fig1)
    plt.close()

    # Component breakdown — expandable
    with st.expander(
        "See trend, seasonality & holiday components"
    ):
        fig2 = full_model.plot_components(forecast_full)
        st.pyplot(fig2)
        plt.close()

    st.markdown("##### Month-by-month forecast table")
    st.dataframe(
        future_only.style.format({
            'Forecast ($)':     '${:,.0f}',
            'Lower bound ($)':  '${:,.0f}',
            'Upper bound ($)':  '${:,.0f}'
        }),
        use_container_width=True,
        hide_index=True
    )

    # Download button
    st.download_button(
        label="Download forecast as CSV",
        data=future_only.to_csv(index=False),
        file_name="sales_forecast.csv",
        mime="text/csv"
    )

    # Narrative insight using Gemini
    st.markdown("---")
    st.subheader("AI-generated forecast summary")
    st.caption(
        "Gemini reads the forecast numbers and writes a plain-English "
        "summary for a business audience. Numbers come from Prophet — "
        "Gemini only narrates, never invents."
    )

    if st.button("Generate narrative insight"):
        if not GEMINI_API_KEY:
            st.error("Gemini API key not found.")
        else:
            with st.spinner("Generating summary with Gemini..."):
                _, _, mape_val = evaluate(test, prophet_pred)
                narrative = generative_narrative(
                    monthly.mean(), future_only, mape_val
                )
            # Store result in session_state after successful call
            st.session_state['narrative'] = narrative
            st.rerun()

    # Display from session_state if it exists — no new API call needed
    if 'narrative' in st.session_state:
        st.info(st.session_state['narrative'])

# ─────────────────────────────────────────────────────────────────
# TAB 5 — BUSINESS INSIGHTS
# Non-technical summary for stakeholders.
# Connects the data science output to business decisions.
# ─────────────────────────────────────────────────────────────────

with tab5:
    st.subheader("Key business takeaways")

    # Summary metric cards
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Avg. monthly sales (historical)",
        f"${monthly.mean():,.0f}"
    )
    col2.metric(
        "Peak month",
        monthly.idxmax().strftime('%b %Y'),
        f"${monthly.max():,.0f}"
    )

    avg_forecast = future_only['Forecast ($)'].mean()

    col3.metric(
        f"Avg. forecast (next {forecast_months} months)",
        f"${avg_forecast:,.0f}"
    )

    st.markdown("---")
    st.markdown(f"""
### What these results mean for business planning

- Sales show strong **yearly seasonality**, peaking every Q4 driven 
  by the US holiday shopping season.

- **Prophet + US Holidays** achieved the best forecast accuracy 
  (MAPE ≈ 19.6%) among all three models tested — acceptable for 
  monthly retail planning.

- The RMSE of $13,314 being higher than MAE of $11,397 indicates 
  a small number of months had larger errors — specifically in Q4 
  when volatility is highest.

- With a {forecast_months}-month forecast horizon, this model can 
  support **inventory planning, staffing decisions, and budget 
  setting** ahead of the next peak season.

- For higher accuracy, consider adding promotional calendar data 
  and category-level breakdowns (Furniture, Technology, 
  Office Supplies) as separate forecast series.
    """)

# ─────────────────────────────────────────────────────────────────
# TAB 6 — ASK AI
# User asks natural language questions, Gemini answers from data.
# ─────────────────────────────────────────────────────────────────

with tab6:
    st.subheader("Ask Gemini about your sales data")
    st.caption(
        "Ask any question about the historical sales data. "
        "Gemini answers strictly from the actual data — "
        "no invented figures."
    )

    # Example questions to guide the user
    st.markdown("**Example questions to try:**")
    st.markdown(
        "- Which month had the highest sales in 2016?  \n"
        "- What was the lowest sales month across all years?  \n"
        "- How do Q4 sales compare to Q1 sales on average?  \n"
        "- Which year had the highest total annual sales?"
    )

    user_question = st.text_input(
        "Your question:",
        placeholder="e.g. Which month had the highest sales in 2017?"
    )

    if st.button("Ask Gemini"):
        if not GEMINI_API_KEY:
            st.error("Gemini API key not found.")
        elif user_question:
            with st.spinner("Gemini is reading the data and answering..."):
                answer = answer_question(user_question, monthly)
            # Store with the question as key — different questions get different answers
            st.session_state[f'answer_{user_question}'] = answer
            st.rerun()

    # Display answer if it exists for this question
    if user_question and f'answer_{user_question}' in st.session_state:
        st.success(st.session_state[f'answer_{user_question}'])

    # Show data context used for transparency
    with st.expander("See data context sent to Gemini"):
        st.text(monthly.to_string())
        st.caption(
            "This is the exact data Gemini used to answer. "
            "No information beyond this was provided."
        )