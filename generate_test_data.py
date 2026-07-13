# ─────────────────────────────────────────────────────────────────
# generate_test_data.py
# Generates realistic synthetic Superstore-style sales data
# for testing the Streamlit forecasting app thoroughly.
# Run once: python generate_test_data.py
# Output  : synthetic_superstore.csv
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np

# ── Reproducibility ───────────────────────────────────────────────
np.random.seed(42)

# ── Date range — 4 years of daily orders ─────────────────────────
dates = pd.date_range(start='2014-01-01', end='2017-12-31', freq='D')
n     = len(dates)

# ── Build sales components ────────────────────────────────────────

# 1. Upward trend — grows from ~$500/day to ~$900/day over 4 years
trend = np.linspace(500, 900, n)

# 2. Yearly seasonality — mimics US retail calendar
#    Jan–Feb low, builds through year, spikes Nov–Dec
day_of_year = pd.Series(dates).dt.dayofyear.values
seasonality = (
      80 * np.sin(2 * np.pi * day_of_year / 365 - np.pi / 2)
    + 60 * np.sin(4 * np.pi * day_of_year / 365)
)

# 3. Holiday spikes — Thanksgiving week + Christmas week
def add_holiday_spike(dates, month, day_start, day_end, spike):
    """Adds a sales spike for a given date range each year."""
    effect = np.zeros(len(dates))
    for year in [2014, 2015, 2016, 2017]:
        mask = (
            (dates.year == year) &
            (dates.month == month) &
            (dates.day >= day_start) &
            (dates.day <= day_end)
        )
        effect[mask] = spike
    return effect

thanksgiving_spike = add_holiday_spike(dates, 11, 24, 30, 400)
christmas_spike    = add_holiday_spike(dates, 12, 20, 31, 500)
laborday_spike     = add_holiday_spike(dates,  9,  1,  7, 150)
memorialday_spike  = add_holiday_spike(dates,  5, 25, 31, 120)

holiday_effect = (
    thanksgiving_spike +
    christmas_spike    +
    laborday_spike     +
    memorialday_spike
)

# 4. Deliberate anomalies — for testing anomaly explainer
anomaly_effect = np.zeros(n)
# February 2017 — unusually LOW (supply disruption)
anomaly_effect[
    (dates.year == 2017) & (dates.month == 2)
] = -350

# October 2017 — unusually HIGH (bulk corporate order)
anomaly_effect[
    (dates.year == 2017) & (dates.month == 10)
] = 700

# 5. Random noise — day to day fluctuation
noise = np.random.normal(0, 80, n)

# ── Combine all components ────────────────────────────────────────
daily_sales = trend + seasonality + holiday_effect + anomaly_effect + noise

# Clip to realistic minimum — no negative sales
daily_sales = np.clip(daily_sales, 50, None)

# ── Build transaction-level DataFrame ────────────────────────────
# Each day gets 1–8 orders, splitting daily total across them

rows = []
order_counter = 1000

categories    = ['Furniture', 'Office Supplies', 'Technology']
subcategories = {
    'Furniture'       : ['Chairs', 'Tables', 'Bookcases', 'Furnishings'],
    'Office Supplies' : ['Binders', 'Paper', 'Storage', 'Envelopes'],
    'Technology'      : ['Phones', 'Accessories', 'Machines', 'Copiers']
}
regions       = ['West', 'East', 'Central', 'South']
ship_modes    = ['Standard Class', 'Second Class', 'First Class', 'Same Day']
segments      = ['Consumer', 'Corporate', 'Home Office']
states        = {
    'West'    : ['California', 'Washington', 'Oregon'],
    'East'    : ['New York', 'Pennsylvania', 'Virginia'],
    'Central' : ['Texas', 'Illinois', 'Ohio'],
    'South'   : ['Florida', 'Georgia', 'North Carolina']
}

for i, date in enumerate(dates):
    day_total  = daily_sales[i]
    num_orders = np.random.randint(1, 9)   # 1–8 orders per day

    # Split day total across orders randomly
    splits = np.random.dirichlet(np.ones(num_orders)) * day_total

    for j, sale_amount in enumerate(splits):
        cat    = np.random.choice(categories)
        subcat = np.random.choice(subcategories[cat])
        region = np.random.choice(regions)
        state  = np.random.choice(states[region])

        rows.append({
            'Row ID'       : len(rows) + 1,
            'Order ID'     : f'CA-{date.year}-{order_counter + j:06d}',
            'Order Date'   : date.strftime('%d/%m/%Y'),
            'Ship Date'    : (date + pd.Timedelta(days=np.random.randint(1, 8))).strftime('%d/%m/%Y'),
            'Ship Mode'    : np.random.choice(ship_modes),
            'Customer ID'  : f'CU-{np.random.randint(1000, 9999)}',
            'Customer Name': f'Customer {np.random.randint(1, 500)}',
            'Segment'      : np.random.choice(segments),
            'Country'      : 'United States',
            'City'         : state.split()[0],
            'State'        : state,
            'Postal Code'  : np.random.randint(10000, 99999),
            'Region'       : region,
            'Product ID'   : f'PRD-{np.random.randint(1000, 9999)}',
            'Category'     : cat,
            'Sub-Category' : subcat,
            'Product Name' : f'{subcat} Model {np.random.randint(1, 50)}',
            'Sales'        : round(sale_amount, 2),
            'Quantity'     : np.random.randint(1, 15),
            'Discount'     : round(np.random.choice([0, 0.1, 0.2, 0.3, 0.4]), 2),
            'Profit'       : round(sale_amount * np.random.uniform(0.05, 0.35), 2)
        })

    order_counter += num_orders

# ── Save to CSV ───────────────────────────────────────────────────
df = pd.DataFrame(rows)
df.to_csv('synthetic_superstore.csv', index=False)

print(f"Synthetic dataset generated successfully.")
print(f"Total rows      : {len(df):,}")
print(f"Date range      : {df['Order Date'].iloc[0]} to {df['Order Date'].iloc[-1]}")
print(f"Total sales     : ${df['Sales'].sum():,.0f}")
print(f"Avg daily sales : ${df['Sales'].mean():,.0f}")
print(f"\nSaved as: synthetic_superstore.csv")
print(f"\nDeliberate anomalies inserted for testing:")
print(f"  February 2017 — unusually LOW (supply disruption)")
print(f"  October 2017 — unusually HIGH (bulk corporate order)")