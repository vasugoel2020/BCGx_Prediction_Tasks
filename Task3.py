import pandas as pd
from datetime import datetime

# Load cleaned dataset
df = pd.read_csv(r"C:\Users\vasug\Downloads\clean_data_after_eda.csv")

# --- 1. Remove non-informative columns ---
df.drop(columns=['id'], inplace=True)

# --- 2. Convert date columns to datetime ---
date_cols = ['date_activ', 'date_end', 'date_modif_prod', 'date_renewal']
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors='coerce')

# Reference date for calculations (max date_end in dataset)
ref_date = df['date_end'].max()

# --- 3. Date-based features ---
df['contract_length_days'] = (df['date_end'] - df['date_activ']).dt.days
df['days_since_modif'] = (ref_date - df['date_modif_prod']).dt.days
df['days_to_renewal'] = (df['date_renewal'] - ref_date).dt.days

# Extract year, month, day of week
for col in date_cols:
    df[f'{col}_year'] = df[col].dt.year
    df[f'{col}_month'] = df[col].dt.month
    df[f'{col}_dayofweek'] = df[col].dt.dayofweek

# --- 4. Consumption features ---
df['total_consumption'] = df['cons_12m'] + df['cons_gas_12m']
df['avg_monthly_consumption'] = df['cons_12m'] / 12
df['consumption_ratio_last_month'] = df['cons_last_month'] / (df['avg_monthly_consumption'] + 1e-5)

# --- 5. Price-related engineered features ---
forecast_price_cols = ['forecast_price_energy_off_peak', 'forecast_price_energy_peak', 'forecast_price_pow_off_peak']
df['avg_forecast_price'] = df[forecast_price_cols].mean(axis=1)

var_year_cols = [col for col in df.columns if col.startswith('var_year_price')]
var_6m_cols = [col for col in df.columns if col.startswith('var_6m_price')]

df['price_volatility_year'] = df[var_year_cols].mean(axis=1)
df['price_volatility_6m'] = df[var_6m_cols].mean(axis=1)

# --- 6. Client profile ---
df['has_gas_binary'] = (df['has_gas'] == 't').astype(int)
df['product_count_ratio'] = df['nb_prod_act'] / (df['num_years_antig'] + 1e-5)

# --- 7. Save the new dataset ---
df.to_csv("clean_data_after_feature_engineering.csv", index=False)

print(df.head())
