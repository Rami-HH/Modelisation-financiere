# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("FEATURE ENGINEERING - NATURAL GAS PRICE PREDICTION")
print("="*80)

# Load dataset
print("\n[1/5] Loading dataset...")
df = pd.read_excel('dataase_finance.xlsx')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# Convert object columns to numeric
numeric_object_cols = ['DJIA', 'NASDAQ', 'sp500', 'bitcoin', 'gold']
for col in numeric_object_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

print(f"Original dataset: {df.shape}")

# ============================================================================
# 1. TEMPORAL FEATURES
# ============================================================================
print("\n[2/5] Creating temporal features...")

df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day'] = df['date'].dt.day
df['day_of_week'] = df['date'].dt.dayofweek
df['quarter'] = df['date'].dt.quarter
df['day_of_year'] = df['date'].dt.dayofyear
df['week_of_year'] = df['date'].dt.isocalendar().week
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
df['is_quarter_start'] = df['date'].dt.is_quarter_start.astype(int)
df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)

# Season (winter = high demand for natural gas)
df['season'] = df['month'].apply(lambda x: 
    1 if x in [12, 1, 2] else  # Winter
    2 if x in [3, 4, 5] else   # Spring
    3 if x in [6, 7, 8] else   # Summer
    4)                          # Fall

# Winter indicator (heating season)
df['is_winter'] = (df['month'].isin([12, 1, 2])).astype(int)

print(f"Added {14} temporal features")

# ============================================================================
# 2. LAGGED FEATURES
# ============================================================================
print("\n[3/5] Creating lagged features...")

# Natural Gas lags
target_col = 'Natural GAZ'
lags = [1, 3, 7, 14, 30]
for lag in lags:
    df[f'ng_lag_{lag}'] = df[target_col].shift(lag)

# Top correlated features lags (based on feature analysis)
top_features = ['crude oil ( WTI)', 'Heating Oil', 'Conventional Gasoline', 
                ' RBOB', 'Ultra-Low Sulfur CARB Diesel']

for feature in top_features:
    if feature in df.columns:
        for lag in [1, 7]:
            df[f'{feature}_lag_{lag}'] = df[feature].shift(lag)

print(f"Added {len(lags) + len(top_features)*2} lagged features")

# ============================================================================
# 3. ROLLING STATISTICS
# ============================================================================
print("\n[4/5] Creating rolling statistics...")

windows = [7, 14, 30, 60]

for window in windows:
    # Natural Gas rolling stats
    df[f'ng_ma_{window}'] = df[target_col].rolling(window=window).mean()
    df[f'ng_std_{window}'] = df[target_col].rolling(window=window).std()
    df[f'ng_min_{window}'] = df[target_col].rolling(window=window).min()
    df[f'ng_max_{window}'] = df[target_col].rolling(window=window).max()
    
    # Crude oil rolling stats (most correlated feature)
    if 'crude oil ( WTI)' in df.columns:
        df[f'oil_ma_{window}'] = df['crude oil ( WTI)'].rolling(window=window).mean()
        df[f'oil_std_{window}'] = df['crude oil ( WTI)'].rolling(window=window).std()

# Exponential moving averages
for span in [7, 14, 30]:
    df[f'ng_ema_{span}'] = df[target_col].ewm(span=span, adjust=False).mean()

print(f"Added {len(windows)*6 + 3} rolling statistics features")

# ============================================================================
# 4. PRICE CHANGE & MOMENTUM FEATURES
# ============================================================================
print("\n[5/5] Creating price change and momentum features...")

# Daily returns (percentage change)
df['ng_return'] = df[target_col].pct_change()
df['ng_return_lag1'] = df['ng_return'].shift(1)

# Price differences
df['ng_diff'] = df[target_col].diff()
df['ng_diff_lag1'] = df['ng_diff'].shift(1)

# Momentum (rate of change)
for period in [7, 14, 30]:
    df[f'ng_momentum_{period}'] = df[target_col].pct_change(periods=period)

# Volatility (rolling std of returns)
for window in [7, 14, 30]:
    df[f'ng_volatility_{window}'] = df['ng_return'].rolling(window=window).std()

# Distance from moving average
for window in [7, 14, 30]:
    df[f'ng_dist_ma_{window}'] = df[target_col] - df[f'ng_ma_{window}']

# Technical indicators
# RSI (Relative Strength Index)
def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

df['ng_rsi_14'] = calculate_rsi(df[target_col], 14)

# MACD (Moving Average Convergence Divergence)
ema_12 = df[target_col].ewm(span=12, adjust=False).mean()
ema_26 = df[target_col].ewm(span=26, adjust=False).mean()
df['ng_macd'] = ema_12 - ema_26
df['ng_macd_signal'] = df['ng_macd'].ewm(span=9, adjust=False).mean()
df['ng_macd_diff'] = df['ng_macd'] - df['ng_macd_signal']

# Bollinger Bands
for window in [20]:
    rolling_mean = df[target_col].rolling(window=window).mean()
    rolling_std = df[target_col].rolling(window=window).std()
    df[f'ng_bb_upper_{window}'] = rolling_mean + (rolling_std * 2)
    df[f'ng_bb_lower_{window}'] = rolling_mean - (rolling_std * 2)
    df[f'ng_bb_width_{window}'] = df[f'ng_bb_upper_{window}'] - df[f'ng_bb_lower_{window}']
    df[f'ng_bb_position_{window}'] = (df[target_col] - df[f'ng_bb_lower_{window}']) / df[f'ng_bb_width_{window}']

# Crude oil features (most influential)
if 'crude oil ( WTI)' in df.columns:
    df['oil_return'] = df['crude oil ( WTI)'].pct_change()
    df['oil_momentum_7'] = df['crude oil ( WTI)'].pct_change(periods=7)
    df['oil_rsi_14'] = calculate_rsi(df['crude oil ( WTI)'], 14)

print(f"Added {30} price change and momentum features")

# ============================================================================
# 5. INTERACTION FEATURES
# ============================================================================
print("\nCreating interaction features...")

# Oil × USD Index (inverse relationship)
if 'crude oil ( WTI)' in df.columns and 'USD FUTURE INDEX' in df.columns:
    df['oil_usd_interaction'] = df['crude oil ( WTI)'] * df['USD FUTURE INDEX']

# Energy basket average
energy_cols = ['crude oil ( WTI)', 'Heating Oil', 'Conventional Gasoline', 
               ' RBOB', 'Propane']
available_energy = [col for col in energy_cols if col in df.columns]
if available_energy:
    df['energy_basket_avg'] = df[available_energy].mean(axis=1)
    df['ng_energy_spread'] = df[target_col] - df['energy_basket_avg']

# Crude oil - Natural Gas spread
if 'crude oil ( WTI)' in df.columns:
    df['oil_ng_spread'] = df['crude oil ( WTI)'] - df[target_col]
    df['oil_ng_ratio'] = df['crude oil ( WTI)'] / (df[target_col] + 0.01)  # Avoid division by zero

print(f"Added 6 interaction features")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("FEATURE ENGINEERING SUMMARY")
print("="*80)

original_features = 17  # From original dataset
new_features = df.shape[1] - original_features - 1  # -1 for date

print(f"\nOriginal features: {original_features}")
print(f"New engineered features: {new_features}")
print(f"Total features: {df.shape[1] - 1}")  # -1 for date column

print("\nFeature categories:")
print(f"  - Temporal features: 14")
print(f"  - Lagged features: {len(lags) + len(top_features)*2}")
print(f"  - Rolling statistics: {len(windows)*6 + 3}")
print(f"  - Price change & momentum: 30")
print(f"  - Interaction features: 6")

# Save engineered dataset
print("\nSaving engineered dataset...")
df.to_csv('engineered_dataset.csv', index=False)
print("Saved to: engineered_dataset.csv")

# Save feature list
feature_categories = {
    'Temporal': [col for col in df.columns if col in ['year', 'month', 'day', 'day_of_week', 
                                                        'quarter', 'day_of_year', 'week_of_year',
                                                        'is_weekend', 'is_month_start', 'is_month_end',
                                                        'is_quarter_start', 'is_quarter_end', 'season', 'is_winter']],
    'Lagged': [col for col in df.columns if 'lag' in col],
    'Rolling_Stats': [col for col in df.columns if any(x in col for x in ['_ma_', '_std_', '_min_', '_max_', '_ema_'])],
    'Price_Change': [col for col in df.columns if any(x in col for x in ['return', 'diff', 'momentum', 'volatility', 'dist_ma'])],
    'Technical': [col for col in df.columns if any(x in col for x in ['rsi', 'macd', 'bb_'])],
    'Interaction': [col for col in df.columns if any(x in col for x in ['interaction', 'basket', 'spread', 'ratio'])],
    'Original': [col for col in df.columns if col not in ['date'] and not any(
        x in col for x in ['lag', '_ma_', '_std_', '_min_', '_max_', '_ema_', 'return', 'diff', 
                           'momentum', 'volatility', 'dist_ma', 'rsi', 'macd', 'bb_', 
                           'interaction', 'basket', 'spread', 'ratio', 'year', 'month', 'day', 
                           'day_of_week', 'quarter', 'day_of_year', 'week_of_year', 'is_weekend',
                           'is_month_start', 'is_month_end', 'is_quarter_start', 'is_quarter_end', 
                           'season', 'is_winter'])]
}

with open('feature_list.txt', 'w') as f:
    f.write("ENGINEERED FEATURES LIST\n")
    f.write("="*80 + "\n\n")
    for category, features in feature_categories.items():
        f.write(f"\n{category} ({len(features)} features):\n")
        f.write("-"*80 + "\n")
        for feature in features:
            f.write(f"  - {feature}\n")

print("Feature list saved to: feature_list.txt")

# Check for missing values
print("\nMissing values summary:")
missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
print(missing_pct[missing_pct > 0].head(10))

print("\n" + "="*80)
print("FEATURE ENGINEERING COMPLETED!")
print("="*80)
print("\nDataset ready for model training!")
print(f"Shape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
