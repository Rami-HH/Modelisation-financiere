# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("="*80)
print("NATURAL GAS PRICE - COMPREHENSIVE EDA")
print("="*80)

# Load dataset
print("\n[1/8] Loading dataset...")
df = pd.read_excel('dataase_finance.xlsx')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# Focus on Natural Gas
ng_data = df[['date', 'Natural GAZ']].copy()
ng_data = ng_data.dropna()
ng_data.columns = ['date', 'price']

print(f"Loaded {len(ng_data)} observations")
print(f"Date range: {ng_data['date'].min()} to {ng_data['date'].max()}")

# Create output directory
import os
os.makedirs('eda_results', exist_ok=True)

# ============================================================================
# 1. UNIVARIATE ANALYSIS
# ============================================================================
print("\n[2/8] Univariate Analysis...")

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Natural Gas - Univariate Analysis', fontsize=18, fontweight='bold')

# Histogram with KDE
axes[0, 0].hist(ng_data['price'], bins=50, alpha=0.7, color='#3498db', edgecolor='black', density=True)
ng_data['price'].plot(kind='kde', ax=axes[0, 0], color='red', linewidth=2)
axes[0, 0].axvline(ng_data['price'].mean(), color='green', linestyle='--', linewidth=2, label=f'Mean: ${ng_data["price"].mean():.2f}')
axes[0, 0].axvline(ng_data['price'].median(), color='orange', linestyle='--', linewidth=2, label=f'Median: ${ng_data["price"].median():.2f}')
axes[0, 0].set_title('Distribution with KDE', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Price ($/MMBtu)', fontsize=12)
axes[0, 0].set_ylabel('Density', fontsize=12)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Box plot
bp = axes[0, 1].boxplot(ng_data['price'], vert=True, patch_artist=True)
bp['boxes'][0].set_facecolor('#3498db')
bp['boxes'][0].set_alpha(0.7)
axes[0, 1].set_title('Box Plot - Outlier Detection', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Price ($/MMBtu)', fontsize=12)
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Q-Q Plot
stats.probplot(ng_data['price'], dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot (Normality Test)', fontsize=14, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# Summary statistics table
summary_stats = ng_data['price'].describe()
stats_text = f"""
Summary Statistics:

Count:    {summary_stats['count']:.0f}
Mean:     ${summary_stats['mean']:.3f}
Std Dev:  ${summary_stats['std']:.3f}
Min:      ${summary_stats['min']:.3f}
25%:      ${summary_stats['25%']:.3f}
Median:   ${summary_stats['50%']:.3f}
75%:      ${summary_stats['75%']:.3f}
Max:      ${summary_stats['max']:.3f}

Skewness: {ng_data['price'].skew():.3f}
Kurtosis: {ng_data['price'].kurtosis():.3f}
"""
axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, family='monospace', 
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
axes[1, 1].axis('off')
axes[1, 1].set_title('Statistical Summary', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_results/01_univariate_analysis.png', dpi=300, bbox_inches='tight')
print("Univariate analysis saved")
plt.close()

# ============================================================================
# 2. TIME SERIES PLOT
# ============================================================================
print("\n[3/8] Time Series Analysis...")

fig, ax = plt.subplots(figsize=(18, 8))
ax.plot(ng_data['date'], ng_data['price'], linewidth=1.5, color='#2C3E50', alpha=0.8)
ax.fill_between(ng_data['date'], ng_data['price'], alpha=0.3, color='#3498db')

# Add key events
events = [
    ('2020-03-01', 'COVID-19', '#E74C3C'),
    ('2021-02-01', 'TX Storm', '#9B59B6'),
    ('2022-02-24', 'Ukraine', '#E67E22'),
]

for date, event, color in events:
    ax.axvline(pd.to_datetime(date), color=color, linestyle='--', linewidth=2, alpha=0.7)
    ax.text(pd.to_datetime(date), ax.get_ylim()[1]*0.95, event, 
            rotation=90, verticalalignment='top', fontsize=10, color=color, fontweight='bold')

ax.set_title('Natural Gas Price Time Series (2015-2024)', fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=14, fontweight='bold')
ax.set_ylabel('Price ($/MMBtu)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('eda_results/02_time_series.png', dpi=300, bbox_inches='tight')
print("Time series plot saved")
plt.close()

# ============================================================================
# 3. SEASONAL DECOMPOSITION
# ============================================================================
print("\n[4/8] Seasonal Decomposition...")

ng_ts = ng_data.set_index('date')['price']
ng_ts = ng_ts.asfreq('D')
ng_ts = ng_ts.fillna(method='ffill')

decomposition = seasonal_decompose(ng_ts, model='additive', period=365)

fig, axes = plt.subplots(4, 1, figsize=(18, 12))
fig.suptitle('Natural Gas - Seasonal Decomposition', fontsize=18, fontweight='bold')

axes[0].plot(decomposition.observed, color='#2C3E50', linewidth=1.5)
axes[0].set_ylabel('Observed', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)

axes[1].plot(decomposition.trend, color='#E74C3C', linewidth=2)
axes[1].set_ylabel('Trend', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

axes[2].plot(decomposition.seasonal, color='#3498DB', linewidth=1.5)
axes[2].set_ylabel('Seasonal', fontsize=12, fontweight='bold')
axes[2].grid(True, alpha=0.3)

axes[3].plot(decomposition.resid, color='#2ECC71', linewidth=1)
axes[3].set_ylabel('Residual', fontsize=12, fontweight='bold')
axes[3].set_xlabel('Date', fontsize=12, fontweight='bold')
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_results/03_seasonal_decomposition.png', dpi=300, bbox_inches='tight')
print("Seasonal decomposition saved")
plt.close()

# ============================================================================
# 4. TEMPORAL PATTERNS
# ============================================================================
print("\n[5/8] Temporal Patterns Analysis...")

ng_data['year'] = ng_data['date'].dt.year
ng_data['month'] = ng_data['date'].dt.month
ng_data['quarter'] = ng_data['date'].dt.quarter
ng_data['day_of_week'] = ng_data['date'].dt.dayofweek

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Natural Gas - Temporal Patterns', fontsize=18, fontweight='bold')

# Monthly pattern
monthly_avg = ng_data.groupby('month')['price'].agg(['mean', 'std'])
axes[0, 0].bar(monthly_avg.index, monthly_avg['mean'], alpha=0.7, color='#3498db', edgecolor='black')
axes[0, 0].errorbar(monthly_avg.index, monthly_avg['mean'], yerr=monthly_avg['std'], 
                     fmt='none', color='red', capsize=5, linewidth=2)
axes[0, 0].set_title('Average Price by Month', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Month', fontsize=12)
axes[0, 0].set_ylabel('Average Price ($/MMBtu)', fontsize=12)
axes[0, 0].set_xticks(range(1, 13))
axes[0, 0].set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Yearly pattern
yearly_avg = ng_data.groupby('year')['price'].agg(['mean', 'min', 'max'])
axes[0, 1].plot(yearly_avg.index, yearly_avg['mean'], marker='o', linewidth=2.5, 
                markersize=8, color='#2C3E50', label='Mean')
axes[0, 1].fill_between(yearly_avg.index, yearly_avg['min'], yearly_avg['max'], 
                         alpha=0.3, color='#3498db', label='Min-Max Range')
axes[0, 1].set_title('Yearly Price Trends', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Year', fontsize=12)
axes[0, 1].set_ylabel('Price ($/MMBtu)', fontsize=12)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Quarterly pattern
quarterly_avg = ng_data.groupby('quarter')['price'].mean()
axes[1, 0].bar(quarterly_avg.index, quarterly_avg.values, alpha=0.7, 
               color=['#E74C3C', '#F39C12', '#2ECC71', '#3498DB'], edgecolor='black')
axes[1, 0].set_title('Average Price by Quarter', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Quarter', fontsize=12)
axes[1, 0].set_ylabel('Average Price ($/MMBtu)', fontsize=12)
axes[1, 0].set_xticks([1, 2, 3, 4])
axes[1, 0].set_xticklabels(['Q1', 'Q2', 'Q3', 'Q4'])
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Day of week pattern
dow_avg = ng_data.groupby('day_of_week')['price'].mean()
axes[1, 1].bar(dow_avg.index, dow_avg.values, alpha=0.7, color='#9B59B6', edgecolor='black')
axes[1, 1].set_title('Average Price by Day of Week', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Day of Week', fontsize=12)
axes[1, 1].set_ylabel('Average Price ($/MMBtu)', fontsize=12)
axes[1, 1].set_xticks(range(7))
axes[1, 1].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('eda_results/04_temporal_patterns.png', dpi=300, bbox_inches='tight')
print("Temporal patterns saved")
plt.close()

# ============================================================================
# 5. AUTOCORRELATION
# ============================================================================
print("\n[6/8] Autocorrelation Analysis...")

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle('Natural Gas - Autocorrelation Analysis', fontsize=18, fontweight='bold')

# ACF
acf_values = acf(ng_ts.dropna(), nlags=60)
axes[0].stem(range(len(acf_values)), acf_values, basefmt=' ')
axes[0].axhline(y=0, color='black', linewidth=1)
axes[0].axhline(y=1.96/np.sqrt(len(ng_ts)), color='red', linestyle='--', linewidth=1.5)
axes[0].axhline(y=-1.96/np.sqrt(len(ng_ts)), color='red', linestyle='--', linewidth=1.5)
axes[0].set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Lag (days)', fontsize=12)
axes[0].set_ylabel('Correlation', fontsize=12)
axes[0].grid(True, alpha=0.3)

# PACF
pacf_values = pacf(ng_ts.dropna(), nlags=60)
axes[1].stem(range(len(pacf_values)), pacf_values, basefmt=' ')
axes[1].axhline(y=0, color='black', linewidth=1)
axes[1].axhline(y=1.96/np.sqrt(len(ng_ts)), color='red', linestyle='--', linewidth=1.5)
axes[1].axhline(y=-1.96/np.sqrt(len(ng_ts)), color='red', linestyle='--', linewidth=1.5)
axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Lag (days)', fontsize=12)
axes[1].set_ylabel('Correlation', fontsize=12)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_results/05_autocorrelation.png', dpi=300, bbox_inches='tight')
print("Autocorrelation analysis saved")
plt.close()

# ============================================================================
# 6. OUTLIER DETECTION
# ============================================================================
print("\n[7/8] Outlier Detection...")

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
fig.suptitle('Natural Gas - Outlier Detection', fontsize=18, fontweight='bold')

# Z-score method
z_scores = np.abs(stats.zscore(ng_data['price']))
outliers_z = ng_data[z_scores > 3].copy()

axes[0].plot(ng_data['date'], ng_data['price'], color='#2C3E50', linewidth=1.5, alpha=0.7)
axes[0].scatter(outliers_z['date'], outliers_z['price'], color='red', s=100, marker='o', zorder=5)
axes[0].set_title(f'Z-Score Method - {len(outliers_z)} outliers', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Date', fontsize=12)
axes[0].set_ylabel('Price ($/MMBtu)', fontsize=12)
axes[0].grid(True, alpha=0.3)
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

# IQR method
Q1 = ng_data['price'].quantile(0.25)
Q3 = ng_data['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers_iqr = ng_data[(ng_data['price'] < lower_bound) | (ng_data['price'] > upper_bound)].copy()

axes[1].plot(ng_data['date'], ng_data['price'], color='#2C3E50', linewidth=1.5, alpha=0.7)
axes[1].scatter(outliers_iqr['date'], outliers_iqr['price'], color='orange', s=100, marker='s', zorder=5)
axes[1].axhline(y=upper_bound, color='red', linestyle='--', linewidth=2)
axes[1].axhline(y=lower_bound, color='red', linestyle='--', linewidth=2)
axes[1].set_title(f'IQR Method - {len(outliers_iqr)} outliers', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Date', fontsize=12)
axes[1].set_ylabel('Price ($/MMBtu)', fontsize=12)
axes[1].grid(True, alpha=0.3)
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)

plt.tight_layout()
plt.savefig('eda_results/06_outlier_detection.png', dpi=300, bbox_inches='tight')
print("Outlier detection saved")
plt.close()

# ============================================================================
# 7. STATIONARITY TEST
# ============================================================================
print("\n[8/8] Stationarity Test...")

adf_result = adfuller(ng_ts.dropna())

fig, ax = plt.subplots(figsize=(12, 6))

rolling_mean = ng_ts.rolling(window=30).mean()
rolling_std = ng_ts.rolling(window=30).std()

ax.plot(ng_ts, color='#2C3E50', linewidth=1, alpha=0.7, label='Original')
ax.plot(rolling_mean, color='red', linewidth=2, label='Rolling Mean (30 days)')
ax.plot(rolling_std, color='green', linewidth=2, label='Rolling Std (30 days)')

ax.set_title('Stationarity Test - Rolling Statistics', fontsize=16, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price ($/MMBtu)', fontsize=12)
ax.legend(loc='upper left')
ax.grid(True, alpha=0.3)

adf_text = f"""ADF Test:
Statistic: {adf_result[0]:.4f}
p-value: {adf_result[1]:.4f}
Result: {'STATIONARY' if adf_result[1] < 0.05 else 'NON-STATIONARY'}
"""

ax.text(0.02, 0.98, adf_text, transform=ax.transAxes, fontsize=10, 
        verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()
plt.savefig('eda_results/07_stationarity_test.png', dpi=300, bbox_inches='tight')
print("Stationarity test saved")
plt.close()

# ============================================================================
# SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("GENERATING SUMMARY REPORT")
print("="*80)

with open('eda_results/natural_gas_eda_summary.txt', 'w') as f:
    f.write("NATURAL GAS PRICE - EDA SUMMARY\n")
    f.write("="*80 + "\n\n")
    
    f.write("1. DATASET OVERVIEW\n")
    f.write("-"*80 + "\n")
    f.write(f"Total observations: {len(ng_data)}\n")
    f.write(f"Date range: {ng_data['date'].min()} to {ng_data['date'].max()}\n\n")
    
    f.write("2. STATISTICS\n")
    f.write("-"*80 + "\n")
    f.write(f"Mean: ${ng_data['price'].mean():.3f}\n")
    f.write(f"Median: ${ng_data['price'].median():.3f}\n")
    f.write(f"Std Dev: ${ng_data['price'].std():.3f}\n")
    f.write(f"Min: ${ng_data['price'].min():.3f}\n")
    f.write(f"Max: ${ng_data['price'].max():.3f}\n\n")
    
    f.write("3. OUTLIERS\n")
    f.write("-"*80 + "\n")
    f.write(f"Z-score outliers: {len(outliers_z)}\n")
    f.write(f"IQR outliers: {len(outliers_iqr)}\n\n")
    
    f.write("4. STATIONARITY\n")
    f.write("-"*80 + "\n")
    f.write(f"ADF Statistic: {adf_result[0]:.4f}\n")
    f.write(f"p-value: {adf_result[1]:.4f}\n")
    f.write(f"Result: {'STATIONARY' if adf_result[1] < 0.05 else 'NON-STATIONARY'}\n\n")
    
    f.write("5. KEY FINDINGS\n")
    f.write("-"*80 + "\n")
    f.write("- High volatility with significant price spikes\n")
    f.write("- Clear seasonal pattern (winter peaks)\n")
    f.write("- Strong autocorrelation\n")
    f.write("- Multiple outliers from major events\n")

print("\nEDA COMPLETED!")
print(f"Results saved in: eda_results/")
print(f"Price range: ${ng_data['price'].min():.2f} - ${ng_data['price'].max():.2f}")
print(f"Average: ${ng_data['price'].mean():.2f}")
print(f"Outliers: {len(outliers_z)} (Z-score), {len(outliers_iqr)} (IQR)")
print(f"Stationarity: {'Yes' if adf_result[1] < 0.05 else 'No'}")
