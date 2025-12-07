import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set modern style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Load the dataset
print("Loading dataset...")
df = pd.read_excel('dataase_finance.xlsx')

# Convert object columns to numeric (they appear to be stored as strings)
numeric_object_cols = ['DJIA', 'NASDAQ', 'sp500', 'bitcoin', 'gold']
for col in numeric_object_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

# Create output directory for visualizations
import os
os.makedirs('visualizations', exist_ok=True)

print("Creating visualizations...")

# ============================================================================
# 1. TIME SERIES ANALYSIS - Energy Commodities
# ============================================================================
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.suptitle('Energy Commodities Price Trends (2015-2024)', fontsize=20, fontweight='bold', y=0.995)

energy_cols = ['crude oil ( WTI)', 'Heating Oil', 'Conventional Gasoline', 
               ' RBOB', 'Ultra-Low Sulfur CARB Diesel', 'Kerosene-Type Jet Fuel', 
               'Propane', 'Natural GAZ']

colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(energy_cols)))

for idx, (col, color) in enumerate(zip(energy_cols, colors)):
    ax = axes[idx // 3, idx % 3]
    if col in df.columns:
        ax.plot(df['date'], df[col], color=color, linewidth=1.5, alpha=0.8)
        ax.fill_between(df['date'], df[col], alpha=0.3, color=color)
        ax.set_title(col.strip(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Price ($)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)

# Remove empty subplot
if len(energy_cols) < 9:
    fig.delaxes(axes[2, 2])

plt.tight_layout()
plt.savefig('visualizations/01_energy_commodities_trends.png', dpi=300, bbox_inches='tight')
print("✓ Energy commodities trends saved")
plt.close()

# ============================================================================
# 2. STOCK INDICES COMPARISON
# ============================================================================
fig, ax = plt.subplots(figsize=(16, 8))
stock_indices = ['DJIA', 'NASDAQ', 'sp500']
colors_stock = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for idx, (col, color) in enumerate(zip(stock_indices, colors_stock)):
    if col in df.columns:
        # Normalize to show percentage change from start
        normalized = (df[col] / df[col].iloc[0]) * 100
        ax.plot(df['date'], normalized, label=col, color=color, linewidth=2.5, alpha=0.9)

ax.set_title('Stock Market Indices Performance (Normalized to 100)', 
             fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=14, fontweight='bold')
ax.set_ylabel('Normalized Value (Base = 100)', fontsize=14, fontweight='bold')
ax.legend(fontsize=12, loc='upper left', framealpha=0.9)
ax.grid(True, alpha=0.3, linestyle='--')
ax.tick_params(axis='both', labelsize=11)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visualizations/02_stock_indices_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Stock indices comparison saved")
plt.close()

# ============================================================================
# 3. BITCOIN vs GOLD vs SILVER (Safe Haven Assets)
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Alternative Assets: Bitcoin vs Precious Metals', fontsize=18, fontweight='bold')

# Bitcoin
if 'bitcoin' in df.columns:
    axes[0].plot(df['date'], df['bitcoin'], color='#F7931A', linewidth=2)
    axes[0].fill_between(df['date'], df['bitcoin'], alpha=0.3, color='#F7931A')
    axes[0].set_title('Bitcoin Price', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Price ($)', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)

# Gold
if 'gold' in df.columns:
    axes[1].plot(df['date'], df['gold'], color='#FFD700', linewidth=2)
    axes[1].fill_between(df['date'], df['gold'], alpha=0.3, color='#FFD700')
    axes[1].set_title('Gold Price', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Price ($)', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)

# Silver
if 'Silver' in df.columns:
    axes[2].plot(df['date'], df['Silver'], color='#C0C0C0', linewidth=2)
    axes[2].fill_between(df['date'], df['Silver'], alpha=0.3, color='#C0C0C0')
    axes[2].set_title('Silver Price', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Price ($)', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    axes[2].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('visualizations/03_alternative_assets.png', dpi=300, bbox_inches='tight')
print("✓ Alternative assets comparison saved")
plt.close()

# ============================================================================
# 4. CORRELATION HEATMAP
# ============================================================================
fig, ax = plt.subplots(figsize=(16, 14))

# Select numeric columns for correlation
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'date' in numeric_cols:
    numeric_cols.remove('date')

corr_matrix = df[numeric_cols].corr()

# Create mask for upper triangle
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
            cmap='plasma', center=0, square=True, linewidths=1,
            cbar_kws={"shrink": 0.8}, ax=ax, vmin=-1, vmax=1)

ax.set_title('Correlation Matrix - Financial Assets & Commodities', 
             fontsize=18, fontweight='bold', pad=20)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig('visualizations/04_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved")
plt.close()

# ============================================================================
# 5. CRUDE OIL vs NATURAL GAS
# ============================================================================
fig, ax1 = plt.subplots(figsize=(16, 8))

color1 = '#2C3E50'
ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
ax1.set_ylabel('Crude Oil (WTI) - $/barrel', color=color1, fontsize=14, fontweight='bold')
ax1.plot(df['date'], df['crude oil ( WTI)'], color=color1, linewidth=2.5, label='Crude Oil')
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
color2 = '#E74C3C'
ax2.set_ylabel('Natural Gas - $/MMBtu', color=color2, fontsize=14, fontweight='bold')
ax2.plot(df['date'], df['Natural GAZ'], color=color2, linewidth=2.5, label='Natural Gas')
ax2.tick_params(axis='y', labelcolor=color2)

plt.title('Crude Oil vs Natural Gas Price Comparison', fontsize=18, fontweight='bold', pad=20)
plt.xticks(rotation=45)
fig.tight_layout()
plt.savefig('visualizations/05_oil_vs_gas.png', dpi=300, bbox_inches='tight')
print("✓ Oil vs Gas comparison saved")
plt.close()

# ============================================================================
# 6. DISTRIBUTION PLOTS
# ============================================================================
fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.suptitle('Price Distribution Analysis', fontsize=20, fontweight='bold', y=0.995)

key_assets = ['crude oil ( WTI)', 'Natural GAZ', 'DJIA', 'NASDAQ', 
              'sp500', 'bitcoin', 'gold', 'Silver', ' copper']

colors_dist = plt.cm.viridis(np.linspace(0.1, 0.9, len(key_assets)))

for idx, (col, color) in enumerate(zip(key_assets, colors_dist)):
    ax = axes[idx // 3, idx % 3]
    if col in df.columns:
        data = df[col].dropna()
        ax.hist(data, bins=50, color=color, alpha=0.7, edgecolor='black')
        ax.axvline(data.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {data.mean():.2f}')
        ax.axvline(data.median(), color='green', linestyle='--', linewidth=2, label=f'Median: {data.median():.2f}')
        ax.set_title(col.strip(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Price', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/06_price_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Price distributions saved")
plt.close()

# ============================================================================
# 7. VOLATILITY ANALYSIS
# ============================================================================
fig, ax = plt.subplots(figsize=(16, 8))

# Calculate rolling volatility (30-day standard deviation)
volatility_assets = ['crude oil ( WTI)', 'bitcoin', 'gold', 'NASDAQ']
colors_vol = ['#E74C3C', '#F39C12', '#FFD700', '#3498DB']

for col, color in zip(volatility_assets, colors_vol):
    if col in df.columns:
        rolling_std = df[col].rolling(window=30).std()
        ax.plot(df['date'], rolling_std, label=col.strip(), color=color, linewidth=2, alpha=0.8)

ax.set_title('30-Day Rolling Volatility Comparison', fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('Date', fontsize=14, fontweight='bold')
ax.set_ylabel('Standard Deviation', fontsize=14, fontweight='bold')
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visualizations/07_volatility_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Volatility analysis saved")
plt.close()

# ============================================================================
# 8. YEARLY AVERAGE COMPARISON
# ============================================================================
df['year'] = pd.to_datetime(df['date']).dt.year
yearly_avg = df.groupby('year')[numeric_cols].mean()

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Yearly Average Prices', fontsize=20, fontweight='bold')

# Crude Oil
axes[0, 0].bar(yearly_avg.index, yearly_avg['crude oil ( WTI)'], color='#34495E', alpha=0.8, edgecolor='black')
axes[0, 0].set_title('Crude Oil (WTI)', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Average Price ($)', fontsize=12)
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Bitcoin
if 'bitcoin' in yearly_avg.columns:
    axes[0, 1].bar(yearly_avg.index, yearly_avg['bitcoin'], color='#F7931A', alpha=0.8, edgecolor='black')
    axes[0, 1].set_title('Bitcoin', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Average Price ($)', fontsize=12)
    axes[0, 1].grid(True, alpha=0.3, axis='y')

# Gold
if 'gold' in yearly_avg.columns:
    axes[1, 0].bar(yearly_avg.index, yearly_avg['gold'], color='#FFD700', alpha=0.8, edgecolor='black')
    axes[1, 0].set_title('Gold', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('Average Price ($)', fontsize=12)
    axes[1, 0].set_xlabel('Year', fontsize=12)
    axes[1, 0].grid(True, alpha=0.3, axis='y')

# Natural Gas
axes[1, 1].bar(yearly_avg.index, yearly_avg['Natural GAZ'], color='#E74C3C', alpha=0.8, edgecolor='black')
axes[1, 1].set_title('Natural Gas', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Average Price ($)', fontsize=12)
axes[1, 1].set_xlabel('Year', fontsize=12)
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('visualizations/08_yearly_averages.png', dpi=300, bbox_inches='tight')
print("✓ Yearly averages saved")
plt.close()

# ============================================================================
# 9. USD INDEX vs COMMODITIES
# ============================================================================
fig, ax1 = plt.subplots(figsize=(16, 8))

# USD Index
color1 = '#2ECC71'
ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
ax1.set_ylabel('USD Future Index', color=color1, fontsize=14, fontweight='bold')
ax1.plot(df['date'], df['USD FUTURE INDEX'], color=color1, linewidth=2.5, alpha=0.8)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, alpha=0.3)

# Gold on secondary axis
ax2 = ax1.twinx()
color2 = '#FFD700'
ax2.set_ylabel('Gold Price ($)', color=color2, fontsize=14, fontweight='bold')
if 'gold' in df.columns:
    ax2.plot(df['date'], df['gold'], color=color2, linewidth=2.5, alpha=0.8)
ax2.tick_params(axis='y', labelcolor=color2)

plt.title('USD Index vs Gold (Inverse Relationship)', fontsize=18, fontweight='bold', pad=20)
plt.xticks(rotation=45)
fig.tight_layout()
plt.savefig('visualizations/09_usd_vs_gold.png', dpi=300, bbox_inches='tight')
print("✓ USD vs Gold comparison saved")
plt.close()

# ============================================================================
# 10. SUMMARY STATISTICS TABLE
# ============================================================================
fig, ax = plt.subplots(figsize=(18, 10))
ax.axis('tight')
ax.axis('off')

summary_stats = df[numeric_cols].describe().T
summary_stats = summary_stats.round(2)
summary_stats = summary_stats[['mean', 'std', 'min', '25%', '50%', '75%', 'max']]

table = ax.table(cellText=summary_stats.values,
                rowLabels=summary_stats.index,
                colLabels=summary_stats.columns,
                cellLoc='center',
                loc='center',
                colWidths=[0.1]*len(summary_stats.columns))

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

# Color header
for i in range(len(summary_stats.columns)):
    table[(0, i)].set_facecolor('#34495E')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Color row labels
for i in range(len(summary_stats.index)):
    table[(i+1, -1)].set_facecolor('#ECF0F1')
    table[(i+1, -1)].set_text_props(weight='bold')

plt.title('Statistical Summary of All Financial Assets', fontsize=18, fontweight='bold', pad=20)
plt.savefig('visualizations/10_summary_statistics.png', dpi=300, bbox_inches='tight')
print("✓ Summary statistics table saved")
plt.close()

print("\n" + "="*80)
print("✓ ALL VISUALIZATIONS COMPLETED!")
print("="*80)
print(f"\nTotal visualizations created: 10")
print(f"Output directory: visualizations/")
print("\nGenerated files:")
print("  1. 01_energy_commodities_trends.png")
print("  2. 02_stock_indices_comparison.png")
print("  3. 03_alternative_assets.png")
print("  4. 04_correlation_heatmap.png")
print("  5. 05_oil_vs_gas.png")
print("  6. 06_price_distributions.png")
print("  7. 07_volatility_analysis.png")
print("  8. 08_yearly_averages.png")
print("  9. 09_usd_vs_gold.png")
print(" 10. 10_summary_statistics.png")
print("\n" + "="*80)
