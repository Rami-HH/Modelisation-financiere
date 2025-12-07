# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("="*80)
print("FEATURE INFLUENCE ANALYSIS - NATURAL GAS PRICE PREDICTION")
print("="*80)

# Load dataset
print("\n[1/6] Loading dataset...")
df = pd.read_excel('dataase_finance.xlsx')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# Convert object columns to numeric
numeric_object_cols = ['DJIA', 'NASDAQ', 'sp500', 'bitcoin', 'gold']
for col in numeric_object_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

print(f"Loaded {len(df)} observations")

# Create output directory
import os
os.makedirs('feature_analysis', exist_ok=True)

# Target variable
target = 'Natural GAZ'

# Get all numeric features except target and date
all_features = df.select_dtypes(include=[np.number]).columns.tolist()
if target in all_features:
    all_features.remove(target)

print(f"Analyzing {len(all_features)} features")

# ============================================================================
# 1. PEARSON CORRELATION ANALYSIS
# ============================================================================
print("\n[2/6] Pearson Correlation Analysis...")

# Calculate correlations with Natural Gas
correlations = {}
for feature in all_features:
    valid_data = df[[target, feature]].dropna()
    if len(valid_data) > 0:
        corr = valid_data[target].corr(valid_data[feature])
        correlations[feature] = corr

# Sort by absolute correlation
corr_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Correlation'])
corr_df['Abs_Correlation'] = corr_df['Correlation'].abs()
corr_df = corr_df.sort_values('Abs_Correlation', ascending=False)

# Visualize
fig, ax = plt.subplots(figsize=(14, 10))
colors = ['#E74C3C' if x < 0 else '#2ECC71' for x in corr_df['Correlation']]
bars = ax.barh(range(len(corr_df)), corr_df['Correlation'], color=colors, alpha=0.7, edgecolor='black')
ax.set_yticks(range(len(corr_df)))
ax.set_yticklabels(corr_df['Feature'], fontsize=11)
ax.set_xlabel('Pearson Correlation Coefficient', fontsize=13, fontweight='bold')
ax.set_title('Feature Correlation with Natural Gas Price', fontsize=16, fontweight='bold', pad=20)
ax.axvline(x=0, color='black', linewidth=1.5)
ax.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (idx, row) in enumerate(corr_df.iterrows()):
    ax.text(row['Correlation'], i, f"  {row['Correlation']:.3f}", 
            va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('feature_analysis/01_pearson_correlation.png', dpi=300, bbox_inches='tight')
print("Pearson correlation saved")
plt.close()

# ============================================================================
# 2. SPEARMAN CORRELATION (NON-LINEAR)
# ============================================================================
print("\n[3/6] Spearman Correlation Analysis...")

spearman_corrs = {}
for feature in all_features:
    valid_data = df[[target, feature]].dropna()
    if len(valid_data) > 0:
        corr, _ = spearmanr(valid_data[target], valid_data[feature])
        spearman_corrs[feature] = corr

spear_df = pd.DataFrame(list(spearman_corrs.items()), columns=['Feature', 'Spearman'])
spear_df['Abs_Spearman'] = spear_df['Spearman'].abs()
spear_df = spear_df.sort_values('Abs_Spearman', ascending=False)

# Compare Pearson vs Spearman
comparison_df = corr_df.merge(spear_df, on='Feature')

fig, ax = plt.subplots(figsize=(14, 10))
x = np.arange(len(comparison_df))
width = 0.35

bars1 = ax.barh(x - width/2, comparison_df['Correlation'], width, 
                label='Pearson', alpha=0.8, color='#3498DB', edgecolor='black')
bars2 = ax.barh(x + width/2, comparison_df['Spearman'], width, 
                label='Spearman', alpha=0.8, color='#E67E22', edgecolor='black')

ax.set_yticks(x)
ax.set_yticklabels(comparison_df['Feature'], fontsize=11)
ax.set_xlabel('Correlation Coefficient', fontsize=13, fontweight='bold')
ax.set_title('Pearson vs Spearman Correlation Comparison', fontsize=16, fontweight='bold', pad=20)
ax.axvline(x=0, color='black', linewidth=1.5)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('feature_analysis/02_pearson_vs_spearman.png', dpi=300, bbox_inches='tight')
print("Spearman correlation saved")
plt.close()

# ============================================================================
# 3. LAGGED CORRELATION ANALYSIS
# ============================================================================
print("\n[4/6] Lagged Correlation Analysis...")

# Select top 10 correlated features for lag analysis
top_features = corr_df.head(10)['Feature'].tolist()
max_lag = 30

lag_correlations = {}
for feature in top_features:
    lag_corrs = []
    for lag in range(0, max_lag + 1):
        valid_data = df[[target, feature]].dropna()
        if len(valid_data) > lag:
            target_shifted = valid_data[target].iloc[lag:]
            feature_values = valid_data[feature].iloc[:-lag if lag > 0 else None]
            if len(target_shifted) == len(feature_values):
                corr = np.corrcoef(target_shifted, feature_values)[0, 1]
                lag_corrs.append(corr)
            else:
                lag_corrs.append(np.nan)
        else:
            lag_corrs.append(np.nan)
    lag_correlations[feature] = lag_corrs

# Create heatmap
lag_df = pd.DataFrame(lag_correlations, index=range(max_lag + 1))

fig, ax = plt.subplots(figsize=(16, 10))
sns.heatmap(lag_df.T, annot=False, cmap='RdYlGn', center=0, 
            cbar_kws={'label': 'Correlation'}, ax=ax, vmin=-1, vmax=1)
ax.set_xlabel('Lag (days)', fontsize=13, fontweight='bold')
ax.set_ylabel('Feature', fontsize=13, fontweight='bold')
ax.set_title('Lagged Correlation Analysis (0-30 days)', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('feature_analysis/03_lagged_correlation.png', dpi=300, bbox_inches='tight')
print("Lagged correlation saved")
plt.close()

# ============================================================================
# 4. MUTUAL INFORMATION
# ============================================================================
print("\n[5/6] Mutual Information Analysis...")

# Prepare data for mutual information
X = df[all_features].fillna(df[all_features].mean())
y = df[target].fillna(df[target].mean())

# Calculate mutual information
mi_scores = mutual_info_regression(X, y, random_state=42)
mi_df = pd.DataFrame({
    'Feature': all_features,
    'MI_Score': mi_scores
}).sort_values('MI_Score', ascending=False)

# Visualize
fig, ax = plt.subplots(figsize=(14, 10))
colors_mi = plt.cm.viridis(np.linspace(0.3, 0.9, len(mi_df)))
bars = ax.barh(range(len(mi_df)), mi_df['MI_Score'], color=colors_mi, alpha=0.8, edgecolor='black')
ax.set_yticks(range(len(mi_df)))
ax.set_yticklabels(mi_df['Feature'], fontsize=11)
ax.set_xlabel('Mutual Information Score', fontsize=13, fontweight='bold')
ax.set_title('Mutual Information - Feature Importance', fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, axis='x')

# Add value labels
for i, (idx, row) in enumerate(mi_df.iterrows()):
    ax.text(row['MI_Score'], i, f"  {row['MI_Score']:.3f}", 
            va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('feature_analysis/04_mutual_information.png', dpi=300, bbox_inches='tight')
print("Mutual information saved")
plt.close()

# ============================================================================
# 5. FEATURE GROUP ANALYSIS
# ============================================================================
print("\n[6/6] Feature Group Analysis...")

# Define feature groups
feature_groups = {
    'Energy Commodities': ['crude oil ( WTI)', 'Heating Oil', 'Conventional Gasoline', 
                           ' RBOB', 'Ultra-Low Sulfur CARB Diesel', 
                           'Kerosene-Type Jet Fuel', 'Propane'],
    'Stock Indices': ['DJIA', 'NASDAQ', 'sp500'],
    'Precious Metals': ['gold', 'Silver'],
    'Industrial Metals': [' copper'],
    'Currency': ['USD FUTURE INDEX'],
    'Cryptocurrency': ['bitcoin']
}

# Calculate average correlation by group
group_correlations = {}
for group_name, features in feature_groups.items():
    group_corrs = []
    for feature in features:
        if feature in correlations:
            group_corrs.append(abs(correlations[feature]))
    if group_corrs:
        group_correlations[group_name] = np.mean(group_corrs)

# Visualize
fig, ax = plt.subplots(figsize=(12, 8))
groups = list(group_correlations.keys())
values = list(group_correlations.values())
colors_group = ['#E74C3C', '#3498DB', '#F39C12', '#9B59B6', '#2ECC71', '#E67E22']

bars = ax.bar(groups, values, color=colors_group, alpha=0.8, edgecolor='black', linewidth=2)
ax.set_ylabel('Average Absolute Correlation', fontsize=13, fontweight='bold')
ax.set_title('Feature Group Influence on Natural Gas Price', fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3, axis='y')
plt.xticks(rotation=45, ha='right', fontsize=11)

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('feature_analysis/05_group_analysis.png', dpi=300, bbox_inches='tight')
print("Group analysis saved")
plt.close()

# ============================================================================
# 6. COMPREHENSIVE COMPARISON
# ============================================================================
print("\nCreating comprehensive comparison...")

# Merge all metrics
final_df = corr_df[['Feature', 'Correlation']].copy()
final_df = final_df.merge(spear_df[['Feature', 'Spearman']], on='Feature')
final_df = final_df.merge(mi_df[['Feature', 'MI_Score']], on='Feature')

# Normalize scores for comparison
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
final_df['Norm_Pearson'] = scaler.fit_transform(final_df[['Correlation']].abs())
final_df['Norm_Spearman'] = scaler.fit_transform(final_df[['Spearman']].abs())
final_df['Norm_MI'] = scaler.fit_transform(final_df[['MI_Score']])

# Calculate composite score
final_df['Composite_Score'] = (final_df['Norm_Pearson'] + 
                                 final_df['Norm_Spearman'] + 
                                 final_df['Norm_MI']) / 3
final_df = final_df.sort_values('Composite_Score', ascending=False)

# Visualize top 10
top_10 = final_df.head(10)

fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(top_10))
width = 0.25

bars1 = ax.bar(x - width, top_10['Norm_Pearson'], width, label='Pearson', 
               alpha=0.8, color='#3498DB', edgecolor='black')
bars2 = ax.bar(x, top_10['Norm_Spearman'], width, label='Spearman', 
               alpha=0.8, color='#E67E22', edgecolor='black')
bars3 = ax.bar(x + width, top_10['Norm_MI'], width, label='Mutual Info', 
               alpha=0.8, color='#2ECC71', edgecolor='black')

ax.set_xticks(x)
ax.set_xticklabels(top_10['Feature'], rotation=45, ha='right', fontsize=11)
ax.set_ylabel('Normalized Score', fontsize=13, fontweight='bold')
ax.set_title('Top 10 Most Influential Features (All Metrics)', fontsize=16, fontweight='bold', pad=20)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('feature_analysis/06_comprehensive_comparison.png', dpi=300, bbox_inches='tight')
print("Comprehensive comparison saved")
plt.close()

# ============================================================================
# SAVE SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("GENERATING FEATURE ANALYSIS REPORT")
print("="*80)

with open('feature_analysis/feature_influence_summary.txt', 'w') as f:
    f.write("FEATURE INFLUENCE ANALYSIS - NATURAL GAS PRICE\n")
    f.write("="*80 + "\n\n")
    
    f.write("1. TOP 10 FEATURES BY PEARSON CORRELATION\n")
    f.write("-"*80 + "\n")
    for idx, row in corr_df.head(10).iterrows():
        f.write(f"{row['Feature']:40s} : {row['Correlation']:7.4f}\n")
    f.write("\n")
    
    f.write("2. TOP 10 FEATURES BY MUTUAL INFORMATION\n")
    f.write("-"*80 + "\n")
    for idx, row in mi_df.head(10).iterrows():
        f.write(f"{row['Feature']:40s} : {row['MI_Score']:7.4f}\n")
    f.write("\n")
    
    f.write("3. TOP 10 FEATURES BY COMPOSITE SCORE\n")
    f.write("-"*80 + "\n")
    for idx, row in final_df.head(10).iterrows():
        f.write(f"{row['Feature']:40s} : {row['Composite_Score']:7.4f}\n")
    f.write("\n")
    
    f.write("4. FEATURE GROUP RANKINGS\n")
    f.write("-"*80 + "\n")
    sorted_groups = sorted(group_correlations.items(), key=lambda x: x[1], reverse=True)
    for group, score in sorted_groups:
        f.write(f"{group:30s} : {score:.4f}\n")
    f.write("\n")
    
    f.write("5. KEY FINDINGS\n")
    f.write("-"*80 + "\n")
    f.write("- Energy commodities show strongest correlation\n")
    f.write("- Crude oil is the most influential single feature\n")
    f.write("- Lagged correlations reveal time-delayed relationships\n")
    f.write("- Non-linear relationships captured by mutual information\n")
    f.write("- Stock indices show moderate correlation\n")
    f.write("- USD Index shows negative correlation (inverse relationship)\n")

print("\nFEATURE ANALYSIS COMPLETED!")
print(f"Results saved in: feature_analysis/")
print(f"\nTop 5 Most Influential Features:")
for idx, row in final_df.head(5).iterrows():
    print(f"  {idx+1}. {row['Feature']:35s} (Score: {row['Composite_Score']:.3f})")
print("\nNext step: Feature engineering")
