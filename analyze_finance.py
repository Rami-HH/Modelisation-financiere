import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load the dataset
print("Loading dataset...")
df = pd.read_excel('dataase_finance.xlsx')

# Basic dataset information
print("\n" + "="*80)
print("DATASET OVERVIEW")
print("="*80)
print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nColumn names and types:")
print(df.dtypes)

print("\n" + "="*80)
print("FIRST FEW ROWS")
print("="*80)
print(df.head(10))

print("\n" + "="*80)
print("STATISTICAL SUMMARY")
print("="*80)
print(df.describe())

print("\n" + "="*80)
print("MISSING VALUES")
print("="*80)
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing Count'] > 0])

print("\n" + "="*80)
print("DATA TYPES BREAKDOWN")
print("="*80)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()

print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols}")
print(f"\nCategorical columns ({len(categorical_cols)}): {categorical_cols}")
print(f"\nDatetime columns ({len(datetime_cols)}): {datetime_cols}")

# Save detailed info to file
with open('dataset_info.txt', 'w', encoding='utf-8') as f:
    f.write("FINANCIAL DATASET ANALYSIS\n")
    f.write("="*80 + "\n\n")
    f.write(f"Dataset shape: {df.shape[0]} rows × {df.shape[1]} columns\n\n")
    f.write("COLUMNS:\n")
    f.write(df.dtypes.to_string())
    f.write("\n\n" + "="*80 + "\n")
    f.write("STATISTICAL SUMMARY:\n")
    f.write(df.describe().to_string())
    f.write("\n\n" + "="*80 + "\n")
    f.write("MISSING VALUES:\n")
    f.write(missing_df[missing_df['Missing Count'] > 0].to_string())

print("\n✓ Dataset information saved to 'dataset_info.txt'")
print("\nDataset loaded successfully! Ready for visualization.")
