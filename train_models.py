# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("="*80)
print("MODEL TRAINING - NATURAL GAS PRICE PREDICTION")
print("="*80)

# Load engineered dataset
print("\n[1/7] Loading engineered dataset...")
df = pd.read_csv('engineered_dataset.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"Dataset shape: {df.shape}")

# Create output directory
import os
os.makedirs('models', exist_ok=True)
os.makedirs('model_results', exist_ok=True)

# ============================================================================
# 1. DATA PREPARATION
# ============================================================================
print("\n[2/7] Preparing data for training...")

# Target variable
target_col = 'Natural GAZ'

# Remove date and target from features
feature_cols = [col for col in df.columns if col not in ['date', target_col]]

# Handle missing values - forward fill for time series
df_clean = df.copy()
df_clean[feature_cols] = df_clean[feature_cols].fillna(method='ffill').fillna(method='bfill')
df_clean = df_clean.dropna(subset=[target_col])

print(f"Clean dataset shape: {df_clean.shape}")

# Prepare X and y
X = df_clean[feature_cols]
y = df_clean[target_col]

# Time-based split (70% train, 15% validation, 15% test)
train_size = int(len(X) * 0.70)
val_size = int(len(X) * 0.15)

X_train = X[:train_size]
y_train = y[:train_size]
X_val = X[train_size:train_size+val_size]
y_val = y[train_size:train_size+val_size]
X_test = X[train_size+val_size:]
y_test = y[train_size+val_size:]

print(f"\nTrain set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")
print(f"Test set: {X_test.shape}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
print("\nScaler saved")

# ============================================================================
# 2. BASELINE MODELS
# ============================================================================
print("\n[3/7] Training baseline models...")

results = {}

# Naive forecast (last value)
y_pred_naive = np.full(len(y_test), y_train.iloc[-1])
rmse_naive = np.sqrt(mean_squared_error(y_test, y_pred_naive))
mae_naive = mean_absolute_error(y_test, y_pred_naive)
r2_naive = r2_score(y_test, y_pred_naive)

results['Naive Forecast'] = {
    'RMSE': rmse_naive,
    'MAE': mae_naive,
    'R2': r2_naive
}
print(f"Naive Forecast - RMSE: {rmse_naive:.4f}, MAE: {mae_naive:.4f}, R2: {r2_naive:.4f}")

# Moving Average (30-day)
ma_30 = y_train.rolling(window=30).mean().iloc[-1]
y_pred_ma = np.full(len(y_test), ma_30)
rmse_ma = np.sqrt(mean_squared_error(y_test, y_pred_ma))
mae_ma = mean_absolute_error(y_test, y_pred_ma)
r2_ma = r2_score(y_test, y_pred_ma)

results['Moving Average'] = {
    'RMSE': rmse_ma,
    'MAE': mae_ma,
    'R2': r2_ma
}
print(f"Moving Average - RMSE: {rmse_ma:.4f}, MAE: {mae_ma:.4f}, R2: {r2_ma:.4f}")

# ============================================================================
# 3. LINEAR MODELS
# ============================================================================
print("\n[4/7] Training linear models...")

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
mae_lr = mean_absolute_error(y_test, y_pred_lr)
r2_lr = r2_score(y_test, y_pred_lr)

results['Linear Regression'] = {
    'RMSE': rmse_lr,
    'MAE': mae_lr,
    'R2': r2_lr,
    'model': lr
}
print(f"Linear Regression - RMSE: {rmse_lr:.4f}, MAE: {mae_lr:.4f}, R2: {r2_lr:.4f}")

# Ridge Regression
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)
y_pred_ridge = ridge.predict(X_test_scaled)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
r2_ridge = r2_score(y_test, y_pred_ridge)

results['Ridge Regression'] = {
    'RMSE': rmse_ridge,
    'MAE': mae_ridge,
    'R2': r2_ridge,
    'model': ridge
}
print(f"Ridge Regression - RMSE: {rmse_ridge:.4f}, MAE: {mae_ridge:.4f}, R2: {r2_ridge:.4f}")

# Lasso Regression
lasso = Lasso(alpha=0.01)
lasso.fit(X_train_scaled, y_train)
y_pred_lasso = lasso.predict(X_test_scaled)
rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
mae_lasso = mean_absolute_error(y_test, y_pred_lasso)
r2_lasso = r2_score(y_test, y_pred_lasso)

results['Lasso Regression'] = {
    'RMSE': rmse_lasso,
    'MAE': mae_lasso,
    'R2': r2_lasso,
    'model': lasso
}
print(f"Lasso Regression - RMSE: {rmse_lasso:.4f}, MAE: {mae_lasso:.4f}, R2: {r2_lasso:.4f}")

# ElasticNet
elasticnet = ElasticNet(alpha=0.01, l1_ratio=0.5)
elasticnet.fit(X_train_scaled, y_train)
y_pred_en = elasticnet.predict(X_test_scaled)
rmse_en = np.sqrt(mean_squared_error(y_test, y_pred_en))
mae_en = mean_absolute_error(y_test, y_pred_en)
r2_en = r2_score(y_test, y_pred_en)

results['ElasticNet'] = {
    'RMSE': rmse_en,
    'MAE': mae_en,
    'R2': r2_en,
    'model': elasticnet
}
print(f"ElasticNet - RMSE: {rmse_en:.4f}, MAE: {mae_en:.4f}, R2: {r2_en:.4f}")

# ============================================================================
# 4. TREE-BASED MODELS
# ============================================================================
print("\n[5/7] Training tree-based models...")

# Random Forest
rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
mae_rf = mean_absolute_error(y_test, y_pred_rf)
r2_rf = r2_score(y_test, y_pred_rf)

results['Random Forest'] = {
    'RMSE': rmse_rf,
    'MAE': mae_rf,
    'R2': r2_rf,
    'model': rf
}
print(f"Random Forest - RMSE: {rmse_rf:.4f}, MAE: {mae_rf:.4f}, R2: {r2_rf:.4f}")

# Gradient Boosting
gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
rmse_gb = np.sqrt(mean_squared_error(y_test, y_pred_gb))
mae_gb = mean_absolute_error(y_test, y_pred_gb)
r2_gb = r2_score(y_test, y_pred_gb)

results['Gradient Boosting'] = {
    'RMSE': rmse_gb,
    'MAE': mae_gb,
    'R2': r2_gb,
    'model': gb
}
print(f"Gradient Boosting - RMSE: {rmse_gb:.4f}, MAE: {mae_gb:.4f}, R2: {r2_gb:.4f}")

# ============================================================================
# 5. ADVANCED MODELS
# ============================================================================
print("\n[6/7] Training advanced models...")

# SVR
svr = SVR(kernel='rbf', C=10, epsilon=0.1)
svr.fit(X_train_scaled, y_train)
y_pred_svr = svr.predict(X_test_scaled)
rmse_svr = np.sqrt(mean_squared_error(y_test, y_pred_svr))
mae_svr = mean_absolute_error(y_test, y_pred_svr)
r2_svr = r2_score(y_test, y_pred_svr)

results['SVR'] = {
    'RMSE': rmse_svr,
    'MAE': mae_svr,
    'R2': r2_svr,
    'model': svr
}
print(f"SVR - RMSE: {rmse_svr:.4f}, MAE: {mae_svr:.4f}, R2: {r2_svr:.4f}")

# Neural Network
mlp = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42, early_stopping=True)
mlp.fit(X_train_scaled, y_train)
y_pred_mlp = mlp.predict(X_test_scaled)
rmse_mlp = np.sqrt(mean_squared_error(y_test, y_pred_mlp))
mae_mlp = mean_absolute_error(y_test, y_pred_mlp)
r2_mlp = r2_score(y_test, y_pred_mlp)

results['Neural Network'] = {
    'RMSE': rmse_mlp,
    'MAE': mae_mlp,
    'R2': r2_mlp,
    'model': mlp
}
print(f"Neural Network - RMSE: {rmse_mlp:.4f}, MAE: {mae_mlp:.4f}, R2: {r2_mlp:.4f}")

# ============================================================================
# 6. SAVE RESULTS
# ============================================================================
print("\n[7/7] Saving results and models...")

# Create results DataFrame
results_df = pd.DataFrame(results).T
results_df = results_df.sort_values('RMSE')

# Save results
results_df[['RMSE', 'MAE', 'R2']].to_csv('model_results/model_comparison.csv')
print("\nModel comparison saved")

# Save best model
best_model_name = results_df.index[0]
best_model = results[best_model_name]['model']
joblib.dump(best_model, 'models/best_model.pkl')
print(f"Best model ({best_model_name}) saved")

# Save all models
for name, data in results.items():
    if 'model' in data:
        joblib.dump(data['model'], f'models/{name.replace(" ", "_").lower()}_model.pkl')

print("\n" + "="*80)
print("MODEL TRAINING COMPLETED!")
print("="*80)
print("\nModel Performance Summary:")
print(results_df[['RMSE', 'MAE', 'R2']].to_string())
print(f"\nBest Model: {best_model_name}")
print(f"  RMSE: {results_df.loc[best_model_name, 'RMSE']:.4f}")
print(f"  MAE: {results_df.loc[best_model_name, 'MAE']:.4f}")
print(f"  R2: {results_df.loc[best_model_name, 'R2']:.4f}")
