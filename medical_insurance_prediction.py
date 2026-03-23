# =============================================================================
# Medical Insurance Cost Prediction
# =============================================================================

# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Import Libraries and Load Data
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               AdaBoostRegressor, BaggingRegressor,
                               ExtraTreesRegressor, VotingRegressor)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─── Load Dataset ────────────────────────────────────────────────────────────
df = pd.read_csv('Health_Insurance.csv')

print("=" * 60)
print("TASK 1: DATA LOADING & INITIAL EXPLORATION")
print("=" * 60)
print("\n[HEAD]")
print(df.head())
print("\n[INFO]")
print(df.info())
print("\n[DESCRIBE]")
print(df.describe())

# ─────────────────────────────────────────────────────────────────────────────
# Task 2: Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

os.makedirs('plots', exist_ok=True)

# 2a. Distribution of each feature
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold')

num_cols = ['age', 'bmi', 'children', 'charges']
cat_cols = ['sex', 'smoker', 'region']

for i, col in enumerate(num_cols):
    axes[i // 3][i % 3].hist(df[col], bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[i // 3][i % 3].set_title(f'Distribution of {col}')
    axes[i // 3][i % 3].set_xlabel(col)
    axes[i // 3][i % 3].set_ylabel('Frequency')

for j, col in enumerate(cat_cols):
    ax = axes[(j + len(num_cols)) // 3][(j + len(num_cols)) % 3]
    df[col].value_counts().plot(kind='bar', ax=ax, color='coral', edgecolor='black')
    ax.set_title(f'Distribution of {col}')
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    ax.tick_params(axis='x', rotation=45)

# Hide the last empty subplot
axes[2][2].axis('off')
plt.tight_layout()
plt.savefig('plots/01_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/01_feature_distributions.png")

# 2b. Correlation heatmap (numeric only)
df_temp = df.copy()
le = LabelEncoder()
for col in cat_cols:
    df_temp[col] = le.fit_transform(df_temp[col])

plt.figure(figsize=(8, 6))
corr_matrix = df_temp.corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            square=True, linewidths=0.5)
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/02_correlation_heatmap.png")

# 2c. Charges by smoker status
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
df.groupby('smoker')['charges'].mean().plot(kind='bar', color=['green', 'red'], edgecolor='black')
plt.title('Average Charges by Smoker Status')
plt.xlabel('Smoker')
plt.ylabel('Mean Charges')
plt.xticks(rotation=0)

plt.subplot(1, 2, 2)
for s, grp in df.groupby('smoker'):
    plt.scatter(grp['bmi'], grp['charges'], alpha=0.4, label=s)
plt.xlabel('BMI')
plt.ylabel('Charges')
plt.title('BMI vs Charges (by Smoker)')
plt.legend()
plt.tight_layout()
plt.savefig('plots/03_smoker_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/03_smoker_analysis.png")

# 2d. Age vs Charges
plt.figure(figsize=(7, 5))
plt.scatter(df['age'], df['charges'], alpha=0.4, color='purple')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.title('Age vs Insurance Charges')
plt.tight_layout()
plt.savefig('plots/04_age_vs_charges.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/04_age_vs_charges.png")

# EDA Insights
print("\n[EDA INSIGHTS]")
print(f"  • Smokers pay significantly higher charges (avg ${df[df.smoker=='yes']['charges'].mean():,.0f} vs ${df[df.smoker=='no']['charges'].mean():,.0f})")
print(f"  • Charges are right-skewed (skewness = {df['charges'].skew():.2f})")
print(f"  • BMI and age show positive correlation with charges")
print(f"  • Region has relatively low impact on charges")

# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Missing Values & Outlier Treatment
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3: MISSING VALUES & OUTLIER TREATMENT")
print("=" * 60)

print("\n[Missing Values]")
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum()}")

# Outlier detection using IQR
print("\n[Outlier Detection via IQR]")
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    print(f"  {col}: {n_outliers} outliers (lower={lower:.2f}, upper={upper:.2f})")

# Boxplots for outliers
fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.suptitle('Boxplots for Outlier Detection', fontsize=14, fontweight='bold')
for i, col in enumerate(num_cols):
    axes[i].boxplot(df[col], patch_artist=True,
                    boxprops=dict(facecolor='lightblue'))
    axes[i].set_title(col)
plt.tight_layout()
plt.savefig('plots/05_boxplots_outliers.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/05_boxplots_outliers.png")

# Capping outliers in 'charges' using 99th percentile
cap_99 = df['charges'].quantile(0.99)
df['charges'] = np.where(df['charges'] > cap_99, cap_99, df['charges'])
print(f"\n  → Charges capped at 99th percentile: {cap_99:.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# Task 4: Feature Engineering & Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 4: FEATURE ENGINEERING & PREPROCESSING")
print("=" * 60)

df_model = df.copy()

# 4a. Encode categorical variables
print("\n[Encoding Categorical Variables]")
df_model['sex'] = LabelEncoder().fit_transform(df_model['sex'])            # female=0, male=1
df_model['smoker'] = LabelEncoder().fit_transform(df_model['smoker'])      # no=0, yes=1
df_model = pd.get_dummies(df_model, columns=['region'], drop_first=True)   # One-Hot Encode region
print("  → sex, smoker: Label Encoded")
print("  → region: One-Hot Encoded (drop_first=True)")
print(f"  → Final columns: {list(df_model.columns)}")

# 4b. Skewness check & treatment
print("\n[Skewness Check]")
print(f"  charges skewness (before log): {df_model['charges'].skew():.4f}")
df_model['charges'] = np.log1p(df_model['charges'])
print(f"  charges skewness (after log1p): {df_model['charges'].skew():.4f}")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
df['charges'].hist(bins=30, color='steelblue', edgecolor='black')
plt.title('Charges (Original)')
plt.subplot(1, 2, 2)
df_model['charges'].hist(bins=30, color='green', edgecolor='black')
plt.title('Charges (After log1p transform)')
plt.tight_layout()
plt.savefig('plots/06_skewness_treatment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: plots/06_skewness_treatment.png")

# 4c. Train-Test Split
X = df_model.drop('charges', axis=1)
y = df_model['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\n[Train-Test Split]")
print(f"  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# 4d. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("  → StandardScaler applied")

# ─────────────────────────────────────────────────────────────────────────────
# Task 5: Model Building
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 5: MODEL BUILDING")
print("=" * 60)

def evaluate_model(model, X_tr, X_te, y_tr, y_te, use_scaled=False):
    """Train model and return metrics dict."""
    model.fit(X_tr, y_tr)
    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    def metrics(y_true, y_pred):
        mae  = mean_absolute_error(y_true, y_pred)
        mse  = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_true, y_pred)
        n, p = len(y_true), X_tr.shape[1]
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
        return mae, mse, rmse, r2, adj_r2

    tr_mae, tr_mse, tr_rmse, tr_r2, tr_adj_r2 = metrics(y_tr, y_pred_train)
    te_mae, te_mse, te_rmse, te_r2, te_adj_r2 = metrics(y_te, y_pred_test)

    overfit = "Y" if (tr_r2 - te_r2) > 0.05 else "N"

    return {
        'model': model,
        'train_mae': tr_mae, 'test_mae': te_mae,
        'train_mse': tr_mse, 'test_mse': te_mse,
        'train_rmse': tr_rmse, 'test_rmse': te_rmse,
        'train_r2': tr_r2, 'test_r2': te_r2,
        'train_adj_r2': tr_adj_r2, 'test_adj_r2': te_adj_r2,
        'overfitting': overfit
    }

results = {}

# Linear Regression
print("\n[1] Linear Regression...")
results['Linear Regression'] = evaluate_model(
    LinearRegression(), X_train_scaled, X_test_scaled, y_train, y_test)

# Decision Tree
print("[2] Decision Tree Regressor...")
results['Decision Tree'] = evaluate_model(
    DecisionTreeRegressor(random_state=42), X_train, X_test, y_train, y_test)

# Random Forest
print("[3] Random Forest Regressor...")
results['Random Forest'] = evaluate_model(
    RandomForestRegressor(n_estimators=100, random_state=42), X_train, X_test, y_train, y_test)

# SVR
print("[4] SVR...")
results['SVR'] = evaluate_model(
    SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1), X_train_scaled, X_test_scaled, y_train, y_test)

# KNN
print("[5] KNN Regressor...")
results['KNN'] = evaluate_model(
    KNeighborsRegressor(n_neighbors=5), X_train_scaled, X_test_scaled, y_train, y_test)

# Gradient Boosting
print("[6] Gradient Boosting Regressor...")
results['Gradient Boosting'] = evaluate_model(
    GradientBoostingRegressor(n_estimators=200, random_state=42), X_train, X_test, y_train, y_test)

# AdaBoost
print("[7] AdaBoost Regressor...")
results['AdaBoost'] = evaluate_model(
    AdaBoostRegressor(n_estimators=100, random_state=42), X_train, X_test, y_train, y_test)

# Bagging
print("[8] Bagging Regressor...")
results['Bagging'] = evaluate_model(
    BaggingRegressor(n_estimators=100, random_state=42), X_train, X_test, y_train, y_test)

# Extra Trees
print("[9] Extra Trees Regressor...")
results['Extra Trees'] = evaluate_model(
    ExtraTreesRegressor(n_estimators=100, random_state=42), X_train, X_test, y_train, y_test)

print("\n  ✓ All models trained successfully!")

# ─────────────────────────────────────────────────────────────────────────────
# Task 6: Model Evaluation & Overfitting Check
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 6: MODEL EVALUATION & OVERFITTING CHECK")
print("=" * 60)

# Print metrics
header = f"\n{'Model':<25} {'Tr_RMSE':>8} {'Te_RMSE':>8} {'Tr_R2':>7} {'Te_R2':>7} {'Tr_AdjR2':>9} {'Te_AdjR2':>9} {'Overfit':>8}"
print(header)
print("-" * len(header))
for name, r in results.items():
    print(f"{name:<25} {r['train_rmse']:>8.4f} {r['test_rmse']:>8.4f} "
          f"{r['train_r2']:>7.4f} {r['test_r2']:>7.4f} "
          f"{r['train_adj_r2']:>9.4f} {r['test_adj_r2']:>9.4f} {r['overfitting']:>8}")

# Bar chart comparison
model_names = list(results.keys())
test_r2_scores = [results[m]['test_r2'] for m in model_names]

plt.figure(figsize=(12, 5))
bars = plt.bar(model_names, test_r2_scores, color='steelblue', edgecolor='black')
plt.xticks(rotation=45, ha='right')
plt.ylabel('Test R² Score')
plt.title('Model Comparison: Test R² Score', fontsize=13, fontweight='bold')
plt.ylim(0, 1)
for bar, val in zip(bars, test_r2_scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.3f}', ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig('plots/07_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nSaved: plots/07_model_comparison.png")

# ─────────────────────────────────────────────────────────────────────────────
# Task 7: Hyperparameter Tuning
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 7: HYPERPARAMETER TUNING")
print("=" * 60)

# Identify best model before tuning
best_model_name = max(results, key=lambda m: results[m]['test_r2'])
print(f"\n  Best model before tuning: {best_model_name} (Test R² = {results[best_model_name]['test_r2']:.4f})")

# Tune Gradient Boosting & Random Forest (top 2 likely)
print("\n[Tuning Gradient Boosting with GridSearchCV]")
gb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 4, 5],
    'learning_rate': [0.05, 0.1],
    'min_samples_split': [2, 5]
}
gb_grid = GridSearchCV(GradientBoostingRegressor(random_state=42), gb_params,
                       cv=5, scoring='r2', n_jobs=-1, verbose=0)
gb_grid.fit(X_train, y_train)
print(f"  Best params: {gb_grid.best_params_}")
print(f"  Best CV R²: {gb_grid.best_score_:.4f}")

gb_tuned_result = evaluate_model(gb_grid.best_estimator_, X_train, X_test, y_train, y_test)
results['GB Tuned'] = gb_tuned_result
print(f"  Test R² after tuning: {gb_tuned_result['test_r2']:.4f}")

print("\n[Tuning Random Forest with GridSearchCV]")
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'max_features': ['sqrt', 'log2']
}
rf_grid = GridSearchCV(RandomForestRegressor(random_state=42), rf_params,
                       cv=5, scoring='r2', n_jobs=-1, verbose=0)
rf_grid.fit(X_train, y_train)
print(f"  Best params: {rf_grid.best_params_}")
print(f"  Best CV R²: {rf_grid.best_score_:.4f}")

rf_tuned_result = evaluate_model(rf_grid.best_estimator_, X_train, X_test, y_train, y_test)
results['RF Tuned'] = rf_tuned_result
print(f"  Test R² after tuning: {rf_tuned_result['test_r2']:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Task 8: Model Comparison Table
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 8: MODEL COMPARISON TABLE")
print("=" * 60)

comparison_data = []
for name, r in results.items():
    comparison_data.append({
        'Model': name,
        'Train RMSE': round(r['train_rmse'], 4),
        'Test RMSE': round(r['test_rmse'], 4),
        'Train R²': round(r['train_r2'], 4),
        'Test R²': round(r['test_r2'], 4),
        'Overfitting': r['overfitting']
    })

comparison_df = pd.DataFrame(comparison_data).sort_values('Test R²', ascending=False)
print("\n" + comparison_df.to_string(index=False))

# Save comparison table
comparison_df.to_csv('model_comparison.csv', index=False)
print("\nSaved: model_comparison.csv")

# ─────────────────────────────────────────────────────────────────────────────
# Save Best Model & Scaler
# ─────────────────────────────────────────────────────────────────────────────
best_final_name = comparison_df.iloc[0]['Model']
print(f"\n[Best Final Model]: {best_final_name}")

# Select the best estimator
if best_final_name == 'GB Tuned':
    best_estimator = gb_grid.best_estimator_
elif best_final_name == 'RF Tuned':
    best_estimator = rf_grid.best_estimator_
else:
    best_estimator = results[best_final_name]['model']

# Save model, scaler and feature columns
with open('best_model.pkl', 'wb') as f:
    pickle.dump(best_estimator, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("Saved: best_model.pkl, scaler.pkl, feature_columns.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# Simple Prediction UI (Console)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SIMPLE PREDICTION UI")
print("=" * 60)

def predict_insurance(age, sex, bmi, children, smoker, region):
    """Predict insurance charges for given inputs."""
    # Load saved artifacts
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feat_cols = pickle.load(f)

    sex_enc    = 1 if sex == 'male' else 0
    smoker_enc = 1 if smoker == 'yes' else 0
    region_enc = {
        'northeast': {'region_northwest': 0, 'region_southeast': 0, 'region_southwest': 0},
        'northwest': {'region_northwest': 1, 'region_southeast': 0, 'region_southwest': 0},
        'southeast': {'region_northwest': 0, 'region_southeast': 1, 'region_southwest': 0},
        'southwest': {'region_northwest': 0, 'region_southeast': 0, 'region_southwest': 1},
    }[region]

    row = {'age': age, 'sex': sex_enc, 'bmi': bmi,
           'children': children, 'smoker': smoker_enc}
    row.update(region_enc)

    inp = pd.DataFrame([row])[feat_cols]
    log_pred = model.predict(inp)[0]
    charge = np.expm1(log_pred)
    return charge

# Demo prediction
demo_pred = predict_insurance(age=35, sex='male', bmi=27.9, children=1,
                               smoker='no', region='northeast')
print(f"\n  Demo prediction (age=35, male, bmi=27.9, 1 child, non-smoker, northeast):")
print(f"  → Predicted Charges: ${demo_pred:,.2f}")
print("\n✅ All tasks completed successfully!")
