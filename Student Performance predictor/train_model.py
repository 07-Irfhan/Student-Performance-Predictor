"""
======================================================
  Student Performance Predictor — Model Training
  Dataset: UCI Student Performance (student-mat.csv)
======================================================
Run this script first to train and save all models.
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')           # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, confusion_matrix, classification_report
)

# ─────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────
print("=" * 55)
print("  STUDENT PERFORMANCE PREDICTOR — TRAINING PIPELINE")
print("=" * 55)

# The CSV uses semicolons as separators
df = pd.read_csv('studentmat.csv', sep=';')
print(f"\n✔ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}\n")

# ─────────────────────────────────────────────────
# 2. EXPLORE & PREPROCESS
# ─────────────────────────────────────────────────
print("── 2. Data Preprocessing ──────────────────────────")

# 2a. Check missing values
missing = df.isnull().sum().sum()
print(f"  Missing values: {missing}  (dataset is already clean ✔)")

# 2b. Encode binary yes/no columns → 1/0
binary_cols = ['schoolsup', 'famsup', 'paid', 'activities',
               'nursery', 'higher', 'internet', 'romantic']
for col in binary_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# 2c. Encode remaining categorical columns with LabelEncoder
cat_cols = ['school', 'sex', 'address', 'famsize', 'Pstatus',
            'Mjob', 'Fjob', 'reason', 'guardian']
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

print(f"  Encoded {len(binary_cols)} binary columns and {len(cat_cols)} categorical columns.")

# 2d. Feature Selection — drop G1/G2 for a 'cold' model,
#     but keep them as they are the strongest predictors in practice.
#     We'll offer both modes; here we keep all features.
TARGET = 'G3'
FEATURES = [c for c in df.columns if c != TARGET]

X = df[FEATURES]
y = df[TARGET]

# 2e. Scale features (important for Linear / Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=FEATURES)

print(f"  Features used ({len(FEATURES)}): {FEATURES}")

# ─────────────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"\n  Train size: {len(X_train)} | Test size: {len(X_test)}")

# ─────────────────────────────────────────────────
# 4. REGRESSION MODELS  (predicting G3 as a number)
# ─────────────────────────────────────────────────
print("\n── 4. Regression Models ────────────────────────────")

models = {
    "Linear Regression":       LinearRegression(),
    "Decision Tree Regressor": DecisionTreeRegressor(random_state=42, max_depth=6),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42),
}

results = {}
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    r2   = r2_score(y_test, preds)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    results[name] = {'R² Score': round(r2, 4),
                     'MAE':      round(mae, 4),
                     'RMSE':     round(rmse, 4)}
    trained_models[name] = model

    print(f"\n  [{name}]")
    print(f"    R² Score : {r2:.4f}")
    print(f"    MAE      : {mae:.4f}")
    print(f"    RMSE     : {rmse:.4f}")

# Pick best regression model (highest R²)
best_reg_name = max(results, key=lambda k: results[k]['R² Score'])
best_reg_model = trained_models[best_reg_name]
print(f"\n  ★ Best Regression Model: {best_reg_name}  "
      f"(R² = {results[best_reg_name]['R² Score']})")

# ─────────────────────────────────────────────────
# 5. CLASSIFICATION TASK  (Pass / Fail)
# ─────────────────────────────────────────────────
print("\n── 5. Classification (Pass / Fail) ─────────────────")

# Convert G3 to binary: Pass (1) if G3 >= 10, else Fail (0)
y_class = (y >= 10).astype(int)

X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_scaled, y_class, test_size=0.2, random_state=42
)

# Logistic Regression classifier
clf_lr = LogisticRegression(max_iter=1000, random_state=42)
clf_lr.fit(X_tr_c, y_tr_c)
preds_lr = clf_lr.predict(X_te_c)

# Decision Tree classifier
clf_dt = DecisionTreeClassifier(random_state=42, max_depth=6)
clf_dt.fit(X_tr_c, y_tr_c)
preds_dt = clf_dt.predict(X_te_c)

for clf_name, clf_preds in [("Logistic Regression", preds_lr),
                             ("Decision Tree Classifier", preds_dt)]:
    acc = accuracy_score(y_te_c, clf_preds)
    cm  = confusion_matrix(y_te_c, clf_preds)
    print(f"\n  [{clf_name}]")
    print(f"    Accuracy        : {acc:.4f}")
    print(f"    Confusion Matrix:\n{cm}")
    print(classification_report(y_te_c, clf_preds,
                                target_names=['Fail', 'Pass'], zero_division=0))

# Best classifier = Logistic Regression (typically more stable on this dataset)
best_clf = clf_lr

# ─────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────
print("\n── 6. Saving Visualisations ────────────────────────")
os.makedirs('plots', exist_ok=True)

# --- 6a. Correlation Heatmap ---
plt.figure(figsize=(14, 10))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', cmap='coolwarm',
            linewidths=0.5, square=False, annot_kws={"size": 7})
plt.title('Feature Correlation Heatmap', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/correlation_heatmap.png', dpi=150)
plt.close()
print("  ✔ plots/correlation_heatmap.png")

# --- 6b. Study Time vs Final Grade ---
plt.figure(figsize=(8, 5))
studytime_map = {1: '< 2 hrs', 2: '2–5 hrs', 3: '5–10 hrs', 4: '> 10 hrs'}
df_vis = df.copy()
df_vis['studytime_label'] = df['studytime'].map(studytime_map)
order = ['< 2 hrs', '2–5 hrs', '5–10 hrs', '> 10 hrs']
sns.boxplot(data=df_vis, x='studytime_label', y='G3',
            order=order, palette='Blues')
plt.title('Study Time vs Final Grade (G3)', fontsize=13, fontweight='bold')
plt.xlabel('Weekly Study Time')
plt.ylabel('Final Grade (G3)')
plt.tight_layout()
plt.savefig('plots/studytime_vs_grade.png', dpi=150)
plt.close()
print("  ✔ plots/studytime_vs_grade.png")

# --- 6c. Feature Importance (Random Forest) ---
rf_model = trained_models["Random Forest Regressor"]
importances = pd.Series(rf_model.feature_importances_, index=FEATURES)
importances = importances.sort_values(ascending=True).tail(15)

plt.figure(figsize=(8, 6))
importances.plot(kind='barh', color='steelblue')
plt.title('Top 15 Feature Importances (Random Forest)', fontsize=13, fontweight='bold')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('plots/feature_importance.png', dpi=150)
plt.close()
print("  ✔ plots/feature_importance.png")

# --- 6d. Model Comparison Bar Chart ---
metrics_df = pd.DataFrame(results).T
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
colors = ['#4C9BE8', '#E87B4C', '#4CE87B']
for i, metric in enumerate(['R² Score', 'MAE', 'RMSE']):
    axes[i].bar(metrics_df.index, metrics_df[metric], color=colors)
    axes[i].set_title(metric, fontweight='bold')
    axes[i].set_xticklabels(metrics_df.index, rotation=15, ha='right', fontsize=8)
    axes[i].set_ylim(0)
plt.suptitle('Model Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/model_comparison.png', dpi=150)
plt.close()
print("  ✔ plots/model_comparison.png")

# ─────────────────────────────────────────────────
# 7. SAVE MODELS & ARTIFACTS
# ─────────────────────────────────────────────────
print("\n── 7. Saving Models ────────────────────────────────")
os.makedirs('models', exist_ok=True)

# Save best regression model
with open('models/best_regressor.pkl', 'wb') as f:
    pickle.dump(best_reg_model, f)
print(f"  ✔ models/best_regressor.pkl  [{best_reg_name}]")

# Save best classifier
with open('models/classifier.pkl', 'wb') as f:
    pickle.dump(best_clf, f)
print("  ✔ models/classifier.pkl  [Logistic Regression]")

# Save scaler (must use the same scaler at inference time)
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("  ✔ models/scaler.pkl")

# Save feature list so the app knows the exact column order
with open('models/features.pkl', 'wb') as f:
    pickle.dump(FEATURES, f)
print("  ✔ models/features.pkl")

# Save feature importances for display in app
with open('models/feature_importances.pkl', 'wb') as f:
    fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    pickle.dump(fi, f)
print("  ✔ models/feature_importances.pkl")

# ─────────────────────────────────────────────────
# 8. SUMMARY
# ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  TRAINING COMPLETE — Summary")
print("=" * 55)
print(f"\n  Best Regression Model : {best_reg_name}")
print(f"  R² Score              : {results[best_reg_name]['R² Score']}")
print(f"  MAE                   : {results[best_reg_name]['MAE']}")
print(f"  RMSE                  : {results[best_reg_name]['RMSE']}")
print(f"\n  Classifier Accuracy   : {accuracy_score(y_te_c, preds_lr):.4f}")
print("\n  Saved: models/  and  plots/")
print("\n  ➜ Next step: streamlit run app.py\n")
