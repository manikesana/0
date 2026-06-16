"""
Churn Model - Telco Customer Churn Dataset (IBM/Kaggle)
Dataset: https://www.kaggle.com/blastchar/telco-customer-churn
We generate a faithful synthetic version so the code runs anywhere.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, ConfusionMatrixDisplay
)
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. GENERATE TELCO-LIKE DATASET
# ─────────────────────────────────────────────
def generate_telco_data(n=7043):
    """
    Mirrors the real Telco Churn dataset structure:
    https://www.kaggle.com/blastchar/telco-customer-churn
    ~26.5% churn rate, same columns and distributions.
    """
    tenure       = np.random.exponential(scale=32, size=n).clip(1, 72).astype(int)
    monthly_charges = np.random.normal(65, 30, n).clip(18, 120)
    total_charges   = tenure * monthly_charges * np.random.uniform(0.9, 1.1, n)

    contract   = np.random.choice(["Month-to-month", "One year", "Two year"],
                                   n, p=[0.55, 0.24, 0.21])
    internet   = np.random.choice(["DSL", "Fiber optic", "No"],
                                   n, p=[0.34, 0.44, 0.22])
    payment    = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    senior        = np.random.binomial(1, 0.16, n)
    partner       = np.random.binomial(1, 0.48, n)
    dependents    = np.random.binomial(1, 0.30, n)
    phone_service = np.random.binomial(1, 0.90, n)
    paperless     = np.random.binomial(1, 0.59, n)

    # Churn probability driven by real-world patterns
    churn_prob = (
        0.05
        + 0.35 * (contract == "Month-to-month")
        + 0.15 * (internet == "Fiber optic")
        + 0.10 * (payment == "Electronic check")
        - 0.005 * tenure
        + 0.003 * monthly_charges
        - 0.05 * (contract == "Two year")
        + 0.05 * senior
    ).clip(0.02, 0.95)

    churn = np.random.binomial(1, churn_prob, n)

    df = pd.DataFrame({
        "tenure":           tenure,
        "MonthlyCharges":   monthly_charges.round(2),
        "TotalCharges":     total_charges.round(2),
        "Contract":         contract,
        "InternetService":  internet,
        "PaymentMethod":    payment,
        "SeniorCitizen":    senior,
        "Partner":          partner,
        "Dependents":       dependents,
        "PhoneService":     phone_service,
        "PaperlessBilling": paperless,
        "Churn":            churn,
    })
    return df

df = generate_telco_data()
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(df.head())
print(f"\nShape: {df.shape}")
print(f"\nChurn rate: {df['Churn'].mean():.1%}  ({df['Churn'].sum()} churners)")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nColumn types:\n{df.dtypes}")


# ─────────────────────────────────────────────
# 2. EDA — EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("EDA - KEY STATISTICS")
print("=" * 60)

# Churn by contract type
print("\nChurn rate by Contract type:")
print(df.groupby("Contract")["Churn"].agg(["mean", "count"]).rename(
    columns={"mean": "churn_rate", "count": "customers"}
).round(3))

# Churn by internet service
print("\nChurn rate by Internet Service:")
print(df.groupby("InternetService")["Churn"].agg(["mean", "count"]).rename(
    columns={"mean": "churn_rate", "count": "customers"}
).round(3))

# Numeric stats split by churn
print("\nNumeric features by Churn:")
print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2))

# ── EDA Plots ──
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Telco Churn — Exploratory Data Analysis", fontsize=14, fontweight="bold")

# (a) Churn distribution
axes[0, 0].bar(["Retained", "Churned"],
               df["Churn"].value_counts().sort_index(),
               color=["steelblue", "tomato"])
axes[0, 0].set_title("Churn Distribution")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate(df["Churn"].value_counts().sort_index()):
    axes[0, 0].text(i, v + 30, str(v), ha="center")

# (b) Tenure distribution by churn
axes[0, 1].hist(df[df["Churn"] == 0]["tenure"], bins=30, alpha=0.7,
                color="steelblue", label="Retained")
axes[0, 1].hist(df[df["Churn"] == 1]["tenure"], bins=30, alpha=0.7,
                color="tomato", label="Churned")
axes[0, 1].set_title("Tenure Distribution by Churn")
axes[0, 1].set_xlabel("Months")
axes[0, 1].legend()

# (c) Monthly charges by churn
axes[0, 2].hist(df[df["Churn"] == 0]["MonthlyCharges"], bins=30, alpha=0.7,
                color="steelblue", label="Retained")
axes[0, 2].hist(df[df["Churn"] == 1]["MonthlyCharges"], bins=30, alpha=0.7,
                color="tomato", label="Churned")
axes[0, 2].set_title("Monthly Charges by Churn")
axes[0, 2].set_xlabel("USD")
axes[0, 2].legend()

# (d) Churn rate by contract
churn_contract = df.groupby("Contract")["Churn"].mean()
axes[1, 0].bar(churn_contract.index, churn_contract.values, color=["tomato", "orange", "steelblue"])
axes[1, 0].set_title("Churn Rate by Contract Type")
axes[1, 0].set_ylabel("Churn Rate")
for i, v in enumerate(churn_contract.values):
    axes[1, 0].text(i, v + 0.005, f"{v:.1%}", ha="center")

# (e) Churn rate by internet service
churn_internet = df.groupby("InternetService")["Churn"].mean()
axes[1, 1].bar(churn_internet.index, churn_internet.values,
               color=["steelblue", "tomato", "orange"])
axes[1, 1].set_title("Churn Rate by Internet Service")
axes[1, 1].set_ylabel("Churn Rate")
for i, v in enumerate(churn_internet.values):
    axes[1, 1].text(i, v + 0.005, f"{v:.1%}", ha="center")

# (f) Correlation heatmap (numeric only)
corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
             "Partner", "Dependents", "PaperlessBilling", "Churn"]
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1, 2], linewidths=0.5)
axes[1, 2].set_title("Correlation Matrix")

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=120, bbox_inches="tight")
print("\nEDA plots saved → eda_plots.png")


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

df_feat = df.copy()

# A) Derived features
df_feat["avg_monthly_spend"]    = df_feat["TotalCharges"] / df_feat["tenure"]
df_feat["is_new_customer"]      = (df_feat["tenure"] <= 6).astype(int)
df_feat["is_long_term"]         = (df_feat["tenure"] >= 48).astype(int)
df_feat["charge_per_service"]   = df_feat["MonthlyCharges"] / (
    df_feat["PhoneService"] + (df_feat["InternetService"] != "No").astype(int) + 1
)
df_feat["no_internet"]          = (df_feat["InternetService"] == "No").astype(int)

# B) Encode categoricals
le = LabelEncoder()
cat_cols = ["Contract", "InternetService", "PaymentMethod"]
for col in cat_cols:
    df_feat[col + "_enc"] = le.fit_transform(df_feat[col])
    print(f"  {col}: {dict(enumerate(le.classes_))}")

# C) One-hot encode (alternative — use for logistic regression)
df_ohe = pd.get_dummies(df_feat, columns=cat_cols, drop_first=True)

# D) Final feature set
feature_cols = [
    "tenure", "MonthlyCharges", "TotalCharges",
    "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "PaperlessBilling",
    "avg_monthly_spend", "is_new_customer", "is_long_term",
    "charge_per_service", "no_internet",
    "Contract_enc", "InternetService_enc", "PaymentMethod_enc",
]

X = df_feat[feature_cols]
y = df_feat["Churn"]

print(f"\nFinal features ({len(feature_cols)}): {feature_cols}")
print(f"Target distribution: {y.value_counts().to_dict()}")

# Train/test split — stratified to preserve churn ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
print(f"Train churn rate: {y_train.mean():.1%} | Test churn rate: {y_test.mean():.1%}")

# Scale for logistic regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

# Class weight to handle imbalance
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Class imbalance ratio (scale_pos_weight): {scale_pos_weight:.2f}")

# ── Model 1: Logistic Regression (baseline) ──
lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)

# ── Model 2: Random Forest ──
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# ── Model 3: XGBoost ──
xgb_model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    use_label_encoder=False,
    eval_metric="logloss",
    random_state=42,
    verbosity=0,
)
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False,
)

print("\nAll 3 models trained successfully.")


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("EVALUATION")
print("=" * 60)

models = {
    "Logistic Regression": (lr, X_test_sc),
    "Random Forest":       (rf, X_test),
    "XGBoost":             (xgb_model, X_test),
}

results = {}
for name, (model, X_eval) in models.items():
    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= 0.4).astype(int)   # threshold = 0.4 (favor recall)
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    results[name] = {"model": model, "X_eval": X_eval,
                     "y_prob": y_prob, "y_pred": y_pred,
                     "AUC-ROC": auc, "AUC-PR": ap}
    print(f"\n── {name} ──")
    print(f"  AUC-ROC : {auc:.4f}")
    print(f"  AUC-PR  : {ap:.4f}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Retained", "Churned"]))

# Cross-validation on XGBoost
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(xgb_model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
print(f"XGBoost 5-fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# ─────────────────────────────────────────────
# 6. EVALUATION PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Model Evaluation", fontsize=14, fontweight="bold")

colors = {"Logistic Regression": "steelblue",
          "Random Forest": "darkorange",
          "XGBoost": "tomato"}

# (a) ROC Curves
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
    axes[0].plot(fpr, tpr, label=f"{name} (AUC={r['AUC-ROC']:.3f})",
                 color=colors[name], lw=2)
axes[0].plot([0, 1], [0, 1], "k--", lw=1)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend()

# (b) Precision-Recall Curves
for name, r in results.items():
    prec, rec, _ = precision_recall_curve(y_test, r["y_prob"])
    axes[1].plot(rec, prec, label=f"{name} (AP={r['AUC-PR']:.3f})",
                 color=colors[name], lw=2)
baseline = y_test.mean()
axes[1].axhline(baseline, linestyle="--", color="gray",
                label=f"Random ({baseline:.2f})")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves")
axes[1].legend()

# (c) XGBoost Confusion Matrix
xgb_pred = results["XGBoost"]["y_pred"]
cm = confusion_matrix(y_test, xgb_pred)
ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"]).plot(
    ax=axes[2], colorbar=False, cmap="Blues"
)
axes[2].set_title("XGBoost Confusion Matrix (threshold=0.4)")

plt.tight_layout()
plt.savefig("evaluation_plots.png", dpi=120, bbox_inches="tight")
print("\nEvaluation plots saved → evaluation_plots.png")


# ─────────────────────────────────────────────
# 7. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE (XGBoost)")
print("=" * 60)

importances = pd.Series(
    xgb_model.feature_importances_, index=feature_cols
).sort_values(ascending=False)

print(importances.round(4).to_string())

fig, ax = plt.subplots(figsize=(10, 6))
importances.sort_values().plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("XGBoost — Feature Importances", fontsize=13)
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120, bbox_inches="tight")
print("\nFeature importance plot saved → feature_importance.png")


# ─────────────────────────────────────────────
# 8. BUSINESS SEGMENTATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("BUSINESS ACTION — RISK SEGMENTATION")
print("=" * 60)

xgb_probs = results["XGBoost"]["y_prob"]
test_df = X_test.copy()
test_df["churn_probability"] = xgb_probs
test_df["actual_churn"]      = y_test.values
test_df["risk_segment"] = pd.cut(
    xgb_probs,
    bins=[0, 0.3, 0.6, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

segment_summary = test_df.groupby("risk_segment").agg(
    customers=("churn_probability", "count"),
    actual_churn_rate=("actual_churn", "mean"),
    avg_monthly_charges=("MonthlyCharges", "mean"),
    avg_tenure=("tenure", "mean"),
).round(3)

print(segment_summary.to_string())
print("""
Recommended Actions:
  High Risk   (prob > 0.60) → Proactive retention call + discount offer
  Medium Risk (0.30–0.60)   → Personalized email campaign + loyalty reward
  Low Risk    (prob < 0.30) → Standard engagement, no intervention needed
""")


# ─────────────────────────────────────────────
# 9. THRESHOLD ANALYSIS
# ─────────────────────────────────────────────
print("=" * 60)
print("THRESHOLD ANALYSIS — Precision vs Recall tradeoff")
print("=" * 60)

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]
print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Flagged%':>10}")
for t in thresholds:
    pred = (xgb_probs >= t).astype(int)
    from sklearn.metrics import precision_score, recall_score, f1_score
    p = precision_score(y_test, pred, zero_division=0)
    r = recall_score(y_test, pred, zero_division=0)
    f = f1_score(y_test, pred, zero_division=0)
    flagged = pred.mean()
    print(f"{t:>10.1f} {p:>10.3f} {r:>10.3f} {f:>10.3f} {flagged:>10.1%}")

print("\nDone! Files generated:")
print("  eda_plots.png, evaluation_plots.png, feature_importance.png")
