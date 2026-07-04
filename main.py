"""
main.py
Pricing Recommendation Engine
Predicts the optimal recommended price using Linear Regression and Random Forest.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

from generate_data import generate_pricing_data


# ─── 1. LOAD OR GENERATE DATA ───────────────────────────────────────────────

def load_data():
    if os.path.exists("pricing_data.csv"):
        print("📂 Loading existing pricing_data.csv...")
        df = pd.read_csv("pricing_data.csv")
    else:
        print("⚙️  Generating synthetic pricing data...")
        df = generate_pricing_data()
        df.to_csv("pricing_data.csv", index=False)
    print(f"✅ Loaded {len(df)} records\n")
    return df


# ─── 2. PREPROCESS ──────────────────────────────────────────────────────────

def preprocess(df):
    df = df.copy()
    le = LabelEncoder()
    df['category_encoded'] = le.fit_transform(df['category'])

    feature_cols = ['cost_price', 'competitor_price', 'demand_index',
                    'discount_pct', 'volume_sold', 'category_encoded']
    target_col = 'recommended_price'

    X = df[feature_cols]
    y = df[target_col]

    return X, y, feature_cols


# ─── 3. TRAIN & EVALUATE ────────────────────────────────────────────────────

def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2   = r2_score(y_test, preds)
    print(f"  {'MAE':<6}: {mae:.2f}")
    print(f"  {'RMSE':<6}: {rmse:.2f}")
    print(f"  {'R²':<6}: {r2:.4f}")
    return preds


def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Linear Regression
    print("─" * 40)
    print("📈 Linear Regression")
    print("─" * 40)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = evaluate("LR", lr, X_test, y_test)

    # Random Forest
    print("\n─" * 40)
    print("🌲 Random Forest Regressor")
    print("─" * 40)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = evaluate("RF", rf, X_test, y_test)

    return lr, rf, X_test, y_test, lr_preds, rf_preds


# ─── 4. FEATURE IMPORTANCE ──────────────────────────────────────────────────

def plot_feature_importance(rf, feature_cols):
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_cols[i] for i in indices]

    plt.figure(figsize=(8, 5))
    plt.bar(range(len(feature_cols)), importances[indices], color='steelblue')
    plt.xticks(range(len(feature_cols)), sorted_features, rotation=30, ha='right')
    plt.title("Feature Importance — Random Forest")
    plt.ylabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("\n📊 Feature importance plot saved → feature_importance.png")

    print("\n🔍 Feature Importances:")
    for i in indices:
        print(f"  {feature_cols[i]:<25}: {importances[i]:.4f}")


# ─── 5. PREDICTION PLOT ─────────────────────────────────────────────────────

def plot_predictions(y_test, lr_preds, rf_preds):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, preds, title in zip(
        axes,
        [lr_preds, rf_preds],
        ["Linear Regression", "Random Forest"]
    ):
        ax.scatter(y_test, preds, alpha=0.4, color='steelblue', edgecolors='none')
        min_val = min(y_test.min(), preds.min())
        max_val = max(y_test.max(), preds.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        ax.set_xlabel("Actual Price")
        ax.set_ylabel("Predicted Price")
        ax.set_title(f"{title}: Actual vs Predicted")

    plt.tight_layout()
    plt.savefig("predictions.png", dpi=150)
    plt.close()
    print("📊 Prediction plot saved → predictions.png")


# ─── 6. PREDICT CUSTOM INPUT ────────────────────────────────────────────────

def predict_custom(rf):
    print("\n" + "─" * 40)
    print("🎯 Custom Price Prediction (Random Forest)")
    print("─" * 40)

    category_map = {'Electronics': 0, 'FMCG': 1, 'Apparel': 2, 'Pharma': 3}

    sample = {
        'cost_price': 200,
        'competitor_price': 350,
        'demand_index': 1.2,
        'discount_pct': 10,
        'volume_sold': 150,
        'category_encoded': category_map['Electronics']
    }

    input_df = pd.DataFrame([sample])
    predicted_price = rf.predict(input_df)[0]

    print(f"  Cost Price       : ₹{sample['cost_price']}")
    print(f"  Competitor Price : ₹{sample['competitor_price']}")
    print(f"  Demand Index     : {sample['demand_index']}")
    print(f"  Discount         : {sample['discount_pct']}%")
    print(f"  Volume Sold      : {sample['volume_sold']}")
    print(f"  Category         : Electronics")
    print(f"\n  ✅ Recommended Price → ₹{predicted_price:.2f}")


# ─── MAIN ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Pricing Recommendation Engine\n")

    df = load_data()
    X, y, feature_cols = preprocess(df)
    lr, rf, X_test, y_test, lr_preds, rf_preds = train_models(X, y)
    plot_feature_importance(rf, feature_cols)
    plot_predictions(y_test, lr_preds, rf_preds)
    predict_custom(rf)

    print("\n✅ Done! Check feature_importance.png and predictions.png\n")
