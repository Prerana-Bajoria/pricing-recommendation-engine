# 💰 Pricing Recommendation Engine

A machine learning project that predicts the optimal recommended price for a product based on key pricing inputs such as cost, competitor pricing, demand, discounts, and volume.

---

## 🔍 Problem Statement

Pricing decisions in enterprise and retail businesses are complex — influenced by cost structures, competitor positioning, demand signals, and discount strategies. This project builds a data-driven pricing recommendation engine using ML models to suggest optimal prices.

---

## 📊 Features Used

| Feature | Description |
|---|---|
| `cost_price` | Base cost of the product |
| `competitor_price` | Price offered by competitors |
| `demand_index` | Demand score (0.5 = low, 1.5 = high) |
| `discount_pct` | Discount percentage offered |
| `volume_sold` | Number of units sold |
| `category` | Product category (Electronics, FMCG, Apparel, Pharma) |

**Target Variable:** `recommended_price` — the optimal price to maximize revenue

---

## 🤖 Models

- **Linear Regression** — baseline model for interpretability
- **Random Forest Regressor** — ensemble model for improved accuracy

---

## 📁 Project Structure

```
pricing-recommendation-engine/
│
├── generate_data.py       # Synthetic dataset generator
├── main.py                # Main ML pipeline (train, evaluate, predict)
├── requirements.txt       # Dependencies
└── README.md              # Project documentation
```

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/your-username/pricing-recommendation-engine.git
cd pricing-recommendation-engine
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the engine**
```bash
python main.py
```

---

## 📈 Output

- Model evaluation metrics: MAE, RMSE, R²
- `feature_importance.png` — which features drive pricing the most
- `predictions.png` — Actual vs Predicted price plots for both models
- Custom prediction for a sample product input

---

## 💡 Sample Output

```
🚀 Pricing Recommendation Engine

✅ Loaded 1000 records

📈 Linear Regression
  MAE   : 6.23
  RMSE  : 7.81
  R²    : 0.9912

🌲 Random Forest Regressor
  MAE   : 3.47
  RMSE  : 4.52
  R²    : 0.9971

🎯 Custom Price Prediction (Random Forest)
  Cost Price       : ₹200
  Competitor Price : ₹350
  Demand Index     : 1.2
  Discount         : 10%
  Volume Sold      : 150
  Category         : Electronics

  ✅ Recommended Price → ₹318.45
```

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib

---

## 👩‍💻 Author

**Prerana Bajoria**  
Associate Application Engineer II | o9 Solutions  
[LinkedIn](https://linkedin.com/in/prerana-bajoria) | [GitHub](https://github.com/your-username)
