"""
generate_data.py
Generates synthetic pricing dataset for the Pricing Recommendation Engine.
"""

import pandas as pd
import numpy as np

def generate_pricing_data(n_samples=1000, random_state=42):
    np.random.seed(random_state)

    # Features
    cost_price = np.random.uniform(50, 500, n_samples)                  # Base cost of product
    competitor_price = cost_price * np.random.uniform(1.1, 2.0, n_samples)  # Competitor pricing
    demand_index = np.random.uniform(0.5, 1.5, n_samples)               # Demand score (0.5 = low, 1.5 = high)
    discount_pct = np.random.uniform(0, 30, n_samples)                  # Discount offered (%)
    volume_sold = np.random.randint(10, 500, n_samples)                 # Units sold
    category = np.random.choice(['Electronics', 'FMCG', 'Apparel', 'Pharma'], n_samples)

    # Encode category
    category_map = {'Electronics': 1.2, 'FMCG': 0.9, 'Apparel': 1.0, 'Pharma': 1.3}
    category_factor = np.array([category_map[c] for c in category])

    # Target: Recommended price (based on cost, demand, competitor price, category)
    recommended_price = (
        cost_price * 1.3 * category_factor
        + (competitor_price * 0.3)
        + (demand_index * 20)
        - (discount_pct * 0.5)
        + np.random.normal(0, 5, n_samples)  # noise
    )

    df = pd.DataFrame({
        'cost_price': cost_price.round(2),
        'competitor_price': competitor_price.round(2),
        'demand_index': demand_index.round(2),
        'discount_pct': discount_pct.round(2),
        'volume_sold': volume_sold,
        'category': category,
        'recommended_price': recommended_price.round(2)
    })

    return df


if __name__ == "__main__":
    df = generate_pricing_data()
    df.to_csv("pricing_data.csv", index=False)
    print(f"✅ Generated {len(df)} records → saved to pricing_data.csv")
    print(df.head())
