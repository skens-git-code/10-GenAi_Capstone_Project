"""
RetainIQ — E-Commerce Customer Churn Dataset Generator
Generates a synthetic dataset of 8,000 e-commerce customers
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 8000

# Demographics
age = np.random.randint(18, 70, n)
gender = np.random.choice(['Male', 'Female', 'Other'], n, p=[0.48, 0.48, 0.04])
country = np.random.choice(['India', 'USA', 'UK', 'Germany', 'Australia'], n, p=[0.35, 0.30, 0.15, 0.10, 0.10])
membership_tier = np.random.choice(['Bronze', 'Silver', 'Gold', 'Platinum'], n, p=[0.40, 0.30, 0.20, 0.10])

# Behavioral features
days_since_last_purchase = np.random.exponential(45, n).clip(1, 365).astype(int)
total_orders = np.random.negative_binomial(5, 0.3, n).clip(1, 150)
average_order_value = np.round(np.random.lognormal(4.0, 0.8, n).clip(10, 2000), 2)
total_spend = np.round(total_orders * average_order_value * np.random.uniform(0.8, 1.2, n), 2)
return_rate = np.round(np.random.beta(1.5, 8, n), 2)
discount_usage_rate = np.round(np.random.beta(3, 5, n), 2)
wishlist_items = np.random.randint(0, 50, n)
cart_abandonment_rate = np.round(np.random.beta(3, 4, n), 2)

# Engagement features  
email_open_rate = np.round(np.random.beta(2, 5, n), 2)
app_sessions_per_month = np.random.negative_binomial(3, 0.4, n).clip(0, 60)
support_tickets = np.random.negative_binomial(1, 0.6, n).clip(0, 20)
reviews_written = np.random.randint(0, 30, n)
referrals_made = np.random.randint(0, 10, n)
payment_failures = np.random.binomial(5, 0.05, n)

# Subscription/plan
subscription_months = np.random.randint(1, 60, n)
preferred_category = np.random.choice(
    ['Electronics', 'Fashion', 'Home & Kitchen', 'Books', 'Sports', 'Beauty', 'Groceries'],
    n, p=[0.20, 0.20, 0.15, 0.10, 0.12, 0.13, 0.10]
)

# Churn label (complex rule-based)
churn_score = (
    0.003 * days_since_last_purchase
    - 0.008 * total_orders
    - 0.0001 * total_spend
    + 0.5 * return_rate
    + 0.3 * cart_abandonment_rate
    - 0.3 * email_open_rate
    - 0.01 * app_sessions_per_month
    + 0.05 * support_tickets
    + 0.03 * payment_failures
    - 0.003 * subscription_months
    - 0.1 * (membership_tier == 'Platinum').astype(int)
    - 0.07 * (membership_tier == 'Gold').astype(int)
    + np.random.normal(0, 0.15, n)
)

churn_prob = 1 / (1 + np.exp(-churn_score))
churn = (churn_prob > 0.5).astype(int)

df = pd.DataFrame({
    'customer_id': [f'EC{str(i).zfill(5)}' for i in range(1, n+1)],
    'age': age,
    'gender': gender,
    'country': country,
    'membership_tier': membership_tier,
    'subscription_months': subscription_months,
    'days_since_last_purchase': days_since_last_purchase,
    'total_orders': total_orders,
    'average_order_value': average_order_value,
    'total_spend': total_spend,
    'return_rate': return_rate,
    'discount_usage_rate': discount_usage_rate,
    'wishlist_items': wishlist_items,
    'cart_abandonment_rate': cart_abandonment_rate,
    'email_open_rate': email_open_rate,
    'app_sessions_per_month': app_sessions_per_month,
    'support_tickets': support_tickets,
    'reviews_written': reviews_written,
    'referrals_made': referrals_made,
    'payment_failures': payment_failures,
    'preferred_category': preferred_category,
    'churn': churn
})

df.to_csv('data/ecommerce_churn.csv', index=False)
print(f"Dataset generated: {n} customers, {churn.sum()} churned ({churn.mean():.1%} rate)")
print(df.head())
