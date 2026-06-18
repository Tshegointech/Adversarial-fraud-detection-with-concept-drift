# ============================================================
# SANDSTORM: EDA, XGBoost, and PSI Drift Detection
# Phase 3: Machine Learning in Python
# Author: Tshegofatso Skhumbuzo Shabangu (202436819)
# GitHub: github.com/Tshegointech
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
from urllib.parse import quote_plus
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
import warnings
warnings.filterwarnings('ignore')

# ── Database connection ────────────────────────────────────────
password = quote_plus("your_password")
engine   = create_engine(f'postgresql://postgres:{password}@localhost:5432/sandstorm')

df = pd.read_sql("""
    SELECT
        fs.*,
        fl.is_fraud,
        fl.fraud_generation AS fraud_gen_label,
        t.transaction_type,
        t.channel,
        t.amount_zar,
        t.fraud_generation
    FROM feature_store fs
    JOIN fraud_labels fl ON fl.transaction_id = fs.transaction_id
    JOIN transactions t  ON t.transaction_id  = fs.transaction_id
                        AND t.transaction_datetime = fs.transaction_datetime
""", engine)

# Derive hour of day
df['hour_of_day'] = pd.to_datetime(df['transaction_datetime']).dt.hour

# Impute
df['cust_avg_amount_30d']    = df['cust_avg_amount_30d'].fillna(0)
df['cust_stddev_amount_30d'] = df['cust_stddev_amount_30d'].fillna(0)
df['cust_amount_zscore']     = df['cust_amount_zscore'].fillna(0)
df['amount_vs_merchant_avg'] = df['amount_vs_merchant_avg'].fillna(1)
df['hours_since_sim_swap']   = df['hours_since_sim_swap'].fillna(999)

print(df.shape)
print(df['is_fraud'].value_counts())

# ── EDA ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

fraud_rate = df.groupby('fraud_generation')['is_fraud'].mean() * 100
axes[0,0].bar(['Gen 0\n(Jan-Apr)', 'Gen 1\n(May-Aug)', 'Gen 2\n(Sep-Dec)'],
              fraud_rate.sort_index(), color=['#e74c3c','#e67e22','#f1c40f'])
axes[0,0].set_title('Fraud rate by generation (%)')
axes[0,0].set_ylabel('Fraud %')

for gen, col in zip([0,1,2], ['red','orange','green']):
    data = df[(df['is_fraud']==1) & (df['fraud_generation']==gen)]['cust_amount_zscore']
    axes[0,1].hist(data.clip(0,50), bins=50, alpha=0.5, color=col, label=f'Gen {gen}')
axes[0,1].set_title('Amount z-score (fraud only, clipped at 50)')
axes[0,1].legend()

night = df[df['is_fraud']==1].groupby('fraud_generation')['is_night'].mean() * 100
axes[0,2].bar(['Gen 0','Gen 1','Gen 2'], night.sort_index(), color=['#e74c3c','#e67e22','#f1c40f'])
axes[0,2].set_title('Night transactions % (fraud only)')

foreign = df[df['is_fraud']==1].groupby('fraud_generation')['is_foreign_ip'].mean() * 100
axes[1,0].bar(['Gen 0','Gen 1','Gen 2'], foreign.sort_index(), color=['#e74c3c','#e67e22','#f1c40f'])
axes[1,0].set_title('Foreign IP % (fraud only)')

tx_type = df[df['is_fraud']==1].groupby(['fraud_generation','transaction_type']).size().unstack()
tx_type.plot(kind='bar', ax=axes[1,1], colormap='Set2')
axes[1,1].set_title('Fraud by transaction type per generation')
axes[1,1].tick_params(axis='x', rotation=0)

for gen, col in zip([0,1,2], ['red','orange','green']):
    data = df[(df['is_fraud']==1) & (df['fraud_generation']==gen)]['hour_of_day']
    axes[1,2].hist(data, bins=24, alpha=0.5, color=col, label=f'Gen {gen}')
axes[1,2].set_title('Hour of day (fraud only)')
axes[1,2].legend()

plt.suptitle('SANDSTORM — Adversarial Concept Drift EDA', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('eda_drift.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Feature setup ─────────────────────────────────────────────
features = [
    'cust_tx_count_1h', 'cust_tx_count_6h', 'cust_tx_count_24h',
    'cust_amount_sum_24h', 'cust_avg_amount_30d', 'cust_stddev_amount_30d',
    'cust_amount_zscore', 'cust_unique_merchants_7d', 'cust_new_merchant',
    'is_weekend', 'is_night', 'is_month_end',
    'is_foreign_ip', 'is_sadc_ip',
    'merchant_fraud_rate_30d', 'amount_vs_merchant_avg',
    'is_round_amount', 'had_sim_swap_24h', 'had_sim_swap_72h',
    'hours_since_sim_swap', 'is_stokvel_pattern', 'is_new_device',
    'cust_device_count_30d', 'amount_zar'
]

gen0 = df[df['fraud_generation'] == 0]
gen1 = df[df['fraud_generation'] == 1]
gen2 = df[df['fraud_generation'] == 2]

X_train, X_test0, y_train, y_test0 = train_test_split(
    gen0[features], gen0['is_fraud'], test_size=0.25, stratify=gen0['is_fraud'], random_state=42
)

# ── Model v1: trained on Gen 0 ────────────────────────────────
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model_v1 = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, subsample=0.8,
    colsample_bytree=0.8, random_state=42, eval_metric='aucpr', verbosity=0
)
model_v1.fit(X_train, y_train)

def evaluate(model, X, y, label):
    probs = model.predict_proba(X)[:,1]
    preds = (probs >= 0.5).astype(int)
    roc   = roc_auc_score(y, probs)
    pr    = average_precision_score(y, probs)
    print(f"\n=== {label} ===")
    print(f"ROC-AUC : {roc:.4f}")
    print(f"PR-AUC  : {pr:.4f}")
    print(classification_report(y, preds, target_names=['legit','fraud'], digits=4))

evaluate(model_v1, X_test0,          y_test0,          "Gen 0 test set")
evaluate(model_v1, gen1[features],   gen1['is_fraud'],  "Gen 1 (adapted)")
evaluate(model_v1, gen2[features],   gen2['is_fraud'],  "Gen 2 (sophisticated)")

# ── PSI drift detection ───────────────────────────────────────
def psi(expected, actual, bins=10):
    breakpoints   = np.linspace(0, 100, bins + 1)
    expected_perc = np.histogram(expected, bins=np.percentile(expected, breakpoints))[0] / len(expected)
    actual_perc   = np.histogram(actual,   bins=np.percentile(expected, breakpoints))[0] / len(actual)
    expected_perc = np.where(expected_perc == 0, 0.0001, expected_perc)
    actual_perc   = np.where(actual_perc   == 0, 0.0001, actual_perc)
    return np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))

fraud_gen0 = df[(df['fraud_generation'] == 0) & (df['is_fraud'] == 1)]
fraud_gen1 = df[(df['fraud_generation'] == 1) & (df['is_fraud'] == 1)]
fraud_gen2 = df[(df['fraud_generation'] == 2) & (df['is_fraud'] == 1)]

print(f"\n{'Feature':<30} {'PSI G0 to G1':>14} {'PSI G0 to G2':>14} {'Status':>10}")
print("-" * 70)
for feat in features:
    p1   = psi(fraud_gen0[feat], fraud_gen1[feat])
    p2   = psi(fraud_gen0[feat], fraud_gen2[feat])
    flag = "SEVERE" if p2 > 0.25 else "WARNING" if p2 > 0.10 else "stable"
    print(f"{feat:<30} {p1:>14.4f} {p2:>14.4f} {flag:>10}")

# ── Model v3: drift-aware ─────────────────────────────────────
stable_features = [f for f in features if f not in ['is_night', 'is_foreign_ip', 'amount_zar']]

model_v3 = XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    scale_pos_weight=scale_pos_weight, subsample=0.8,
    colsample_bytree=0.8, random_state=42, eval_metric='aucpr', verbosity=0
)
model_v3.fit(gen0[stable_features], gen0['is_fraud'])
evaluate(model_v3, gen2[stable_features], gen2['is_fraud'], "Gen 2 drift-aware model v3")
