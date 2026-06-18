# Adversarial Fraud Detection with Concept Drift

**Project 4 of 20 — SA Banking Fraud Detection Series**

**Author:** Tshegofatso Skhumbuzo Shabangu (202436819)
**Institution:** Sol Plaatje University, Kimberley, South Africa
**GitHub:** [github.com/Tshegointech](https://github.com/Tshegointech)

---

## Overview

SANDSTORM is an end-to-end adversarial fraud detection pipeline built on South African banking data. The project simulates concept drift across three generations of attack patterns spanning a synthetic 12-month transaction period of 2,000,000 records, demonstrating how a high-performing fraud model collapses when fraudsters adapt their behaviour.

---

## Key Results

| Model | ROC-AUC | PR-AUC | Fraud Recall |
|-------|---------|--------|--------------|
| v1 tested on Gen 0 (trained distribution) | 0.9996 | 0.9759 | 99.95% |
| v1 tested on Gen 1 (adapted fraudsters) | 0.8363 | 0.1999 | 10.37% |
| v1 tested on Gen 2 (sophisticated) | 0.5905 | 0.0227 | 0.00% |
| v2 tested on Gen 2 (retrained Gen 0 + Gen 1) | 0.5871 | 0.0237 | 13.46% |
| v3 tested on Gen 2 (drifted features removed) | 0.6107 | 0.0300 | 29.62% |

---

## Tech Stack

- **PostgreSQL 16** — Schema design, partitioned tables, window function feature engineering
- **R 4.6** — Wilcoxon rank sum tests, Pearson chi-square tests, statistical drift analysis
- **Python / Jupyter** — EDA, XGBoost training, Population Stability Index drift detection

---

## Fraud Generations

| Generation | Period | Fraud Rate | Behaviour |
|-----------|--------|-----------|-----------|
| 0 | Jan to Apr | 2.5% | Large amounts (3 to 9x normal), 00:00 to 04:00, foreign IPs |
| 1 | May to Aug | 2.0% | Reduced amounts, partial time normalisation, local VPN IPs |
| 2 | Sep to Dec | 1.8% | Near-invisible amounts, business hours, all domestic IPs |

---

## SA-Specific Features

- SIM swap events (Vodacom, MTN, Cell C, Telkom)
- USSD banking channel
- SASSA grant recipients
- Stokvel transaction patterns
- SADC cross-border IP corridors (ZWE, MOZ, ZMB, BWA, NAM)

---

## Project Structure

```
adversarial-fraud-detection/
├── sql/
│   ├── 01_schema.sql           PostgreSQL schema and partitions
│   └── 02_feature_engineering.sql   Window function feature store
├── r/
│   └── statistical_analysis.R  Wilcoxon and chi-square tests
├── jupyter/
│   └── sandstorm_pipeline.py   EDA, XGBoost, PSI drift detection
├── report/
│   └── sandstorm_report.pdf    Full academic report (16 pages)
└── README.md
```

---

## How to Run

### 1. Generate the dataset

Run `generate_sandstorm.py` to produce the 7 CSV files (2M transactions).

### 2. Load into PostgreSQL

```bash
sudo -u postgres psql -d sandstorm -f sql/01_schema.sql
```

Then use `\copy` to load each CSV from `/tmp/`.

### 3. Engineer features

```bash
sudo -u postgres psql -d sandstorm -f sql/02_feature_engineering.sql
```

### 4. Run statistical analysis

Open RStudio and run `r/statistical_analysis.R`.

### 5. Train models and detect drift

Open Jupyter and run `jupyter/sandstorm_pipeline.py`.

---

## Statistical Findings

All three fraud generations are statistically distinguishable (p < 2.2e-16):

| Test | Feature | Result |
|------|---------|--------|
| Wilcoxon rank sum | Amount z-score | p < 2.2e-16 |
| Chi-square | Night transactions | p < 2.2e-16, X2 = 25,165 |
| Chi-square | Foreign IP | p < 2.2e-16, X2 = 23,091 |
| Wilcoxon rank sum | SIM swap timing | p = 0.33 (not significant) |

PSI analysis on the fraud population identified three severely drifted features (PSI > 0.25): `is_night` (PSI = 1.93), `is_foreign_ip` (PSI = 1.86), and `amount_zar` (PSI = 0.84).
