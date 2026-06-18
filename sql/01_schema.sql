-- ============================================================
-- SANDSTORM: Adversarial Fraud Detection with Concept Drift
-- Phase 1: Schema Design
-- Author: Tshegofatso Skhumbuzo Shabangu (202436819)
-- GitHub: github.com/Tshegointech
-- ============================================================

CREATE TABLE banks (
    bank_id            SMALLINT     PRIMARY KEY,
    bank_name          VARCHAR(50)  NOT NULL,
    bank_code          CHAR(6)      NOT NULL UNIQUE,
    bank_type          VARCHAR(10)  NOT NULL,
    market_share_pct   NUMERIC(5,2)
);

CREATE TABLE sa_provinces (
    province_id        SMALLINT     PRIMARY KEY,
    province_name      VARCHAR(50)  NOT NULL,
    province_code      CHAR(3)      NOT NULL UNIQUE,
    population_m       NUMERIC(5,2),
    is_urban_dominant  BOOLEAN      DEFAULT FALSE
);

CREATE TABLE customers (
    customer_id           SERIAL        PRIMARY KEY,
    bank_id               SMALLINT      NOT NULL REFERENCES banks(bank_id),
    province_id           SMALLINT      NOT NULL REFERENCES sa_provinces(province_id),
    age_group             VARCHAR(10)   NOT NULL,
    income_bracket        VARCHAR(10)   NOT NULL,
    account_type          VARCHAR(15)   NOT NULL,
    account_age_days      SMALLINT      NOT NULL,
    monthly_income_zar    NUMERIC(12,2),
    is_sassa_recipient    SMALLINT      DEFAULT 0,
    sa_id_number          VARCHAR(13),
    phone_number          VARCHAR(15),
    fica_status           VARCHAR(10),
    is_stokvel_member     SMALLINT      DEFAULT 0,
    preferred_channel     VARCHAR(20),
    inherent_risk_score   NUMERIC(6,4)
);

CREATE TABLE merchants (
    merchant_id           SERIAL        PRIMARY KEY,
    merchant_name         VARCHAR(100)  NOT NULL,
    category              VARCHAR(25)   NOT NULL,
    province_id           SMALLINT      NOT NULL REFERENCES sa_provinces(province_id),
    is_informal           SMALLINT      DEFAULT 0,
    avg_transaction_zar   NUMERIC(12,2),
    baseline_fraud_rate   NUMERIC(7,5),
    accepts_ussd          SMALLINT      DEFAULT 0,
    accepts_eft           SMALLINT      DEFAULT 0,
    is_high_risk          SMALLINT      DEFAULT 0
);

CREATE TABLE transactions (
    transaction_id          VARCHAR(12)   NOT NULL,
    customer_id             INT           NOT NULL,
    merchant_id             INT           NOT NULL,
    amount_zar              NUMERIC(12,2) NOT NULL,
    transaction_datetime    TIMESTAMP     NOT NULL,
    transaction_type        VARCHAR(10)   NOT NULL,
    channel                 VARCHAR(20)   NOT NULL,
    ip_country              CHAR(3)       NOT NULL,
    device_fingerprint      VARCHAR(12)   NOT NULL,
    fraud_generation        SMALLINT      NOT NULL,
    hour_of_day             SMALLINT      NOT NULL,
    day_of_week             SMALLINT      NOT NULL,
    month                   SMALLINT      NOT NULL,
    is_stokvel_transaction  SMALLINT      DEFAULT 0,
    PRIMARY KEY (transaction_id, transaction_datetime)
) PARTITION BY RANGE (transaction_datetime);

CREATE TABLE transactions_jan PARTITION OF transactions FOR VALUES FROM ('2024-01-01') TO ('2024-02-01');
CREATE TABLE transactions_feb PARTITION OF transactions FOR VALUES FROM ('2024-02-01') TO ('2024-03-01');
CREATE TABLE transactions_mar PARTITION OF transactions FOR VALUES FROM ('2024-03-01') TO ('2024-04-01');
CREATE TABLE transactions_apr PARTITION OF transactions FOR VALUES FROM ('2024-04-01') TO ('2024-05-01');
CREATE TABLE transactions_may PARTITION OF transactions FOR VALUES FROM ('2024-05-01') TO ('2024-06-01');
CREATE TABLE transactions_jun PARTITION OF transactions FOR VALUES FROM ('2024-06-01') TO ('2024-07-01');
CREATE TABLE transactions_jul PARTITION OF transactions FOR VALUES FROM ('2024-07-01') TO ('2024-08-01');
CREATE TABLE transactions_aug PARTITION OF transactions FOR VALUES FROM ('2024-08-01') TO ('2024-09-01');
CREATE TABLE transactions_sep PARTITION OF transactions FOR VALUES FROM ('2024-09-01') TO ('2024-10-01');
CREATE TABLE transactions_oct PARTITION OF transactions FOR VALUES FROM ('2024-10-01') TO ('2024-11-01');
CREATE TABLE transactions_nov PARTITION OF transactions FOR VALUES FROM ('2024-11-01') TO ('2024-12-01');
CREATE TABLE transactions_dec PARTITION OF transactions FOR VALUES FROM ('2024-12-01') TO ('2025-01-01');
CREATE TABLE transactions_2025_jan PARTITION OF transactions FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');

CREATE TABLE fraud_labels (
    transaction_id          VARCHAR(12)  NOT NULL PRIMARY KEY,
    is_fraud                SMALLINT     NOT NULL,
    fraud_type              VARCHAR(25)  NOT NULL,
    fraud_generation        SMALLINT     NOT NULL,
    label_confidence        NUMERIC(5,3),
    investigation_status    VARCHAR(15)  NOT NULL
);

CREATE TABLE sim_swap_events (
    swap_id                         SERIAL        PRIMARY KEY,
    customer_id                     INT           NOT NULL,
    swap_datetime                   TIMESTAMP     NOT NULL,
    network                         VARCHAR(10)   NOT NULL,
    swap_type                       VARCHAR(20)   NOT NULL,
    is_fraudulent                   SMALLINT      NOT NULL,
    hours_before_fraud_tx           NUMERIC(8,2),
    linked_fraud_transaction_id     VARCHAR(12),
    detected_by_bank                SMALLINT      DEFAULT 0,
    fraud_generation                SMALLINT      NOT NULL
);

CREATE TABLE feature_store (
    transaction_id              VARCHAR(12)   NOT NULL PRIMARY KEY,
    transaction_datetime        TIMESTAMP     NOT NULL,
    cust_tx_count_1h            SMALLINT      DEFAULT 0,
    cust_tx_count_6h            SMALLINT      DEFAULT 0,
    cust_tx_count_24h           SMALLINT      DEFAULT 0,
    cust_amount_sum_24h         NUMERIC(14,2) DEFAULT 0,
    cust_avg_amount_30d         NUMERIC(12,2),
    cust_stddev_amount_30d      NUMERIC(12,2),
    cust_amount_zscore          NUMERIC(14,4),
    cust_unique_merchants_7d    SMALLINT      DEFAULT 0,
    cust_new_merchant           SMALLINT      DEFAULT 0,
    is_weekend                  SMALLINT      DEFAULT 0,
    is_night                    SMALLINT      DEFAULT 0,
    is_month_end                SMALLINT      DEFAULT 0,
    is_foreign_ip               SMALLINT      DEFAULT 0,
    is_sadc_ip                  SMALLINT      DEFAULT 0,
    merchant_fraud_rate_30d     NUMERIC(10,5) DEFAULT 0,
    amount_vs_merchant_avg      NUMERIC(12,4),
    is_round_amount             SMALLINT      DEFAULT 0,
    had_sim_swap_24h            SMALLINT      DEFAULT 0,
    had_sim_swap_72h            SMALLINT      DEFAULT 0,
    hours_since_sim_swap        NUMERIC(8,2),
    is_stokvel_pattern          SMALLINT      DEFAULT 0,
    is_new_device               SMALLINT      DEFAULT 0,
    cust_device_count_30d       SMALLINT      DEFAULT 0
);

CREATE TABLE model_scores (
    score_id                SERIAL        PRIMARY KEY,
    transaction_id          VARCHAR(12)   NOT NULL,
    transaction_datetime    TIMESTAMP     NOT NULL,
    model_version           VARCHAR(20)   NOT NULL,
    fraud_score             NUMERIC(6,5)  NOT NULL,
    predicted_fraud         SMALLINT      NOT NULL,
    threshold_used          NUMERIC(4,3)  DEFAULT 0.500,
    scored_at               TIMESTAMP     DEFAULT NOW()
);

CREATE TABLE drift_alerts (
    alert_id            SERIAL        PRIMARY KEY,
    detected_at         TIMESTAMP     NOT NULL DEFAULT NOW(),
    window_start        TIMESTAMP     NOT NULL,
    window_end          TIMESTAMP     NOT NULL,
    drift_method        VARCHAR(10)   NOT NULL,
    drift_metric        NUMERIC(10,6) NOT NULL,
    threshold           NUMERIC(10,6) NOT NULL,
    affected_feature    VARCHAR(60),
    drift_confirmed     SMALLINT      DEFAULT 0,
    triggered_retrain   SMALLINT      DEFAULT 0,
    notes               TEXT
);

-- Indexes
CREATE INDEX idx_tx_customer_dt   ON transactions (customer_id, transaction_datetime);
CREATE INDEX idx_tx_merchant_dt   ON transactions (merchant_id, transaction_datetime);
CREATE INDEX idx_tx_datetime       ON transactions (transaction_datetime);
CREATE INDEX idx_tx_fraud_gen      ON transactions (fraud_generation);
CREATE INDEX idx_fl_is_fraud       ON fraud_labels (is_fraud, fraud_generation);
CREATE INDEX idx_ss_customer_dt    ON sim_swap_events (customer_id, swap_datetime);
CREATE INDEX idx_ss_fraudulent     ON sim_swap_events (is_fraudulent);
CREATE INDEX idx_ms_tx_id          ON model_scores (transaction_id);
CREATE INDEX idx_ms_model_version  ON model_scores (model_version, transaction_datetime);
