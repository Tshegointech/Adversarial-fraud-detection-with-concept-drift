-- ============================================================
-- SANDSTORM: Feature Engineering
-- Phase 2: Populate feature_store via window functions
-- Author: Tshegofatso Skhumbuzo Shabangu (202436819)
-- ============================================================

INSERT INTO feature_store (
    transaction_id, transaction_datetime,
    cust_tx_count_1h, cust_tx_count_6h, cust_tx_count_24h,
    cust_amount_sum_24h, cust_avg_amount_30d, cust_stddev_amount_30d,
    cust_amount_zscore, cust_unique_merchants_7d, cust_new_merchant,
    is_weekend, is_night, is_month_end,
    is_foreign_ip, is_sadc_ip,
    merchant_fraud_rate_30d, amount_vs_merchant_avg,
    is_round_amount, had_sim_swap_24h, had_sim_swap_72h,
    hours_since_sim_swap, is_stokvel_pattern, is_new_device, cust_device_count_30d
)
SELECT
    t.transaction_id,
    t.transaction_datetime,
    COUNT(*) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '1 hour')   AS cust_tx_count_1h,
    COUNT(*) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '6 hours')  AS cust_tx_count_6h,
    COUNT(*) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '24 hours') AS cust_tx_count_24h,
    COALESCE(SUM(t2.amount_zar) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '24 hours'), 0),
    AVG(t2.amount_zar),
    STDDEV(t2.amount_zar),
    ROUND((t.amount_zar - AVG(t2.amount_zar)) / NULLIF(STDDEV(t2.amount_zar), 0), 4),
    COUNT(DISTINCT t2.merchant_id) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '7 days'),
    CASE WHEN COUNT(t2.transaction_id) FILTER (WHERE t2.merchant_id = t.merchant_id) = 0 THEN 1 ELSE 0 END,
    CASE WHEN EXTRACT(DOW FROM t.transaction_datetime) IN (0,6) THEN 1 ELSE 0 END,
    CASE WHEN EXTRACT(HOUR FROM t.transaction_datetime) >= 22
          OR EXTRACT(HOUR FROM t.transaction_datetime) < 6 THEN 1 ELSE 0 END,
    CASE WHEN EXTRACT(DAY FROM t.transaction_datetime) >= 25 THEN 1 ELSE 0 END,
    CASE WHEN t.ip_country NOT IN ('ZAF') THEN 1 ELSE 0 END,
    CASE WHEN t.ip_country IN ('ZWE','MOZ','ZMB','BWA','NAM') THEN 1 ELSE 0 END,
    COALESCE(AVG(fl2.is_fraud::NUMERIC) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '30 days'), 0),
    ROUND(t.amount_zar / NULLIF(AVG(t2.amount_zar), 0), 4),
    CASE WHEN t.amount_zar % 100 = 0 THEN 1 ELSE 0 END,
    CASE WHEN MIN(s24.swap_id) IS NOT NULL THEN 1 ELSE 0 END,
    CASE WHEN MIN(s72.swap_id) IS NOT NULL THEN 1 ELSE 0 END,
    MIN(ROUND(EXTRACT(EPOCH FROM (t.transaction_datetime - s72.swap_datetime)) / 3600, 2)),
    t.is_stokvel_transaction,
    CASE WHEN COUNT(t2.transaction_id) FILTER (WHERE t2.device_fingerprint = t.device_fingerprint) = 0 THEN 1 ELSE 0 END,
    COUNT(DISTINCT t2.device_fingerprint) FILTER (WHERE t2.transaction_datetime >= t.transaction_datetime - INTERVAL '30 days')
FROM transactions t
LEFT JOIN transactions t2
    ON  t2.customer_id = t.customer_id
    AND t2.transaction_datetime <  t.transaction_datetime
    AND t2.transaction_datetime >= t.transaction_datetime - INTERVAL '30 days'
LEFT JOIN fraud_labels fl2
    ON  fl2.transaction_id = t2.transaction_id
LEFT JOIN sim_swap_events s24
    ON  s24.customer_id    = t.customer_id
    AND s24.is_fraudulent  = 1
    AND s24.swap_datetime  < t.transaction_datetime
    AND s24.swap_datetime  >= t.transaction_datetime - INTERVAL '24 hours'
LEFT JOIN sim_swap_events s72
    ON  s72.customer_id    = t.customer_id
    AND s72.is_fraudulent  = 1
    AND s72.swap_datetime  < t.transaction_datetime
    AND s72.swap_datetime  >= t.transaction_datetime - INTERVAL '72 hours'
GROUP BY t.transaction_id, t.transaction_datetime, t.amount_zar,
         t.ip_country, t.merchant_id, t.device_fingerprint, t.is_stokvel_transaction;
