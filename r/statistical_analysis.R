# ============================================================
# SANDSTORM: Statistical Analysis in R
# Phase 2: Wilcoxon and Chi-Square Tests for Concept Drift
# Author: Tshegofatso Skhumbuzo Shabangu (202436819)
# GitHub: github.com/Tshegointech
# ============================================================

library(DBI)
library(RPostgres)
library(tidyverse)

# Connect to PostgreSQL
con <- dbConnect(
  RPostgres::Postgres(),
  dbname   = "sandstorm",
  host     = "localhost",
  port     = 5432,
  user     = "postgres",
  password = "your_password"
)

# Pull feature store + labels + transactions
df <- dbGetQuery(con, "
    SELECT
        fs.*,
        fl.is_fraud,
        fl.fraud_generation AS fraud_gen_label,
        t.transaction_type,
        t.channel,
        t.amount_zar,
        t.fraud_generation
    FROM feature_store fs
    JOIN fraud_labels fl  ON fl.transaction_id = fs.transaction_id
    JOIN transactions t   ON t.transaction_id  = fs.transaction_id
                         AND t.transaction_datetime = fs.transaction_datetime
")

# Impute missing values
df <- df %>%
  mutate(
    cust_avg_amount_30d    = replace_na(cust_avg_amount_30d,    0),
    cust_stddev_amount_30d = replace_na(cust_stddev_amount_30d, 0),
    cust_amount_zscore     = replace_na(cust_amount_zscore,     0),
    amount_vs_merchant_avg = replace_na(amount_vs_merchant_avg, 1),
    hours_since_sim_swap   = replace_na(hours_since_sim_swap,   999)
  )

# Split by generation
gen0 <- df %>% filter(fraud_generation == 0)
gen1 <- df %>% filter(fraud_generation == 1)
gen2 <- df %>% filter(fraud_generation == 2)

cat("Gen 0:", nrow(gen0), "| fraud:", sum(gen0$is_fraud), "\n")
cat("Gen 1:", nrow(gen1), "| fraud:", sum(gen1$is_fraud), "\n")
cat("Gen 2:", nrow(gen2), "| fraud:", sum(gen2$is_fraud), "\n")

# ── Amount z-score by generation ──────────────────────────────
cat("\n=== Amount Z-Score by Generation ===\n")
df %>%
  group_by(fraud_generation, is_fraud) %>%
  summarise(
    mean_zscore   = round(mean(cust_amount_zscore), 3),
    median_zscore = round(median(cust_amount_zscore), 3),
    .groups = "drop"
  ) %>%
  print()

# ── Wilcoxon rank sum tests on z-score ────────────────────────
fraud_g0 <- df %>% filter(fraud_generation == 0, is_fraud == 1) %>% pull(cust_amount_zscore)
fraud_g1 <- df %>% filter(fraud_generation == 1, is_fraud == 1) %>% pull(cust_amount_zscore)
fraud_g2 <- df %>% filter(fraud_generation == 2, is_fraud == 1) %>% pull(cust_amount_zscore)

cat("\n=== Wilcoxon: Gen 0 vs Gen 1 fraud z-scores ===\n")
print(wilcox.test(fraud_g0, fraud_g1, alternative = "greater"))

cat("\n=== Wilcoxon: Gen 1 vs Gen 2 fraud z-scores ===\n")
print(wilcox.test(fraud_g1, fraud_g2, alternative = "greater"))

cat("\n=== Wilcoxon: Gen 0 vs Gen 2 fraud z-scores ===\n")
print(wilcox.test(fraud_g0, fraud_g2, alternative = "greater"))

# ── Chi-square: night transactions ────────────────────────────
cat("\n=== Night transactions by generation (fraud only) ===\n")
df %>%
  filter(is_fraud == 1) %>%
  group_by(fraud_generation) %>%
  summarise(
    total     = n(),
    night_tx  = sum(is_night),
    night_pct = round(mean(is_night) * 100, 2),
    .groups   = "drop"
  ) %>%
  print()

night_tbl <- df %>%
  filter(is_fraud == 1) %>%
  select(fraud_generation, is_night) %>%
  table()
print(chisq.test(night_tbl))

# ── Chi-square: foreign IP ────────────────────────────────────
cat("\n=== Foreign IP by generation (fraud only) ===\n")
df %>%
  filter(is_fraud == 1) %>%
  group_by(fraud_generation) %>%
  summarise(
    total       = n(),
    foreign_ip  = sum(is_foreign_ip),
    foreign_pct = round(mean(is_foreign_ip) * 100, 2),
    .groups     = "drop"
  ) %>%
  print()

ip_tbl <- df %>%
  filter(is_fraud == 1) %>%
  select(fraud_generation, is_foreign_ip) %>%
  table()
print(chisq.test(ip_tbl))

# ── SIM swap timing ───────────────────────────────────────────
cat("\n=== SIM swap hours by generation (fraud only) ===\n")
df %>%
  filter(is_fraud == 1, hours_since_sim_swap < 999) %>%
  group_by(fraud_generation) %>%
  summarise(
    n            = n(),
    mean_hours   = round(mean(hours_since_sim_swap), 2),
    median_hours = round(median(hours_since_sim_swap), 2),
    .groups      = "drop"
  ) %>%
  print()

sim_g0 <- df %>% filter(fraud_generation == 0, is_fraud == 1, hours_since_sim_swap < 999) %>% pull(hours_since_sim_swap)
sim_g2 <- df %>% filter(fraud_generation == 2, is_fraud == 1, hours_since_sim_swap < 999) %>% pull(hours_since_sim_swap)
print(wilcox.test(sim_g0, sim_g2, alternative = "less"))

dbDisconnect(con)
