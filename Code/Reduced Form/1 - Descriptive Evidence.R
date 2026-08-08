# ------------------------------------------------------------------------------
# Descriptive evidence: configuration, data prep, and summary tables
# ------------------------------------------------------------------------------

# This script builds tables and charts of descriptive evidence:
# 1. Prescription value time series.
# 2. Detailing time series.
# 3. Total detailing coverage.
# 4. Prescriptions by detailing / no detailing status.
# 5. High-value detailing opportunities.
# 6. Use of multiple drugs by detailing.
# 7. Basic table of detailing and prescription means.
#
# Dependent variables (prescription outcomes):
#   Tot_Clms, Tot_30day_Fills, Tot_Drug_Cst
#
# Detailing variables:
#   Payment_Count, Payment_Value
#
# Fixed-effect variables:
#   Brnd_Name, Gnrc_Name, Period, Prscrbr_NPI
# ------------------------------------------------------------------------------


# ----------------------------------------------------------------------------
# i. Configuration
# ----------------------------------------------------------------------------
config <- list(
  # Focal inside drugs (SGLT2 class)
  inside_drugs = c("Invokana", "Farxiga", "Jardiance"),
  
  # Brands to exclude from the competitive set when defining brand_names
  #excluded_brands = c("Insulin", "Metformin"),
  excluded_brands = c(),
  
  # Percentile for defining high-value prescribers
  high_value_quantile = 0.90  # top 10%
)


# ----------------------------------------------------------------------------
# ii. Setup: packages and data
# ----------------------------------------------------------------------------
library(tidyverse)
library(dplyr)
library(rlang)
library(stringr)
library(ggplot2)
library(plm)

# Load main data file and basic cleaning
setwd(dirname(rstudioapi::getSourceEditorContext()$path))  # script directory
data <- read.csv(file.path("..", "Data/main_table.csv"))
data[is.na(data)] <- 0
data <- data[!is.na(data$Prscrbr_NPI) & data$Prscrbr_NPI != 0, ]

data$Brnd_Name = data$Drug_Group

cols_of_interest <- c(
  "Prscrbr_NPI", "Period", "Brnd_Name",
  "Payment_Count", "Tot_Drug_Cst", "Tot_30day_Fills"
)
data_subset <- data[cols_of_interest]

# ----------------------------------------------------------------------------
# iii. Core subsets and universes
# ----------------------------------------------------------------------------
# Brand universes
brand_names   <- setdiff(unique(data_subset$Brnd_Name), config$excluded_brands)
inside_drugs  <- config$inside_drugs
outside_drugs <- setdiff(brand_names, inside_drugs)
data_subset  <- data_subset %>% filter(Brnd_Name %in% brand_names)

# Common subsets reused below
data_inside  <- data_subset %>% filter(Brnd_Name %in% inside_drugs)
data_outside <- data_subset %>% filter(Brnd_Name %in% outside_drugs)

# Period universe
all_periods <- data_subset %>%
  distinct(Period) %>%
  arrange(Period)


# ------------------------------------------------------------------------------
# 1. Prescription value time series
# ------------------------------------------------------------------------------
# Inside products: total sales by year & product
inside_sales_by_year <- data_inside %>%
  group_by(Period, Brnd_Name) %>%
  summarise(
    total_sales = sum(Tot_Drug_Cst, na.rm = TRUE),
    .groups     = "drop"
  )

# Outside products: pooled total sales per year
outside_sales_by_year <- data_outside %>%
  group_by(Period) %>%
  summarise(
    total_sales = sum(Tot_Drug_Cst, na.rm = TRUE),
    .groups     = "drop"
  ) %>%
  mutate(
    Brnd_Name = "Outside Drugs"
  ) %>%
  select(Period, Brnd_Name, total_sales)

# Combined long panel: inside + outside
product_sales_by_year_long <- bind_rows(
  inside_sales_by_year,
  outside_sales_by_year
)

# Wide table: one column per brand (including Outside Drugs)
product_sales_by_year_wide <- product_sales_by_year_long %>%
  pivot_wider(
    names_from  = Brnd_Name,
    values_from = total_sales,
    values_fill = 0
  ) %>%
  arrange(Period)


# ------------------------------------------------------------------------------
# 2. Detailing time series (IQR statistics)
# ------------------------------------------------------------------------------
# Helper: summarise Payment_Count distribution by Brnd_Name × Period
summarise_detailing_iqr <- function(df) {
  df %>%
    group_by(Prscrbr_NPI, Brnd_Name, Period) %>%
    summarise(
      Payment_Count = sum(Payment_Count, na.rm = TRUE),
      .groups       = "drop"
    ) %>%
    group_by(Brnd_Name, Period) %>%
    summarise(
      p25  = quantile(Payment_Count, 0.25, na.rm = TRUE),
      mean = mean(Payment_Count, na.rm = TRUE),
      p75  = quantile(Payment_Count, 0.75, na.rm = TRUE),
      .groups = "drop"
    )
}

# All physicians
detailing_by_drug_year_iqr <- summarise_detailing_iqr(data_inside)

# Physicians ever treated by any inside drug
data_inside_ever_treated <- data_inside %>%
  group_by(Prscrbr_NPI) %>%
  filter(any(Payment_Count > 0, na.rm = TRUE)) %>%
  ungroup()

detailing_by_drug_year_iqr_ever_treated <- data_inside_ever_treated %>%
  group_by(Prscrbr_NPI, Brnd_Name, Period) %>%
  summarise(
    Payment_Count = sum(Payment_Count, na.rm = TRUE),
    .groups       = "drop"
  ) %>%
  group_by(Brnd_Name, Period) %>%
  summarise(
    p25       = quantile(Payment_Count, 0.25, na.rm = TRUE),
    mean      = mean(Payment_Count, na.rm = TRUE),
    p75       = quantile(Payment_Count, 0.75, na.rm = TRUE),
    sd        = sd(Payment_Count, na.rm = TRUE),
    n_doctors = n(),
    .groups   = "drop"
  )


# ------------------------------------------------------------------------------
# 3. Total detailing coverage
# ------------------------------------------------------------------------------
# Physician universe: doctors who ever prescribe at least one drug in brand_names
eligible_physicians <- data_subset %>%
  filter(Brnd_Name %in% brand_names) %>%
  distinct(Prscrbr_NPI)

# First period observed for each eligible physician
first_seen_period <- data_subset %>%
  semi_join(eligible_physicians, by = "Prscrbr_NPI") %>%
  group_by(Prscrbr_NPI) %>%
  summarise(
    first_period = min(Period, na.rm = TRUE),
    .groups      = "drop"
  )

# First period each eligible physician receives detailing for any inside drug
first_payment_period <- data_subset %>%
  semi_join(eligible_physicians, by = "Prscrbr_NPI") %>%
  filter(Brnd_Name %in% inside_drugs, Payment_Count > 0) %>%
  group_by(Prscrbr_NPI) %>%
  summarise(
    first_payment_period = min(Period, na.rm = TRUE),
    .groups              = "drop"
  )

# Cumulative coverage over time
cumulative_detailing_table <- all_periods %>%
  rowwise() %>%
  mutate(
    # Physicians who have entered the sample by this period
    count_physicians =
      sum(first_seen_period$first_period <= Period, na.rm = TRUE),
    
    # Among them, physicians who have ever received a payment
    count_received_payment =
      sum(first_payment_period$first_payment_period <= Period, na.rm = TRUE),
    
    # Cumulative share of physicians ever detailed on an inside drug
    fraction_received_payment =
      count_received_payment / count_physicians
  ) %>%
  ungroup()


# ------------------------------------------------------------------------------
# 4. Prescriptions by detailing vs no detailing (ever-treated)
# ------------------------------------------------------------------------------
drugs_subset <- c("Farxiga")  # set of drugs for this comparison

year_prescriber_summary_by_group <- data_subset %>%
  filter(Brnd_Name %in% drugs_subset) %>%
  
  # Ever-treated indicator at physician level
  group_by(Prscrbr_NPI) %>%
  mutate(
    ever_treated = any(Payment_Count > 0, na.rm = TRUE)
  ) %>%
  ungroup() %>%
  
  mutate(
    group = ifelse(ever_treated, "Ever Treated", "Never Treated")
  ) %>%
  
  # Step 1: physician-level totals within Period × group
  group_by(Period, group, Prscrbr_NPI) %>%
  summarise(
    Payment_Count = sum(Payment_Count, na.rm = TRUE),
    Tot_Drug_Cst  = sum(Tot_Drug_Cst,  na.rm = TRUE),
    .groups       = "drop"
  ) %>%
  
  # Step 2: averages across physicians
  group_by(Period, group) %>%
  summarise(
    Payment_Count     = mean(Payment_Count, na.rm = TRUE),
    Tot_Drug_Cst_mean = mean(Tot_Drug_Cst,  na.rm = TRUE),
    Tot_Drug_Cst_sd   = sd(Tot_Drug_Cst,    na.rm = TRUE),
    .groups           = "drop"
  )

year_prescriber_summary_by_group_wide <- year_prescriber_summary_by_group %>%
  tidyr::pivot_wider(
    id_cols    = Period,
    names_from = group,
    values_from = c(Payment_Count, Tot_Drug_Cst_mean, Tot_Drug_Cst_sd),
    names_glue = "{.value}_{group}"
  )


# ------------------------------------------------------------------------------
# 5. High-value detailing opportunities
# ------------------------------------------------------------------------------
high_value_quantile <- config$high_value_quantile
high_value_quantile <- 0.00
drugs_of_interest   <- inside_drugs

# Physician–year totals for all brand_names (baseline for high-value classification)
phys_year_totals <- data_subset %>%
  filter(Brnd_Name %in% brand_names) %>%
  group_by(Prscrbr_NPI, Period) %>%
  summarise(
    Tot_Drug_Cst = sum(Tot_Drug_Cst, na.rm = TRUE),
    .groups      = "drop"
  )

premium_table_for_drug <- function(drug_of_interest) {
  
  # Drug-of-interest: payments by physician–year
  drug_year <- data_subset %>%
    mutate(is_drug = Brnd_Name == drug_of_interest) %>%
    group_by(Prscrbr_NPI, Period) %>%
    summarise(
      drug_payments = sum(ifelse(is_drug, Payment_Count, 0), na.rm = TRUE),
      .groups       = "drop"
    ) %>%
    mutate(
      detailed_in_year = drug_payments > 0
    )
  
  # High-value (non-detailed) physicians in each year; shift forward to serve as t−1
  high_value_prev_table <- phys_year_totals %>%
    left_join(
      drug_year %>% select(Prscrbr_NPI, Period, detailed_in_year),
      by = c("Prscrbr_NPI", "Period")
    ) %>%
    mutate(
      detailed_in_year = ifelse(is.na(detailed_in_year), FALSE, detailed_in_year)
    ) %>%
    group_by(Period) %>%
    mutate(
      cutoff_x = if (any(!detailed_in_year)) {
        quantile(Tot_Drug_Cst[!detailed_in_year], high_value_quantile, na.rm = TRUE)
      } else {
        NA_real_
      },
      high_value_this = !detailed_in_year &
        !is.na(cutoff_x) &
        Tot_Drug_Cst >= cutoff_x
    ) %>%
    ungroup() %>%
    mutate(Period = Period + 1) %>%
    select(Prscrbr_NPI, Period, high_value_prev = high_value_this)
  
  # Drug-of-interest prescribing history
  drug_history <- data_subset %>%
    mutate(is_drug = Brnd_Name == drug_of_interest) %>%
    group_by(Prscrbr_NPI, Period) %>%
    summarise(
      drug_total_cost = sum(ifelse(is_drug, Tot_Drug_Cst,   0), na.rm = TRUE),
      drug_payments   = sum(ifelse(is_drug, Payment_Count, 0), na.rm = TRUE),
      .groups         = "drop"
    ) %>%
    arrange(Prscrbr_NPI, Period) %>%
    group_by(Prscrbr_NPI) %>%
    mutate(
      used_prev = lag(drug_total_cost > 0, default = FALSE)
    ) %>%
    ungroup()
  
  # Merge and construct opportunity / conversion flags
  premium_panel <- drug_history %>%
    left_join(high_value_prev_table, by = c("Prscrbr_NPI", "Period")) %>%
    mutate(
      high_value_prev_flag = ifelse(is.na(high_value_prev), FALSE, high_value_prev),
      opportunity          = high_value_prev_flag & !used_prev,
      converted            = opportunity & (drug_payments > 0)
    )
  
  premium_opportunities_by_period <- premium_panel %>%
    group_by(Period) %>%
    summarise(
      all_possible_opportunities = n_distinct(Prscrbr_NPI),
      count_opportunities        = n_distinct(Prscrbr_NPI[opportunity]),
      count_converted            = n_distinct(Prscrbr_NPI[converted]),
      fraction_of_possible       = ifelse(
        all_possible_opportunities > 0,
        count_opportunities / all_possible_opportunities,
        NA_real_
      ),
      fraction_converted         = ifelse(
        count_opportunities > 0,
        count_converted / count_opportunities,
        NA_real_
      ),
      .groups = "drop"
    ) %>%
    mutate(drug = drug_of_interest) %>%
    select(drug, everything())
  
  premium_opportunities_by_period
}

premium_opportunities_all <- purrr::map_dfr(drugs_of_interest, premium_table_for_drug)


# ------------------------------------------------------------------------------
# 6. Use of multiple drugs by detailing
# ------------------------------------------------------------------------------
# Collapse to one row per physician × year × inside drug
physician_year_inside <-  data_inside  %>%
  group_by(Prscrbr_NPI, Period, Brnd_Name) %>%
  summarise(
    Tot_30day_Fills               = sum(Tot_30day_Fills, na.rm = TRUE),
    Payment_Count          = sum(Payment_Count,          na.rm = TRUE),
    .groups                = "drop"
  )

# Collapse to one row per physician × year
physician_year_summary <- physician_year_inside %>%
  group_by(Prscrbr_NPI, Period) %>%
  summarise(
    total_30day_fills    = sum(Tot_30day_Fills, na.rm = TRUE),
    num_drugs_prescribed  = sum(Tot_30day_Fills > 0),
    any_detailing         = as.integer(sum(Payment_Count, na.rm = TRUE) > 0),
    .groups               = "drop"
  ) %>%
  # Keep physicians who prescribed at least one inside drug during the year
  filter(total_30day_fills > 0) %>%
  mutate(
    volume_bin = ntile(total_30day_fills, 4)
  )

# Table: New-patient volume range for each quartile
prescription_quartile_ranges <- physician_year_summary %>%
  group_by(volume_bin) %>%
  summarise(
    min_30day_fills    = min(total_30day_fills, na.rm = TRUE),
    max_30day_fills    = max(total_30day_fills, na.rm = TRUE),
    avg_30day_fills    = mean(total_30day_fills, na.rm = TRUE),
    median_30day_fills = median(total_30day_fills, na.rm = TRUE),
    n_physician_years   = n(),
    .groups             = "drop"
  ) %>%
  mutate(
    quartile = paste0("Quartile ", volume_bin),
    range    = paste0(
      round(min_30day_fills, 2),
      " to ",
      round(max_30day_fills, 2)
    )
  ) %>%
  select(
    quartile,
    range,
    min_30day_fills,
    max_30day_fills,
    avg_30day_fills,
    median_30day_fills,
    n_physician_years
  )

prescription_quartile_ranges

# Table: prescribing variety by quartile and detailing status
variety_effect_table <- physician_year_summary %>%
  group_by(volume_bin, any_detailing) %>%
  summarise(
    avg_num_drugs = mean(num_drugs_prescribed, na.rm = TRUE),
    avg_volume    = mean(total_30day_fills,   na.rm = TRUE),
    n_doctors     = n(),
    pct_1_drug    = mean(num_drugs_prescribed == 1, na.rm = TRUE),
    pct_2_drug    = mean(num_drugs_prescribed == 2, na.rm = TRUE),
    pct_3_drug    = mean(num_drugs_prescribed == 3, na.rm = TRUE),
    pct_more_than_1_drug = mean(num_drugs_prescribed > 1, na.rm = TRUE),
    .groups       = "drop"
  ) %>%
  mutate(
    any_detailing = ifelse(any_detailing == 1, "Detailed", "No detailing"),
    pct_1_drug    = 100 * pct_1_drug,
    pct_2_drug    = 100 * pct_2_drug,
    pct_3_drug    = 100 * pct_3_drug,
    pct_more_than_1_drug = 100 * pct_more_than_1_drug
  )

variety_effect_table

# ------------------------------------------------------------------------------
# 7. Basic table of detailing and prescription means (inside vs outside)
# ------------------------------------------------------------------------------
# Full physician × inside-drug panel
all_physicians <- data_subset %>%
  distinct(Prscrbr_NPI)

all_inside_drugs_tbl <- tibble(Brnd_Name = inside_drugs)

full_panel <- all_physicians %>%
  crossing(all_inside_drugs_tbl)

physician_level_detailing <- full_panel %>%
  left_join(
    data_inside %>%
      group_by(Brnd_Name, Prscrbr_NPI) %>%
      summarise(
        Payment_Count = sum(Payment_Count, na.rm = TRUE),
        Tot_Drug_Cst  = sum(Tot_Drug_Cst,  na.rm = TRUE),
        .groups       = "drop"
      ),
    by = c("Brnd_Name", "Prscrbr_NPI")
  ) %>%
  mutate(
    Payment_Count = ifelse(is.na(Payment_Count), 0, Payment_Count),
    Tot_Drug_Cst  = ifelse(is.na(Tot_Drug_Cst),  0, Tot_Drug_Cst)
  )

avg_detailing_by_drug_all_physicians <- physician_level_detailing %>%
  group_by(Brnd_Name) %>%
  summarise(
    total_physicians   = n(),
    physicians_reached = sum(Payment_Count > 0, na.rm = TRUE),
    fraction_reached   = physicians_reached / total_physicians,
    total_detailing    = sum(Payment_Count, na.rm = TRUE),
    avg_detailing_per_physician = mean(Payment_Count, na.rm = TRUE),
    sd_detailing_per_physician  = sd(Payment_Count,  na.rm = TRUE),
    avg_prescriptions_per_physician = mean(Tot_Drug_Cst, na.rm = TRUE),
    sd_prescriptions_per_physician  = sd(Tot_Drug_Cst,  na.rm = TRUE),
    .groups = "drop"
  )

outside_drugs_row <- data_outside %>%
  group_by(Prscrbr_NPI) %>%
  summarise(
    Payment_Count = sum(Payment_Count, na.rm = TRUE),
    Tot_Drug_Cst  = sum(Tot_Drug_Cst,  na.rm = TRUE),
    .groups       = "drop"
  ) %>%
  summarise(
    Brnd_Name = "Outside Drugs",
    total_physicians   = n_distinct(all_physicians$Prscrbr_NPI),
    physicians_reached = sum(Payment_Count > 0, na.rm = TRUE),
    fraction_reached   = physicians_reached / total_physicians,
    total_detailing    = sum(Payment_Count, na.rm = TRUE),
    avg_detailing_per_physician = mean(Payment_Count, na.rm = TRUE),
    sd_detailing_per_physician  = sd(Payment_Count,  na.rm = TRUE),
    avg_prescriptions_per_physician = mean(Tot_Drug_Cst, na.rm = TRUE),
    sd_prescriptions_per_physician  = sd(Tot_Drug_Cst,  na.rm = TRUE)
  )

avg_detailing_by_drug_all_physicians <- bind_rows(
  avg_detailing_by_drug_all_physicians,
  outside_drugs_row
)