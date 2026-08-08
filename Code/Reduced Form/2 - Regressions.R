# ------------------------------------------------------------------------------
# Run key regressions, get summary statistics, and get control function residuals.
#
# 0. Setup
# 1. Construct total prescriptions + lagged total prescription_variable
# 2. Prescription regressions.
# 3. Detailing regressions.
# 4.1 Evidence of LC: extreme preferences.
# 4.2 Extreme individual-brand preferences.
# 5.1 Export Prescription Regression table.
# 5.2 Export Detailing Regression table.
# 5.3 Export Preference Heterogeneity regression table.
# 6. Summary statistics for regression variables.
# 7. Control Functions for Structural Estimation using residuals from Detailing Regressions.
# 8. Export dataset for structural work after adding Outside rows back.
# A.1 Detailing cross elasticities to show asymmetric / non-logit substitution.
# A.2 Profile of detailing over study period.
# ------------------------------------------------------------------------------

library(dplyr)
library(tidyr)
library(fixest)
library(modelsummary)
library(tinytable)
library(flextable)
library(officer)
library(ggplot2)
library(here)
library(data.table)

# Load cleaned data.
file_path <- file.path(dirname(here()), "Data", "clean_dataset.csv")
Data <- read.csv(file_path)

# Output locations.
output_path_tables <- file.path(dirname(here()), "Reduced Form")
output_path_dataset <- file.path(dirname(here()), "Structural Model")


# ------------------------------------------------------------------------------
# 0. Setup
# ------------------------------------------------------------------------------
prescription_variable <- "Estimated_New_Patients"
detailing_variable    <- "Quarters_With_Payment"
drugs                 <- c("Invokana", "Jardiance", "Farxiga")

panel_config <- "non-zero periods"

start_period <- 2015
end_period   <- 2022

# Pretty variable names
nice_var_names <- c(
  # Outcomes / key vars
  "Estimated_New_Patients"         = "Estimated new patients",
  "Tot_Clms"                       = "Total claims",
  "Tot_30day_Fills"                = "Total 30-day fills",
  "Total_Presc"                    = "Total prescriptions (inside + outside)",
  "Inside_Presc"                   = "Total inside prescriptions",  
  "Share"                          = "Market Share (physician-year)",
  
  # Detailing measures
  "Payment_Count"                  = "Detailing (payment count)",
  "Weeks_With_Payment"             = "Detailing (weeks)",
  "Months_With_Payment"            = "Detailing (months)",
  "Quarters_With_Payment"          = "Detailing (quarters)",
  
  # Constructed regressors
  "Any_Detail"                     = "Any detailing (1{D>0})",
  "lag_detailing"                  = "Lag detailing (t−1)",
  "used_last_period"               = "Used drug last period",
  "used_competitor"                = "Used competitor last period",
  "Lag_Total_Presc_Excl_j"         = "Lag total prescriptions (excl. j)",
  "Lag_Total_Presc_Excl_j_scaled"  = "Lag total prescriptions (excl. j, per 1000)",
  "lagged_outside_pres"            = "Lag outside prescriptions (SD)",
  "DTCA_proxy"                     = "DTCA proxy",
  
  # Flags
  "flag_endocrinology"             = "Endocrinology flag",
  "flag_cardio_renal"              = "Cardio/renal flag",
  "flag_primary_care"              = "Primary care flag",
  
  # Demographics
  "Is.Sole.Proprietor"             = "Sole proprietor",
  "Is.Male"                        = "Male",
  
  # Panel/categorical controls
  "Prscrbr_NPI"                    = "Physician (NPI)",
  "Period"                         = "Period",
  "Brnd_Name"                      = "Drug",
  "era"                            = "Era",
  "era_2018"                       = "Era: 2018",
  "era_2019_2020"                  = "Era: 2019–2020",
  "era_2021_plus"                  = "Era: 2021+",
  
  # IV
  "iv_zip_dj_loo_payment_count"    = "Instrument: ZIP LOO payment count"
)

pretty_var <- function(v) {
  if (!is.null(nice_var_names[[v]])) nice_var_names[[v]] else v
}

# modelsummary coefficient mapping
coef_map <- c(
  "Any_Detail"                    = pretty_var("Any_Detail"),
  "Payment_Count"                 = pretty_var("Payment_Count"),
  "Weeks_With_Payment"            = pretty_var("Weeks_With_Payment"),
  "Months_With_Payment"           = pretty_var("Months_With_Payment"),
  "Quarters_With_Payment"         = pretty_var("Quarters_With_Payment"),
  "fit_Payment_Count"             = pretty_var("Payment_Count"),
  "fit_Weeks_With_Payment"        = pretty_var("Weeks_With_Payment"),
  "fit_Months_With_Payment"       = pretty_var("Months_With_Payment"),
  "fit_Quarters_With_Payment"     = pretty_var("Quarters_With_Payment"),
  
  "lag_detailing"                 = pretty_var("lag_detailing"),
  "used_last_period"              = pretty_var("used_last_period"),
  "used_competitor"               = pretty_var("used_competitor"),
  "lagged_outside_pres"           = pretty_var("lagged_outside_pres"),
  
  "Lag_Total_Presc_Excl_j"        = pretty_var("Lag_Total_Presc_Excl_j"),
  "Lag_Total_Presc_Excl_j_scaled" = pretty_var("Lag_Total_Presc_Excl_j_scaled"),
  
  "DTCA_proxy"                    = pretty_var("DTCA_proxy"),
  "flag_endocrinology"            = pretty_var("flag_endocrinology"),
  "flag_cardio_renal"             = pretty_var("flag_cardio_renal"),
  "flag_primary_care"             = pretty_var("flag_primary_care"),
  "Is.Sole.Proprietor"            = pretty_var("Is.Sole.Proprietor"),
  "Is.Male"                       = pretty_var("Is.Male"),
  
  # Brand dummies
  "Brnd_Name::Invokana"           = "Invokana",
  "Brnd_Name::Jardiance"          = "Jardiance",
  
  # Era dummies
  "era::2018"                     = "Era: 2018",
  "era::2019_2020"                = "Era: 2019–2020",
  "era::2021_plus"                = "Era: 2021+"
)

# Regex renamer
rename_coef <- function(x) {
  x <- gsub(
    "^I\\(iv_zip_dj_loo_payment_count\\s*/\\s*sd\\(iv_zip_dj_loo_payment_count,\\s*na\\.rm\\s*=\\s*TRUE\\)\\)$",
    "Instrument: ZIP LOO payment count scaled by SD",
    x
  )
  
  x <- gsub("^Brnd_Name::", "Brand: ", x)
  x <- gsub("^era::", "Era: ", x)
  x <- gsub("^i\\(Brnd_Name\\)::", "Brand: ", x)
  x <- gsub("^i\\(era\\)::", "Era: ", x)
  
  for (nm in names(nice_var_names)) {
    x <- gsub(paste0("^", nm, "$"), nice_var_names[[nm]], x)
  }
  
  x
}


# ------------------------------------------------------------------------------
# 1. Construct total prescriptions + lagged variables (incl. competitor use + outside prescribing)
# ------------------------------------------------------------------------------
setDT(Data)

# Work on a copy so the original Data is unchanged
df <- copy(Data)

# Optional subset by periods.
df <- df[Period >= start_period & Period <= end_period]

# Gender flag.
df[, Is.Male := as.integer(Provider.Sex.Code == "M")]

# Sole proprietor flag.
df[, Is.Sole.Proprietor := as.integer(Is.Sole.Proprietor == "Y")]

# Precompute inside-drug flag
df[, is_inside := Brnd_Name %in% drugs]

# Physician-period totals using full data (includes Outside)
df[, `:=`(
  Total_Presc  = sum(get(prescription_variable), na.rm = TRUE),
  Inside_Presc = sum(get(prescription_variable) * is_inside, na.rm = TRUE)
), by = .(Prscrbr_NPI, Period)]

# Outside prescriptions (current period)
df[, Outside_Presc := Total_Presc - Inside_Presc]

# Current-period total prescriptions excluding own inside drug j
df[is_inside == TRUE,
   Total_Presc_Excl_j := Total_Presc - get(prescription_variable)]

# Competitor use (current period)
# = 1 if physician prescribes any OTHER inside drug in period t
df[is_inside == TRUE,
   Used_Competitor := as.integer((Inside_Presc - get(prescription_variable)) > 0)]

# Keep only inside drugs for regression sample
df <- df[is_inside == TRUE]

# Shares
df[, Share := fifelse(
  Total_Presc > 0,
  get(prescription_variable) / Total_Presc,
  0
)]

df[, Inside_Share := fifelse(
  Inside_Presc > 0,
  get(prescription_variable) / Inside_Presc,
  NA_real_
)]

# Panel configuration filtering
if (panel_config == "non-zero period-drugs") {
  df <- df[get(prescription_variable) > 0 | get(detailing_variable) > 0]
} else if (panel_config == "non-zero periods") {
  df <- df[Total_Presc > 0]
}

# Sort once for lag construction
setorder(df, Prscrbr_NPI, Brnd_Name, Period)

# Construct lags within physician-brand panels
df[, lag_period := shift(Period, 1L, type = "lag"), by = .(Prscrbr_NPI, Brnd_Name)]
df[, valid_lag := !is.na(lag_period) & (Period == lag_period + 1L)]

# Raw lags
df[, lag_detailing_raw := shift(get(detailing_variable), 1L, type = "lag"),
   by = .(Prscrbr_NPI, Brnd_Name)]

df[, lag_total_exclj_raw := shift(Total_Presc_Excl_j, 1L, type = "lag"),
   by = .(Prscrbr_NPI, Brnd_Name)]

df[, used_last_period_raw := shift(get(prescription_variable), 1L, type = "lag"),
   by = .(Prscrbr_NPI, Brnd_Name)]

# Lagged competitor use
df[, used_competitor_raw := shift(Used_Competitor, 1L, type = "lag"),
   by = .(Prscrbr_NPI, Brnd_Name)]

# Lagged outside prescriptions
df[, lagged_outside_pres_raw := shift(Outside_Presc, 1L, type = "lag"),
   by = .(Prscrbr_NPI, Brnd_Name)]

# Apply valid lag mask
df[, lag_detailing := fifelse(valid_lag, lag_detailing_raw, NA_real_)]

df[, Lag_Total_Presc_Excl_j := fifelse(
  valid_lag,
  lag_total_exclj_raw,
  NA_real_
)]

df[, Lag_Total_Presc_Excl_j_scaled := fifelse(
  valid_lag,
  lag_total_exclj_raw / 1000,
  NA_real_
)]

df[, used_last_period := fifelse(
  valid_lag,
  as.integer(used_last_period_raw > 0),
  NA_integer_
)]

df[, used_competitor := fifelse(
  valid_lag,
  as.integer(used_competitor_raw > 0),
  NA_integer_
)]

df[, lagged_outside_pres := fifelse(
  valid_lag,
  lagged_outside_pres_raw / 58,
  NA_real_
)]

# Keep only rows with valid one-period lags
df <- df[
  !is.na(lag_detailing) &
    !is.na(Lag_Total_Presc_Excl_j) &
    !is.na(used_competitor) &
    !is.na(lagged_outside_pres)
]

# Final regression variables
df[, era := fcase(
  era_2018 == 1, "2018",
  era_2019_2020 == 1, "2019_2020",
  era_2021_plus == 1, "2021_plus",
  default = "base"
)]

df[, era := factor(era, levels = c("base", "2018", "2019_2020", "2021_plus"))]

df[, Any_Detail := as.integer(get(detailing_variable) > 0)]
df[, row_id := .I]


# Drop temporary columns
df[, c(
  "is_inside",
  "lag_period",
  "valid_lag",
  "lag_detailing_raw",
  "lag_total_exclj_raw",
  "used_last_period_raw",
  "used_competitor_raw",
  "lagged_outside_pres_raw",
  "Total_Presc_Excl_j",
  "Outside_Presc"
) := NULL]


# ------------------------------------------------------------------------------
# 2. Prescription regressions.
# ------------------------------------------------------------------------------
# OLS
fml_OLS <- as.formula(paste0(
  prescription_variable, " ~ ",
  detailing_variable,
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + i(Brnd_Name)",
  " + DTCA_proxy",
  " + i(era)",
  " + flag_endocrinology",
  " + flag_cardio_renal",
  " + flag_primary_care",
  " + Is.Sole.Proprietor",
  " + Is.Male"
))

reg_OLS <- feols(
  fml_OLS,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_OLS)

# OLS extensive margin (Any_Detail)
fml_OLS_accept <- as.formula(paste0(
  prescription_variable, " ~ ",
  "Any_Detail",
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + i(Brnd_Name)",
  " + DTCA_proxy",
  " + i(era)",
  " + flag_endocrinology",
  " + flag_cardio_renal",
  " + flag_primary_care",
  " + Is.Sole.Proprietor",
  " + Is.Male"
))

reg_OLS_accept <- feols(
  fml_OLS_accept,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_OLS_accept)

# 2SLS (no FE)
fml_2SLS <- as.formula(paste0(
  prescription_variable, " ~ ",
  "lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + i(Brnd_Name)",
  " + DTCA_proxy",
  " + i(era)",
  " + flag_endocrinology",
  " + flag_cardio_renal",
  " + flag_primary_care",
  " + Is.Sole.Proprietor",
  " + Is.Male",
  " | ",
  detailing_variable, " ~ iv_zip_dj_loo_payment_count"
))

reg_2SLS <- feols(
  fml_2SLS,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_2SLS)

# Fixed effects
fml_FE <- as.formula(paste0(
  prescription_variable, " ~ ",
  detailing_variable,
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + DTCA_proxy",
  " + i(Brnd_Name)",
  " | Prscrbr_NPI + Period"
))

reg_FE <- feols(
  fml_FE,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_FE)

# 2SLS + FE
fml_2SLS_FE <- as.formula(paste0(
  prescription_variable, " ~ ",
  "lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + DTCA_proxy",
  " + i(Brnd_Name)",
  " | Prscrbr_NPI + Period | ",
  detailing_variable, " ~ iv_zip_dj_loo_payment_count"
))

reg_2SLS_FE <- feols(
  fml_2SLS_FE,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_2SLS_FE)

etable(reg_OLS_accept, reg_OLS, reg_2SLS, reg_FE, reg_2SLS_FE)


# ------------------------------------------------------------------------------
# 3. Detailing regressions.
# ------------------------------------------------------------------------------
# OLS
fml_detailing_OLS <- as.formula(paste0(
  detailing_variable, " ~ ",
  "I(iv_zip_dj_loo_payment_count / sd(iv_zip_dj_loo_payment_count, na.rm = TRUE))",
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + DTCA_proxy",
  " + i(Brnd_Name)",
  " + i(era)",
  " + flag_endocrinology",
  " + flag_cardio_renal",
  " + flag_primary_care",
  " + Is.Sole.Proprietor",
  " + Is.Male"
))

reg_detailing_OLS <- feols(
  fml_detailing_OLS,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_detailing_OLS)

# Fixed effects
fml_detailing_FE <- as.formula(paste0(
  detailing_variable, " ~ ",
  "I(iv_zip_dj_loo_payment_count / sd(iv_zip_dj_loo_payment_count, na.rm = TRUE))",
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + DTCA_proxy",
  " + i(Brnd_Name)",
  " | Prscrbr_NPI + Period"
))

reg_detailing_FE <- feols(
  fml_detailing_FE,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_detailing_FE)

# Extensive margin (Any_Detail)
fml_ext <- as.formula(paste0(
  "Any_Detail ~ ",
  "I(iv_zip_dj_loo_payment_count / sd(iv_zip_dj_loo_payment_count, na.rm = TRUE))",
  " + lag_detailing",
  " + used_last_period",
  " + used_competitor",
  " + lagged_outside_pres",
  " + DTCA_proxy",
  " + i(Brnd_Name)",
  " | Prscrbr_NPI + Period"
))

reg_ext <- feols(
  fml_ext,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_ext)

# Intensive margin
df_int <- df %>%
  filter(.data[[detailing_variable]] > 0)

reg_int <- feols(
  fml_detailing_FE,
  data = df_int,
  vcov = ~Prscrbr_NPI
)
summary(reg_int)

etable(
  "OLS"              = reg_detailing_OLS,
  "FE (level)"       = reg_detailing_FE,
  "Extensive (any)"  = reg_ext,
  "Intensive (>0)"   = reg_int
)

# Decomposition of extensive versus intensive margin effect.
sd_Z <- sd(df$iv_zip_dj_loo_payment_count, na.rm = TRUE)
sd_Z <- 1 # scaled in regression

beta_ext <- coef(reg_ext)[1]
beta_int <- coef(reg_int)[1]
beta_lvl <- coef(reg_detailing_FE)[1]

dP_pp <- beta_ext * sd_Z
dM_int <- beta_int * sd_Z
dM_lvl <- beta_lvl * sd_Z

pct_nonzero_detail <- mean(df[[detailing_variable]] > 0)
avg_detailing_if_detailed <- mean(df[[detailing_variable]][df[[detailing_variable]] > 0])

intensive_contribution <- pct_nonzero_detail * dM_int
extensive_contribution <- avg_detailing_if_detailed * dP_pp

intensive_share <- intensive_contribution / (intensive_contribution + extensive_contribution)
extensive_share <- extensive_contribution / (intensive_contribution + extensive_contribution)


# ------------------------------------------------------------------------------
# 4.1 Empirical choice sets: any inside drug used
# ------------------------------------------------------------------------------
# Collapse from physician-brand-year to physician-year
df_empirical_choice_sets <- df %>%
  as.data.frame() %>%
  group_by(Prscrbr_NPI, Period) %>%
  summarise(
    # Outcomes
    Used_Inside = as.integer(sum(.data[[prescription_variable]], na.rm = TRUE) > 0),
    Num_Inside_Products_Used = sum(.data[[prescription_variable]] > 0, na.rm = TRUE),
    Used_Multiple_Inside = as.integer(sum(.data[[prescription_variable]] > 0, na.rm = TRUE) > 1),
    
    # Endogenous detailing exposure across inside drugs
    total_detailing = sum(.data[[detailing_variable]], na.rm = TRUE),
    
    # Instrument: sum of brand-level ZIP leave-one-out detailing instrument
    total_iv_zip_loo_payment_count = sum(iv_zip_dj_loo_payment_count, na.rm = TRUE),
    
    # Other detailing-related controls
    Any_Detail_Any_Brand = as.integer(sum(.data[[detailing_variable]], na.rm = TRUE) > 0),
    lag_total_detailing = sum(lag_detailing, na.rm = TRUE),
    
    # Lagged inside use
    used_inside_last_period = as.integer(sum(used_last_period, na.rm = TRUE) > 0),
    
    # Other controls
    lagged_outside_pres = mean(lagged_outside_pres, na.rm = TRUE),
    DTCA_proxy = sum(DTCA_proxy, na.rm = TRUE),
    
    # Physician characteristics
    flag_endocrinology = max(flag_endocrinology, na.rm = TRUE),
    flag_cardio_renal  = max(flag_cardio_renal, na.rm = TRUE),
    flag_primary_care  = max(flag_primary_care, na.rm = TRUE),
    Is.Sole.Proprietor = max(Is.Sole.Proprietor, na.rm = TRUE),
    Is.Male            = max(Is.Male, na.rm = TRUE),
    
    .groups = "drop"
  )

# OLS adoption regression
reg_inside_use_OLS <- feols(
  Used_Inside ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_inside_use_OLS)


# 2SLS adoption regression
reg_inside_use_2SLS <- feols(
  Used_Inside ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_inside_use_2SLS)


# Fixed-effects adoption regression
reg_inside_use_FE <- feols(
  Used_Inside ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_inside_use_FE)


# 2SLS + FE adoption regression
reg_inside_use_2SLS_FE <- feols(
  Used_Inside ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_inside_use_2SLS_FE)

# ------------------------------------------------------------------------------
# 4.2 Empirical choice sets: number of inside drugs used
# -----------------------------------------------------------------------------
# OLS: number of inside products used
reg_num_inside_OLS <- feols(
  Num_Inside_Products_Used ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_num_inside_OLS)


# 2SLS: number of inside products used
reg_num_inside_2SLS <- feols(
  Num_Inside_Products_Used ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_num_inside_2SLS)


# FE: number of inside products used
reg_num_inside_FE <- feols(
  Num_Inside_Products_Used ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_num_inside_FE)


# 2SLS + FE: number of inside products used
reg_num_inside_2SLS_FE <- feols(
  Num_Inside_Products_Used ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_num_inside_2SLS_FE)

# ------------------------------------------------------------------------------
# 4.3 Empirical choice sets: used >1 inside drug
# ------------------------------------------------------------------------------
# OLS / LPM: used more than one inside product
reg_multiple_inside_OLS <- feols(
  Used_Multiple_Inside ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_multiple_inside_OLS)


# 2SLS / IV LPM: used more than one inside product
reg_multiple_inside_2SLS <- feols(
  Used_Multiple_Inside ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  + i(Period)
  + flag_endocrinology
  + flag_cardio_renal
  + flag_primary_care
  + Is.Sole.Proprietor
  + Is.Male
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_multiple_inside_2SLS)

# FE / LPM: used more than one inside product
reg_multiple_inside_FE <- feols(
  Used_Multiple_Inside ~ total_detailing
  + lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_multiple_inside_FE)


# 2SLS + FE / IV LPM: used more than one inside product
reg_multiple_inside_2SLS_FE <- feols(
  Used_Multiple_Inside ~
    lag_total_detailing
  + used_inside_last_period
  + lagged_outside_pres
  + DTCA_proxy
  | Prscrbr_NPI + Period
  | total_detailing ~ total_iv_zip_loo_payment_count,
  data = df_empirical_choice_sets,
  vcov = ~Prscrbr_NPI
)

summary(reg_multiple_inside_2SLS_FE)


etable(
  "Used inside: 2SLS"         = reg_inside_use_2SLS,
  "Used inside: 2SLS + FE"    = reg_inside_use_2SLS_FE,
  
  "Num products: 2SLS"        = reg_num_inside_2SLS,
  "Num products: 2SLS + FE"   = reg_num_inside_2SLS_FE,
  
  "Multiple products: 2SLS"      = reg_multiple_inside_2SLS,
  "Multiple products: 2SLS + FE" = reg_multiple_inside_2SLS_FE
)


# ------------------------------------------------------------------------------
# 5.1 Export Prescription Regression table.
# ------------------------------------------------------------------------------
get_fitstat_num <- function(m, type, field = "stat"){
  out <- tryCatch(fixest::fitstat(m, type = type), error = function(e) NULL)
  if(is.null(out) || length(out) == 0) return(NA_real_)
  
  obj <- if(is.list(out) && !is.null(out[[field]])) out[[field]] else out
  
  v <- unlist(obj, recursive = TRUE, use.names = FALSE)
  v <- suppressWarnings(as.numeric(v))
  v <- v[!is.na(v)]
  
  if(length(v) == 0) NA_real_ else v[1]
}

fmt_num <- function(x, digits = 3){
  x <- as.numeric(x)
  if(length(x) == 0 || all(is.na(x))) "" else formatC(x[1], format = "f", digits = digits)
}

models <- list(
  "(1) OLS (Any detail)" = reg_OLS_accept,
  "(2) OLS"              = reg_OLS,
  "(3) 2SLS"             = reg_2SLS,
  "(4) FE"               = reg_FE,
  "(5) 2SLS + FE"        = reg_2SLS_FE
)

ivW_2sls     <- get_fitstat_num(reg_2SLS,    "ivwald1", field = "stat")
ivW_2sls_fe  <- get_fitstat_num(reg_2SLS_FE, "ivwald1", field = "stat")

wh_p_2sls    <- get_fitstat_num(reg_2SLS,    "wh",      field = "p")
wh_p_2sls_fe <- get_fitstat_num(reg_2SLS_FE, "wh",      field = "p")

add_rows <- data.frame(
  term = c("Physician FE", "Period FE", "SEs", "1st-stage Wald (cluster)", "Wu–Hausman p-val", "Endogenous", "Instrument"),
  `OLS (Any detail)` = c("No",  "No",  "Clustered by physician", "", "", "", ""),
  `OLS`              = c("No",  "No",  "Clustered by physician", "", "", "", ""),
  `2SLS`             = c("No",  "No",  "Clustered by physician",
                         fmt_num(ivW_2sls, 1), fmt_num(wh_p_2sls, 3),
                         "Detailing", "iv_zip_dj_loo_payment_count"),
  `FE`               = c("Yes", "Yes", "Clustered by physician", "", "", "", ""),
  `2SLS + FE`        = c("Yes", "Yes", "Clustered by physician",
                         fmt_num(ivW_2sls_fe, 1), fmt_num(wh_p_2sls_fe, 3),
                         "Detailing", "iv_zip_dj_loo_payment_count"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

gof_map <- data.frame(
  raw   = c("nobs", "r.squared", "r2.within"),
  clean = c("Observations", "R-squared", "Within R-squared"),
  fmt   = c(0, 3, 3)
)

ft <- modelsummary(
  models,
  coef_map   = coef_map,
  gof_map    = gof_map,
  statistic  = "({std.error})",
  stars      = c("*" = .10, "**" = .05, "***" = .01),
  fmt        = 3,
  add_rows   = add_rows,
  output     = "flextable",
  title      = "Detailing and New Patients: OLS, FE, and IV"
)

ft <- ft |>
  flextable::autofit() |>
  flextable::fontsize(size = 10, part = "all") |>
  flextable::align(align = "center", part = "all") |>
  flextable::align(j = 1, align = "left", part = "all") |>
  flextable::bold(part = "header")

doc <- officer::read_docx()
doc <- flextable::body_add_flextable(doc, value = ft)
print(doc, target = file.path(output_path_tables, "Regression_Table_Prescriptions.docx"))


# ------------------------------------------------------------------------------
# 5.2 Export Detailing Regression table.
# ------------------------------------------------------------------------------
fmt_num <- function(x, digits = 3){
  x <- as.numeric(x)
  if(length(x) == 0 || all(is.na(x))) "" else formatC(x[1], format = "f", digits = digits)
}

models <- list(
  "(1) OLS"               = reg_detailing_OLS,
  "(2) FE"                = reg_detailing_FE,
  "(3) Extensive (any)"   = reg_ext,
  "(4) Intensive (>0)"    = reg_int
)

dv_row <- data.frame(
  term = "Dependent variable",
  `(1) OLS`             = pretty_var(detailing_variable),
  `(2) FE`              = pretty_var(detailing_variable),
  `(3) Extensive (any)` = pretty_var("Any_Detail"),
  `(4) Intensive (>0)`  = paste0(pretty_var(detailing_variable), " (conditional on >0)"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

add_rows <- data.frame(
  term = c("Physician FE", "Period FE", "Brand dummies", "Era dummies", "Sample", "SEs"),
  `(1) OLS`             = c("No",  "No",  "No", "Yes", "All observations", "Clustered by physician"),
  `(2) FE`              = c("Yes", "Yes", "Yes", "No",  "All observations", "Clustered by physician"),
  `(3) Extensive (any)` = c("Yes", "Yes", "Yes", "No",  "All observations", "Clustered by physician"),
  `(4) Intensive (>0)`  = c("Yes", "Yes", "Yes", "No",  "Detailing > 0 only", "Clustered by physician"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

add_rows <- rbind(dv_row, add_rows)

gof_map <- data.frame(
  raw   = c("nobs", "r.squared", "r2.within"),
  clean = c("Observations", "R-squared", "Within R-squared"),
  fmt   = c(0, 3, 3)
)

ft <- modelsummary(
  models,
  coef_rename = rename_coef,
  coef_omit   = "^\\(Intercept\\)$|^Intercept$|^Constant$",
  gof_map     = gof_map,
  statistic   = "({std.error})",
  stars       = c("*" = .10, "**" = .05, "***" = .01),
  fmt         = 3,
  add_rows    = add_rows,
  output      = "flextable",
  title       = "Determinants of Detailing: OLS, FE, Extensive and Intensive Margins"
)

iv_sd <- sd(df$iv_zip_dj_loo_payment_count, na.rm = TRUE)
iv_sd_fmt <- formatC(iv_sd, format = "f", digits = 2)

footnote_text <- paste0(
  "Notes: The instrument (ZIP leave-one-out payment count) is scaled by its sample standard deviation ",
  "(SD = ", iv_sd_fmt, "). Lagged detailing is constructed as the true t−1 lag (only when Period increments by 1). ",
  "Standard errors clustered by physician."
)

ft <- ft |>
  autofit() |>
  fontsize(size = 10, part = "all") |>
  align(align = "center", part = "all") |>
  align(j = 1, align = "left", part = "all") |>
  bold(part = "header") |>
  flextable::add_footer_lines(values = footnote_text) |>
  flextable::fontsize(size = 9, part = "footer") |>
  flextable::align(align = "left", part = "footer")

doc <- officer::read_docx()
doc <- officer::body_add_par(doc, " ", style = "Normal")
doc <- flextable::body_add_flextable(doc, value = ft)
print(doc, target = file.path(output_path_tables, "Regression_Table_Detailing.docx"))


# ------------------------------------------------------------------------------
# 5.3 Export Empirical Choice Set IV Regression table.
# ------------------------------------------------------------------------------

get_fitstat_num <- function(m, type, field = "stat"){
  out <- tryCatch(fixest::fitstat(m, type = type), error = function(e) NULL)
  if(is.null(out) || length(out) == 0) return(NA_real_)
  
  obj <- if(is.list(out) && !is.null(out[[field]])) out[[field]] else out
  
  v <- unlist(obj, recursive = TRUE, use.names = FALSE)
  v <- suppressWarnings(as.numeric(v))
  v <- v[!is.na(v)]
  
  if(length(v) == 0) NA_real_ else v[1]
}

fmt_num <- function(x, digits = 3){
  x <- as.numeric(x)
  if(length(x) == 0 || all(is.na(x))) "" else formatC(x[1], format = "f", digits = digits)
}

models <- list(
  "(1) Used inside: 2SLS"         = reg_inside_use_2SLS,
  "(2) Used inside: 2SLS + FE"    = reg_inside_use_2SLS_FE,
  "(3) Num products: 2SLS"        = reg_num_inside_2SLS,
  "(4) Num products: 2SLS + FE"   = reg_num_inside_2SLS_FE,
  "(5) Multiple products: 2SLS"   = reg_multiple_inside_2SLS,
  "(6) Multiple products: 2SLS + FE" = reg_multiple_inside_2SLS_FE
)

dv_row <- data.frame(
  term = "Dependent variable",
  `(1) Used inside: 2SLS`            = "Used any inside drug",
  `(2) Used inside: 2SLS + FE`       = "Used any inside drug",
  `(3) Num products: 2SLS`           = "Number of inside drugs used",
  `(4) Num products: 2SLS + FE`      = "Number of inside drugs used",
  `(5) Multiple products: 2SLS`      = "Used >1 inside drug",
  `(6) Multiple products: 2SLS + FE` = "Used >1 inside drug",
  stringsAsFactors = FALSE,
  check.names = FALSE
)

ivW_inside_2sls      <- get_fitstat_num(reg_inside_use_2SLS,          "ivwald1", field = "stat")
ivW_inside_2sls_fe   <- get_fitstat_num(reg_inside_use_2SLS_FE,       "ivwald1", field = "stat")
ivW_num_2sls         <- get_fitstat_num(reg_num_inside_2SLS,          "ivwald1", field = "stat")
ivW_num_2sls_fe      <- get_fitstat_num(reg_num_inside_2SLS_FE,       "ivwald1", field = "stat")
ivW_multi_2sls       <- get_fitstat_num(reg_multiple_inside_2SLS,     "ivwald1", field = "stat")
ivW_multi_2sls_fe    <- get_fitstat_num(reg_multiple_inside_2SLS_FE,  "ivwald1", field = "stat")

wh_inside_2sls       <- get_fitstat_num(reg_inside_use_2SLS,          "wh", field = "p")
wh_inside_2sls_fe    <- get_fitstat_num(reg_inside_use_2SLS_FE,       "wh", field = "p")
wh_num_2sls          <- get_fitstat_num(reg_num_inside_2SLS,          "wh", field = "p")
wh_num_2sls_fe       <- get_fitstat_num(reg_num_inside_2SLS_FE,       "wh", field = "p")
wh_multi_2sls        <- get_fitstat_num(reg_multiple_inside_2SLS,     "wh", field = "p")
wh_multi_2sls_fe     <- get_fitstat_num(reg_multiple_inside_2SLS_FE,  "wh", field = "p")

add_rows <- data.frame(
  term = c(
    "Physician FE",
    "Period FE",
    "SEs",
    "Endogenous",
    "Instrument",
    "1st-stage Wald (cluster)",
    "Wu–Hausman p-val",
    "Sample"
  ),
  `(1) Used inside: 2SLS` = c(
    "No",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_inside_2sls, 1),
    fmt_num(wh_inside_2sls, 3),
    "Physician-periods with valid lags"
  ),
  `(2) Used inside: 2SLS + FE` = c(
    "Yes",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_inside_2sls_fe, 1),
    fmt_num(wh_inside_2sls_fe, 3),
    "Physician-periods with valid lags"
  ),
  `(3) Num products: 2SLS` = c(
    "No",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_num_2sls, 1),
    fmt_num(wh_num_2sls, 3),
    "Physician-periods with valid lags"
  ),
  `(4) Num products: 2SLS + FE` = c(
    "Yes",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_num_2sls_fe, 1),
    fmt_num(wh_num_2sls_fe, 3),
    "Physician-periods with valid lags"
  ),
  `(5) Multiple products: 2SLS` = c(
    "No",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_multi_2sls, 1),
    fmt_num(wh_multi_2sls, 3),
    "Physician-periods with valid lags"
  ),
  `(6) Multiple products: 2SLS + FE` = c(
    "Yes",
    "Yes",
    "Clustered by physician",
    "Total detailing",
    "Sum of ZIP LOO payment count",
    fmt_num(ivW_multi_2sls_fe, 1),
    fmt_num(wh_multi_2sls_fe, 3),
    "Physician-periods with valid lags"
  ),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

add_rows <- rbind(dv_row, add_rows)

gof_map <- data.frame(
  raw   = c("nobs", "r.squared", "r2.within"),
  clean = c("Observations", "R-squared", "Within R-squared"),
  fmt   = c(0, 3, 3)
)

ft <- modelsummary(
  models,
  coef_rename = rename_coef,
  coef_omit   = "^\\(Intercept\\)$|^Intercept$|^Constant$",
  gof_map     = gof_map,
  statistic   = "({std.error})",
  stars       = c("*" = .10, "**" = .05, "***" = .01),
  fmt         = 3,
  add_rows    = add_rows,
  output      = "flextable",
  title       = "Empirical Choice Sets: IV Estimates of Inside Drug Use and Breadth"
)

iv_sd <- sd(df_empirical_choice_sets$total_iv_zip_loo_payment_count, na.rm = TRUE)
iv_sd_fmt <- formatC(iv_sd, format = "f", digits = 2)

footnote_text <- paste0(
  "Notes: The unit of observation is a physician-period, constructed by collapsing the physician-brand-period ",
  "inside-drug regression dataset to the physician-period level. Used any inside drug equals one if the physician ",
  "prescribed any of Invokana, Jardiance, or Farxiga in the period. Number of inside drugs used counts how many ",
  "of these three products had positive prescribing. Used >1 inside drug equals one if the physician used more ",
  "than one inside product. Total detailing is the sum of ", pretty_var(detailing_variable), 
  " across inside products. Total detailing is instrumented using the sum of the ZIP leave-one-out payment-count ",
  "instrument across inside products. The standard deviation of the summed instrument is ", iv_sd_fmt, 
  ". Standard errors clustered by physician."
)

ft <- ft |>
  flextable::autofit() |>
  flextable::fontsize(size = 10, part = "all") |>
  flextable::align(align = "center", part = "all") |>
  flextable::align(j = 1, align = "left", part = "all") |>
  flextable::bold(part = "header") |>
  flextable::add_footer_lines(values = footnote_text) |>
  flextable::fontsize(size = 9, part = "footer") |>
  flextable::align(align = "left", part = "footer")

doc <- officer::read_docx()
doc <- officer::body_add_par(doc, " ", style = "Normal")
doc <- flextable::body_add_flextable(doc, value = ft)

print(
  doc,
  target = file.path(output_path_tables, "Regression_Table_Empirical_Choice_Sets.docx")
)


# ------------------------------------------------------------------------------
# 6. Summary statistics for regression variables.
# ------------------------------------------------------------------------------
all_prescription_vars <- c("Estimated_New_Patients", "Tot_Clms", "Tot_30day_Fills")
all_detailing_vars    <- c("Payment_Count", "Weeks_With_Payment", "Months_With_Payment", "Quarters_With_Payment")

other_vars <- c(
  "iv_zip_dj_loo_payment_count", "DTCA_proxy",
  
  # NEW decomposition
  "used_competitor",
  "lagged_outside_pres",
  
  # Keep if you want backward comparison (otherwise remove)
  # "Lag_Total_Presc_Excl_j_scaled",
  
  "used_last_period", "lag_detailing",
  "Any_Detail",
  
  "flag_endocrinology", "flag_cardio_renal", "flag_primary_care",
  "Is.Sole.Proprietor", "Is.Male",
  
  "era_2018", "era_2019_2020", "era_2021_plus",
  "era",
  "Prscrbr_NPI", "Period", "Brnd_Name"
)

vars_needed <- unique(c(all_prescription_vars, all_detailing_vars, other_vars))
vars_needed <- vars_needed[vars_needed %in% names(df)]

summ_one <- function(x){
  N <- sum(!is.na(x))
  U <- dplyr::n_distinct(x, na.rm = TRUE)
  
  is_num <- is.numeric(x) || is.integer(x)
  
  if(is_num){
    xn <- as.numeric(x)
    tibble::tibble(
      N = N,
      Unique = U,
      Mean = mean(xn, na.rm = TRUE),
      SD = sd(xn, na.rm = TRUE),
      Min = min(xn, na.rm = TRUE),
      P25 = as.numeric(stats::quantile(xn, 0.25, na.rm = TRUE, names = FALSE)),
      Median = stats::median(xn, na.rm = TRUE),
      P75 = as.numeric(stats::quantile(xn, 0.75, na.rm = TRUE, names = FALSE)),
      Max = max(xn, na.rm = TRUE),
      Share_0 = mean(xn == 0, na.rm = TRUE)
    )
  } else {
    tibble::tibble(
      N = N,
      Unique = U,
      Mean = NA_real_,
      SD = NA_real_,
      Min = NA_real_,
      P25 = NA_real_,
      Median = NA_real_,
      P75 = NA_real_,
      Max = NA_real_,
      Share_0 = NA_real_
    )
  }
}

sumstats <- dplyr::bind_rows(lapply(vars_needed, function(v){
  out <- summ_one(df[[v]])
  out <- dplyr::mutate(
    out,
    variable_raw = v,
    variable     = pretty_var(v),
    .before = 1
  )
  out
}))

sumstats_pretty <- sumstats %>%
  dplyr::mutate(
    dplyr::across(c(Mean, SD, Min, P25, Median, P75, Max, Share_0),
                  ~ ifelse(is.na(.x), NA_real_, round(.x, 4)))
  ) %>%
  dplyr::select(variable, variable_raw, dplyr::everything())

print(sumstats_pretty, n = Inf)
write.csv(sumstats_pretty, file.path(output_path_tables, "summary_stats_regression_vars.csv"), row.names = FALSE)


# ------------------------------------------------------------------------------
# 7. Control Functions for Structural Estimation using residuals from Detailing Regressions.
# ------------------------------------------------------------------------------
# Simple level CF from FE first stage.
used_idx_lvl <- obs(reg_detailing_FE)

df_used_lvl <- df[used_idx_lvl, ] %>%
  mutate(
    detail_hat      = fitted(reg_detailing_FE),
    cf_detail_level = .data[[detailing_variable]] - detail_hat # D - f(Z)
  ) %>%
  select(row_id, detail_hat, cf_detail_level)

# Join residuals to main df.
df <- df %>%
  left_join(df_used_lvl, by = "row_id") %>%
  mutate(
    detail_hat      = ifelse(is.na(detail_hat), 0, detail_hat),
    cf_detail_level = ifelse(is.na(cf_detail_level), 0, cf_detail_level)
  )

# Extensive-margin control function.
used_idx_ext <- obs(reg_ext)

df_used_ext <- df[used_idx_ext, ] %>%
  mutate(
    detail_any_hat = fitted(reg_ext),
    cf_detail_ext  = Any_Detail - detail_any_hat # D - f(Z)
  ) %>%
  select(row_id, detail_any_hat, cf_detail_ext)

df <- df %>%
  select(-any_of(c("detail_any_hat", "cf_detail_ext"))) %>%
  left_join(df_used_ext, by = "row_id") %>%
  mutate(
    detail_any_hat = ifelse(is.na(detail_any_hat), 0, detail_any_hat),
    cf_detail_ext  = ifelse(is.na(cf_detail_ext), 0, cf_detail_ext)
  )

# Intensive-margin control function.
df_int_all <- df %>%
  filter(.data[[detailing_variable]] > 0) %>%
  select(row_id, everything())

reg_int <- feols(
  fml_detailing_FE,
  data = df_int_all,
  vcov = ~Prscrbr_NPI
)

used_idx_int <- obs(reg_int)

df_int_used <- df_int_all[used_idx_int, ] %>%
  mutate(
    detail_int_hat = fitted(reg_int),
    cf_detail_int  = .data[[detailing_variable]] - detail_int_hat
  ) %>%
  select(row_id, detail_int_hat, cf_detail_int)

df <- df %>%
  select(-any_of(c("detail_int_hat", "cf_detail_int"))) %>%
  left_join(df_int_used, by = "row_id") %>%
  mutate(
    detail_int_hat = ifelse(is.na(detail_int_hat), 0, detail_int_hat),
    cf_detail_int  = ifelse(is.na(cf_detail_int), 0, cf_detail_int)
  ) %>%
  mutate(
    pos_detail = as.integer(.data[[detailing_variable]] > 0),
    cf_detail_int_active = cf_detail_int * pos_detail
  )


# Check simple linear control function: cf_detail_level.
reg_cf_simple <- feols(
  Inside_Share ~ Weeks_With_Payment + cf_detail_level +
    used_last_period + Lag_Total_Presc_Excl_j_scaled + DTCA_proxy |
    Prscrbr_NPI + Brnd_Name + Period,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_cf_simple)

# Check two-part version (extensive and intensive margin shocks).
df <- df %>%
  mutate(
    pos_detail = as.integer(.data[[detailing_variable]] > 0),
    cf_detail_int_active = cf_detail_int * pos_detail
  )

reg_cf_twopart <- feols(
  Inside_Share ~ Any_Detail + cf_detail_ext +
    Weeks_With_Payment + cf_detail_int_active +
    used_last_period + Lag_Total_Presc_Excl_j_scaled + DTCA_proxy |
    Prscrbr_NPI + Brnd_Name + Period,
  data = df,
  vcov = ~Prscrbr_NPI
)
summary(reg_cf_twopart)


# ------------------------------------------------------------------------------
# 8. Export dataset for structural work after adding Outside rows back 
# ------------------------------------------------------------------------------
sample_keys <- df %>%
  distinct(Prscrbr_NPI, Period)

outside_rows <- Data %>%
  filter(Brnd_Name == "Outside") %>%
  semi_join(sample_keys, by = c("Prscrbr_NPI", "Period"))

# Constructed regression variables to set to 0 for Outside rows.
vars_set_to_zero <- c(
  "Share",
  "Inside_Share",
  "Inside_Presc",
  "lag_detailing",
  "used_last_period",
  "Any_Detail",
  "Lag_Total_Presc_Excl_j_scaled",
  "detail_hat",
  "cf_detail_level",
  "detail_any_hat",
  "cf_detail_ext",
  "detail_int_hat",
  "cf_detail_int",
  "pos_detail",
  "cf_detail_int_active"
)

# Add any zeroed variables that do not yet exist.
for (v in vars_set_to_zero) {
  if (!v %in% names(outside_rows)) {
    outside_rows[[v]] <- 0
  } else {
    outside_rows[[v]] <- 0
  }
}

# Add all remaining columns missing from outside_rows using df as the template.
missing_in_outside <- setdiff(names(df), names(outside_rows))

for (v in missing_in_outside) {
  template <- df[[v]]
  
  if (is.factor(template)) {
    outside_rows[[v]] <- factor(rep(NA_character_, nrow(outside_rows)),
                                levels = levels(template))
  } else if (is.character(template)) {
    outside_rows[[v]] <- rep(NA_character_, nrow(outside_rows))
  } else if (is.integer(template)) {
    outside_rows[[v]] <- rep(NA_integer_, nrow(outside_rows))
  } else if (is.numeric(template)) {
    outside_rows[[v]] <- rep(NA_real_, nrow(outside_rows))
  } else if (is.logical(template)) {
    outside_rows[[v]] <- rep(NA, nrow(outside_rows))
  } else {
    outside_rows[[v]] <- rep(NA, nrow(outside_rows))
  }
}

# Make sure overlapping factor columns use the same levels as df.
common_factor_cols <- intersect(names(df)[sapply(df, is.factor)],
                                names(outside_rows))

for (v in common_factor_cols) {
  outside_rows[[v]] <- factor(as.character(outside_rows[[v]]),
                              levels = levels(df[[v]]))
}

# Align columns and build export dataframe.
outside_rows <- outside_rows %>%
  select(all_of(names(df)))

outside_rows <- outside_rows %>%
  mutate(
    Is.Sole.Proprietor = case_when(
      Is.Sole.Proprietor %in% c("Y", "1", 1) ~ 1L,
      Is.Sole.Proprietor %in% c("N", "0", 0) ~ 0L,
      TRUE ~ NA_integer_
    ),
    Is.Male = case_when(
      Provider.Sex.Code == "M" ~ 1L,
      Provider.Sex.Code == "F" ~ 0L,
      TRUE ~ NA_integer_
    )
  )

df_export <- bind_rows(df, outside_rows) %>%
  arrange(Prscrbr_NPI, Period, Brnd_Name)

write.csv(df_export, file.path(output_path_dataset, "structural_dataset.csv"), row.names = FALSE)


# ------------------------------------------------------------------------------
# A.1 Detailing cross elasticities to show asymmetric / non-logit substitution.
# ------------------------------------------------------------------------------
df_iv <- df %>%
  filter(Brnd_Name %in% drugs) %>%
  mutate(
    # outcome (your df uses Share with capital S)
    Share = ifelse(is.na(Share), 0, Share),
    
    # endogenous own detailing
    own_det = ifelse(is.na(.data[[detailing_variable]]), 0, .data[[detailing_variable]]),
    
    # brand-specific IV must exist for each drug row
    iv_zip_dj_loo_payment_count = ifelse(is.na(iv_zip_dj_loo_payment_count), 0, iv_zip_dj_loo_payment_count),
    
    # other covariates (set to 0 if missing; adjust if you prefer)
    used_last_period              = ifelse(is.na(used_last_period), 0, used_last_period),
    Lag_Total_Presc_Excl_j_scaled = ifelse(is.na(Lag_Total_Presc_Excl_j_scaled), 0, Lag_Total_Presc_Excl_j_scaled),
    DTCA_proxy                    = ifelse(is.na(DTCA_proxy), 0, DTCA_proxy)
  ) %>%
  # physician-year totals of detailing and IV by brand
  group_by(Prscrbr_NPI, Period) %>%
  mutate(
    det_invokana_tot  = sum(ifelse(Brnd_Name == "Invokana",  own_det, 0), na.rm = TRUE),
    det_jardiance_tot = sum(ifelse(Brnd_Name == "Jardiance", own_det, 0), na.rm = TRUE),
    det_farxiga_tot   = sum(ifelse(Brnd_Name == "Farxiga",   own_det, 0), na.rm = TRUE),
    
    iv_invokana_tot   = sum(ifelse(Brnd_Name == "Invokana",  iv_zip_dj_loo_payment_count, 0), na.rm = TRUE),
    iv_jardiance_tot  = sum(ifelse(Brnd_Name == "Jardiance", iv_zip_dj_loo_payment_count, 0), na.rm = TRUE),
    iv_farxiga_tot    = sum(ifelse(Brnd_Name == "Farxiga",   iv_zip_dj_loo_payment_count, 0), na.rm = TRUE)
  ) %>%
  ungroup() %>%
  # pairwise directed spillovers + matching instruments (6-direction matrix)
  mutate(
    # --- endogenous spillover regressors ---
    det_I_to_J = det_invokana_tot  * as.integer(Brnd_Name == "Jardiance"),
    det_I_to_F = det_invokana_tot  * as.integer(Brnd_Name == "Farxiga"),
    
    det_J_to_I = det_jardiance_tot * as.integer(Brnd_Name == "Invokana"),
    det_J_to_F = det_jardiance_tot * as.integer(Brnd_Name == "Farxiga"),
    
    det_F_to_I = det_farxiga_tot   * as.integer(Brnd_Name == "Invokana"),
    det_F_to_J = det_farxiga_tot   * as.integer(Brnd_Name == "Jardiance"),
    
    # --- instruments for spillovers ---
    iv_I_to_J  = iv_invokana_tot   * as.integer(Brnd_Name == "Jardiance"),
    iv_I_to_F  = iv_invokana_tot   * as.integer(Brnd_Name == "Farxiga"),
    
    iv_J_to_I  = iv_jardiance_tot  * as.integer(Brnd_Name == "Invokana"),
    iv_J_to_F  = iv_jardiance_tot  * as.integer(Brnd_Name == "Farxiga"),
    
    iv_F_to_I  = iv_farxiga_tot    * as.integer(Brnd_Name == "Invokana"),
    iv_F_to_J  = iv_farxiga_tot    * as.integer(Brnd_Name == "Jardiance")
  )

# Multi-endogenous 2SLS + FE
# (You can switch FE to Prscrbr_NPI^Brnd_Name + Period if you want physician×brand FE.)
fml_pair_iv <- Share ~
  used_last_period + Lag_Total_Presc_Excl_j_scaled + DTCA_proxy + i(Brnd_Name) |
  Prscrbr_NPI^Brnd_Name + Period |
  own_det + det_I_to_J + det_I_to_F + det_J_to_I + det_J_to_F + det_F_to_I + det_F_to_J ~
  iv_zip_dj_loo_payment_count + iv_I_to_J + iv_I_to_F + iv_J_to_I + iv_J_to_F + iv_F_to_I + iv_F_to_J

reg_pair_iv <- feols(
  fml_pair_iv,
  data = df_iv,
  vcov = ~Prscrbr_NPI
)

summary(reg_pair_iv)

# Table showing cross brand elasticities.
stars <- function(p) {
  ifelse(p < 0.001, "***",
         ifelse(p < 0.01, "**",
                ifelse(p < 0.05, "*",
                       ifelse(p < 0.1, ".", ""))))
}

spill_terms <- c(
  "fit_det_I_to_J","fit_det_I_to_F",
  "fit_det_J_to_I","fit_det_J_to_F",
  "fit_det_F_to_I","fit_det_F_to_J"
)

spill <- broom::tidy(reg_pair_iv) %>%
  filter(term %in% spill_terms) %>%
  mutate(
    From = case_when(
      grepl("^fit_det_I", term) ~ "Invokana",
      grepl("^fit_det_J", term) ~ "Jardiance",
      grepl("^fit_det_F", term) ~ "Farxiga"
    ),
    To = case_when(
      grepl("_to_I$", term) ~ "Invokana",
      grepl("_to_J$", term) ~ "Jardiance",
      grepl("_to_F$", term) ~ "Farxiga"
    ),
    beta = estimate,
    cell = sprintf("%.4f%s (%.4f)", estimate, stars(p.value), std.error)
  ) %>%
  select(From, To, beta, cell)

# ---- (A) Nice 3x3 table: estimate (SE) + stars ----
spill_table_pretty <- tidyr::expand_grid(
  From = c("Invokana", "Jardiance", "Farxiga"),
  To   = c("Invokana", "Jardiance", "Farxiga")
) %>%
  left_join(spill %>% select(From, To, cell), by = c("From", "To")) %>%
  mutate(cell = ifelse(From == To, "—", cell)) %>%
  pivot_wider(names_from = To, values_from = cell) %>%
  arrange(factor(From, levels = c("Invokana", "Jardiance", "Farxiga")))

print(spill_table_pretty)

# ---- (B) Beta-only 3x3 table: numeric coefficients ----
spill_table_beta <- tidyr::expand_grid(
  From = c("Invokana", "Jardiance", "Farxiga"),
  To   = c("Invokana", "Jardiance", "Farxiga")
) %>%
  left_join(spill %>% select(From, To, beta), by = c("From", "To")) %>%
  mutate(beta = ifelse(From == To, NA_real_, beta)) %>%
  pivot_wider(names_from = To, values_from = beta) %>%
  arrange(factor(From, levels = c("Invokana", "Jardiance", "Farxiga")))

print(spill_table_beta)

# ------------------------------------------------------------------------------
# A.2 Detailing event study
# ------------------------------------------------------------------------------
library(dplyr)
library(ggplot2)

df_phys_brand <- Data %>%
  arrange(Prscrbr_NPI, Brnd_Name, Period) %>%
  group_by(Prscrbr_NPI, Brnd_Name) %>%
  mutate(
    t_obs = row_number()
  ) %>%
  ungroup()

event_summary_brand <- df_phys_brand %>%
  group_by(Brnd_Name, t_obs) %>%
  summarise(
    mean_detailing = mean(Weeks_With_Payment, na.rm = TRUE),
    n_obs = n(),
    .groups = "drop"
  )

ggplot(event_summary_brand, aes(x = t_obs, y = mean_detailing, group = Brnd_Name)) +
  geom_line() +
  geom_point() +
  facet_wrap(~ Brnd_Name) +
  labs(
    title = "Brand-specific detailing over physician-brand exposure time",
    x = "Observed physician-brand period number",
    y = "Mean weeks with payment"
  ) +
  theme_minimal()


# Detailing "after first detail" by physician.
first_detail <- Data %>%
  filter(Weeks_With_Payment > 0) %>%
  group_by(Prscrbr_NPI, Brnd_Name) %>%
  summarise(
    first_detail_period = min(Period),
    .groups = "drop"
  )

# Join first-detailing period back to main data
df_after_first_detail <- Data %>%
  inner_join(first_detail, by = c("Prscrbr_NPI", "Brnd_Name")) %>%
  mutate(
    event_time = Period - first_detail_period
  ) %>%
  filter(event_time >= 0)

# Summarize by brand and event time
event_summary_after_detail <- df_after_first_detail %>%
  group_by(Brnd_Name, event_time) %>%
  summarise(
    mean_detailing = mean(Weeks_With_Payment, na.rm = TRUE),
    n_obs = n(),
    n_physicians = n_distinct(Prscrbr_NPI),
    .groups = "drop"
  )

ggplot(event_summary_after_detail,
       aes(x = event_time, y = mean_detailing, group = Brnd_Name)) +
  geom_line() +
  geom_point() +
  facet_wrap(~ Brnd_Name) +
  labs(
    title = "Brand-specific detailing after first detailing",
    x = "Periods since first detailing",
    y = "Mean weeks with payment"
  ) +
  theme_minimal()