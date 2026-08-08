# ============================================================================
# Run after the script "build clean dataset - part 1.R"
# ============================================================================
# Takes the "main table.csv" file and prepares it for use in structural model.
#     - aggregate prescription and detailing by physician-period-drug
#     - adds additional drug observables; marketing, study readouts
#     - cleans up and fills in missing zeros
# ============================================================================

# Packages
library(dplyr)
library(tidyr)
library(purrr)
library(tibble)
library(stringr)
library(data.table)
library(Rcpp)

# File locations
output_file_name = "clean_dataset.csv"

# Load main data table.
setwd(dirname(rstudioapi::getSourceEditorContext()$path)) # sets working directory to location of this script
Data <- read.csv("main_table.csv")

# Setup.
Data[is.na(Data)] <- 0 # zero out any NA values
Data <- rename(Data, Brnd_Name = Drug_Group)

# ------------------------------------------------------------------------------
# 1. Group and label outside drugs.
# ------------------------------------------------------------------------------
inside_drugs  <- c("Invokana", "Jardiance", "Farxiga")
sum_columns   <- c("Tot_Clms", "Tot_30day_Fills", "Payment_Count", "Tot_Drug_Cst",
                   "Weeks_With_Payment", "Months_With_Payment","Quarters_With_Payment")
first_columns <- c("Physician_Specialty", "Provider.Sex.Code", "Is.Sole.Proprietor", "State", "Zip_Code")

keep_cols <- c("Prscrbr_NPI", "Brnd_Name", "Period", sum_columns, first_columns)

inside_df <- Data %>%
  filter(Brnd_Name %in% inside_drugs) %>%
  select(all_of(keep_cols))

outside_collapsed <- Data %>%
  filter(!Brnd_Name %in% inside_drugs) %>%
  group_by(Prscrbr_NPI, Period) %>%
  summarise(
    Brnd_Name = "Outside",
    across(all_of(sum_columns), ~ sum(.x, na.rm = TRUE)),
    across(all_of(first_columns), ~ dplyr::first(.x)),
    .groups = "drop"
  ) %>%
  select(all_of(keep_cols))   # enforce exact columns + order

df1 <- bind_rows(inside_df, outside_collapsed)

# ------------------------------------------------------------------------------
# 2. Fill-in zeros to make full panel.
# ------------------------------------------------------------------------------
brands <- sort(unique(df1$Brnd_Name))

const_cols <- c("Physician_Specialty", "Provider.Sex.Code", "Is.Sole.Proprietor", "State", "Zip_Code")

df2 <- df1 %>%
  filter(Brnd_Name %in% brands) %>%
  
  # Mark rows that already existed before completing the panel
  mutate(.row_existed = 1L) %>%
  
  complete(
    Prscrbr_NPI,
    Period,
    Brnd_Name = brands,
    fill = list(
      Tot_Clms = 0,
      Tot_30day_Fills = 0,
      Payment_Count = 0,
      Tot_Drug_Cst = 0,
      Weeks_With_Payment = 0,
      Months_With_Payment = 0,
      Quarters_With_Payment = 0
    )
  ) %>%
  
  # Rows created by complete() will have NA in .row_existed
  mutate(Filled_in_Row = if_else(is.na(.row_existed), 1L, 0L)) %>%
  select(-.row_existed) %>%
  
  group_by(Prscrbr_NPI) %>%
  fill(all_of(const_cols), .direction = "downup") %>%
  ungroup()

# ------------------------------------------------------------------------------
# 3. Physician specialty: flag specialists and remove those who don't treat diabetes
# ------------------------------------------------------------------------------
# Specialties / provider types that are very unlikely to be outpatient SGLT2 prescribers
exclude_sglt2_regex <- str_c(
  c(
    # Dentistry / oral
    "dentist", "dental", "orthodont", "endodont", "periodont", "prosthodont",
    "oral\\s*(and|&)\\s*maxillofacial", "orofacial", "maxillofacial",
    
    # Optometry (keep ophthalmology IN unless you explicitly want to drop it)
    "optometr", "optician", "eye and vision services providers",
    
    # Radiology / nuclear / imaging / pathology / lab
    "radiolog", "nuclear medicine", "diagnostic imaging", "diagnostic neuroimaging",
    "interventional radiology", "neuroradiolog",
    "patholog", "cytopatholog", "dermatopatholog", "neuropatholog",
    "blood banking", "transfusion medicine", "laborator", "clinical medical laboratory",
    
    # Anesthesia / peri-op (and CRNA)
    "anesthes", "crna", "nurse anesthetist", "anesthesiologist assistant",
    
    # Surgery-heavy (not typical outpatient diabetes med managers)
    "surgery", "surgical", "neurosurgery", "neurological surgery",
    "orthopaedic", "orthopedic", "hand surgery", "thoracic surgery", "cardiac surgery",
    "vascular surgery", "colon & rectal", "colorectal", "transplant surgery",
    "plastic and reconstructive", "trauma surgery",
    
    # Acute/inpatient focused (rarely writing chronic outpatient SGLT2)
    "emergency medicine", "emergency medical", "hospitalist",
    "critical care", "intensiv", "hospice", "palliative",
    
    # Behavioral / social services
    "psycholog", "social worker", "licensed clinical social worker",
    "marriage & family therapist", "counselor", "behavioral health",
    
    # Chiropractic / alternative
    "chiropract", "naturopath", "acupunct", "homeopath", "integrative medicine",
    
    # EMT / attendants / non-clinician roles
    "emergency medical technician", "paramedic", "response attendant",
    "adult companion", "community health worker", "driver", "contractor", "chore provider",
    "doula",
    
    # Facility / org types (not clinician specialties)
    "clinic/center", "clinic or group practice", "multispecialty clinic",
    "group\\|multi-specialty", "group\\|single specialty",
    "hospital", "skilled nursing facility", "snf", "rehabilitation agency",
    "managed care organizations", "preferred provider organization", "point of service",
    "health maintenance organization", "exclusive provider organization",
    "durable medical equipment",
    
    # Student / training
    "student in an organized health care education", "student, health care",
    
    # Unknown / blank junk codes
    "^\\s*$", "undefined physician type", "unknown physician specialty", "unknown supplier/provider specialty"
  ),
  collapse = "|"
)

# Filter out these physicians.
exclude_npis <- df2 %>%
  mutate(
    specialty_lc = str_to_lower(coalesce(Physician_Specialty, "")),
    exclude_row  = str_detect(specialty_lc, exclude_sglt2_regex)
  ) %>%
  group_by(Prscrbr_NPI) %>%
  summarise(exclude_all = all(exclude_row, na.rm = TRUE), .groups = "drop") %>%
  filter(exclude_all) %>%
  select(Prscrbr_NPI)

df3 <- df2 %>% anti_join(exclude_npis, by = "Prscrbr_NPI")


# Flags for endocrinologists, cardio/renal specialists, and primary care.
phys_spec_flags <- df3 %>%
  mutate(
    spec_clean = str_squish(str_to_lower(as.character(Physician_Specialty)))
  ) %>%
  group_by(Prscrbr_NPI) %>%
  summarise(
    # Endocrinology (include common taxonomy-string variants + peds endo)
    flag_endocrinology = as.integer(any(spec_clean %in% c(
      "endocrinology",
      "allopathic & osteopathic physicians|internal medicine|endocrinology, diabetes & metabolism",
      "allopathic & osteopathic physicians|pediatrics|pediatric endocrinology"
    ), na.rm = TRUE)),
    
    # Cardio/renal (include taxonomy-string variants + electrophys + congenital)
    flag_cardio_renal  = as.integer(any(spec_clean %in% c(
      # cardiology family
      "cardiology",
      "cardiovascular disease (cardiology)",
      "allopathic & osteopathic physicians|internal medicine|cardiovascular disease",
      "interventional cardiology",
      "allopathic & osteopathic physicians|internal medicine|interventional cardiology",
      "advanced heart failure and transplant cardiology",
      "allopathic & osteopathic physicians|internal medicine|advanced heart failure and transplant cardiology",
      "clinical cardiac electrophysiology",
      "cardiac electrophysiology",
      "clinical cardiatric electrophysiology",
      "allopathic & osteopathic physicians|internal medicine|clinical cardiac electrophysiology",
      "adult congenital heart disease",
      "allopathic & osteopathic physicians|internal medicine|adult congenital heart disease",
      "allopathic & osteopathic physicians|nuclear medicine|nuclear cardiology",
      
      # renal / vascular
      "nephrology",
      "allopathic & osteopathic physicians|internal medicine|nephrology",
      "peripheral vascular disease",
      "allopathic & osteopathic physicians|phlebology",
      "phlebology",
      "vascular surgery"  # optional: keep here if you want “vascular” in the cardio/renal bucket
    ), na.rm = TRUE)),
    
    # Primary care / generalist prescribers (include taxonomy-string variants + geriatrics + hospitalist if desired)
    flag_primary_care  = as.integer(any(spec_clean %in% c(
      "family practice",
      "family medicine",
      "allopathic & osteopathic physicians|family medicine",
      "allopathic & osteopathic physicians|family medicine|adult medicine",
      "general practice",
      "allopathic & osteopathic physicians|general practice",
      "internal medicine",
      "allopathic & osteopathic physicians|internal medicine",
      "geriatric medicine",
      "allopathic & osteopathic physicians|internal medicine|geriatric medicine",
      "allopathic & osteopathic physicians|family medicine|geriatric medicine",
      "hospitalist",
      "allopathic & osteopathic physicians|hospitalist"
    ), na.rm = TRUE)),
    
    .groups = "drop"
  )

df3 <- df3 %>%
  left_join(phys_spec_flags, by = "Prscrbr_NPI", relationship = "many-to-one")

# ------------------------------------------------------------------------------
# 4. Create DTCA exposure proxy variable (1-year lagged Google Trends).
# ------------------------------------------------------------------------------
# Get patient exposure (count) percentile for each physician and add to main table.
phys_total_clms <- df3 %>%
  group_by(Prscrbr_NPI) %>%
  summarise(
    Tot_Clms_All = sum(Tot_Clms, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  mutate(
    Prscrbr_Pctl = percent_rank(Tot_Clms_All)
  )

df3 <- df3 %>%
  left_join(
    phys_total_clms %>% select(Prscrbr_NPI, Tot_Clms_All, Prscrbr_Pctl),
    by = "Prscrbr_NPI"
  )

# Get Google Trends data for each state-period-drug and match to physician's
# state-period using a 1-year lag: Period t gets Trends from t-1.
Google_Trends <- read.csv("3 - Google Trends Dataset//Google trends data.csv")

google_trends_clean <- Google_Trends %>%
  transmute(
    term_key  = str_squish(str_to_lower(as.character(term))),
    state_key = str_squish(str_to_upper(as.character(state))),
    year_key  = as.integer(year),
    adjusted_hits_full
  )

df4 <- df3 %>%
  mutate(
    term_key  = str_squish(str_to_lower(as.character(Brnd_Name))),
    state_key = str_squish(str_to_upper(as.character(State))),
    year_key  = as.integer(Period) - 1   # 1-year lag
  ) %>%
  left_join(
    google_trends_clean,
    by = c("term_key", "state_key", "year_key")
  ) %>%
  select(-term_key, -state_key, -year_key)

# Create DTCA proxy: (physician patient exposure) x (lagged search interest)
df5 <- df4 %>%
  mutate(
    DTCA_proxy = Prscrbr_Pctl * adjusted_hits_full
  ) %>%
  select(-adjusted_hits_full, -Prscrbr_Pctl)

# Fill in 0s for:
# 1) 2015 observations, since no 2014 Trends data are being used
# 2) Outside option
# 3) any unmatched/missing values
df5 <- df5 %>%
  mutate(
    DTCA_proxy = if_else(as.integer(Period) == 2015, 0, DTCA_proxy),
    DTCA_proxy = if_else(Brnd_Name == "Outside", 0, DTCA_proxy),
    DTCA_proxy = replace_na(DTCA_proxy, 0)
  )

# Multiply by arbitrary factor for cleaner coefficients.
df5 <- df5 %>%
  mutate(
    DTCA_proxy = DTCA_proxy * 0.1
  )

# ------------------------------------------------------------------------------
# 5. Add other drug observables: eras indicator
# ------------------------------------------------------------------------------
# Indicator for eras defined by new studies, FDA label updates, and guidelines.
df6 <- df5 %>%
  mutate(
    era_2016_2017 = as.integer(Period %in% c(2016, 2017)),
    era_2018 = as.integer(Period %in% c(2018)),
    era_2019_2020 = as.integer(Period %in% c(2019, 2020)),
    era_2021_plus = as.integer(Period >= 2021)
  )


# ------------------------------------------------------------------------------
# 6. Estimate new prescriptions from raw claims observations.
# ------------------------------------------------------------------------------
claims_column <- "Tot_30day_Fills"
K <- 12 # number of subperiods ex. 12 months in year
twelve_month_persistence <- c(0.40, 0.40, 0.40, 0.40) # Invokana, Jard, Far, outside

# Create new table and column.
df7 <- as.data.table(copy(df6))
df7[, Raw_Prescriptions := get(claims_column)]
setorder(df7, Prscrbr_NPI, Brnd_Name, Period)

# Precalculate key parameters for each drug.
params <- data.table(Brnd_Name = c(inside_drugs, "Outside"), j = seq_along(c(inside_drugs, "Outside")))
params[, rho := twelve_month_persistence^(1/12)]
params[, A := (1 - rho^K) / (1 - rho)]
params[, D := (rho / K) * (1 - rho^K) / (1 - rho)]
params[, B := (1 / (1 - rho)) * (1 - D)]
# rho: monthly continuation probability
# A: expected number of new refills for a patient from previous period
# D: probability of new patient continuing treatment to next period
# B: expected total prescriptions per new patient in current period

# Choice count threshold (used in structural model to address censoring).
max_total_claims_censored = 10.0
max_claims_to_30day_fills_ratio = 3.0
(max_total_claims_censored*max_claims_to_30day_fills_ratio) / params$B[1] # 6.4

# Fast C++ function:
# Takes vector R of observed total prescriptions and calculates estimated new patients.
cppFunction('
NumericVector calc_patients_cpp(NumericVector R, double A, double B, 
                                double D, double rhoK, String drug) {
  int n = R.size();
  NumericVector NewPatients(n);
  double S_prev = 0.0;
  
  // Initialization logic: check for NA in the first element
  double R0 = R[0];
  if (NumericVector::is_na(R0)) R0 = 0.0;

  if (drug != "Outside") {
    double N0 = R0 / B;
    S_prev = D * N0;
  } else {
    double N0 = R0 / (A * (D / (1.0 - rhoK)) + B);
    S_prev = (D / (1.0 - rhoK)) * N0;
  }
  
  // High-speed recursive loop
  for(int t = 0; t < n; ++t) {
    double current_R = R[t];
    double Nt = (current_R - A * S_prev) / B;
    
    // Enforce non-negativity and finite checks
    if (Nt < 0) {Nt = 0.0;}
    
    // Record patient estimate and update stock
    NewPatients[t] = Nt;
    S_prev = rhoK * S_prev + D * Nt;
  }
  
  return NewPatients;
}')

# 1. Join params to main table to make them accessible.
df7 <- params[df7, on = "Brnd_Name"]

# 2. Run the grouped calculation
# Use "by =.()" to pass the Raw_Prescriptions vector for each group
df7[, Estimated_New_Patients := calc_patients_cpp(
  R = Raw_Prescriptions, 
  A = A[1], 
  B = B[1], 
  D = D[1], 
  rhoK = rho[1]^K, 
  drug = Brnd_Name[1]
), by = .(Prscrbr_NPI, Brnd_Name)]

# Remove unneeded columns.
df7 <- df7 %>%
  select(-j, -rho, -A, -D, -B)


# ------------------------------------------------------------------------------
# 7. Detailing cost-shifter instrument.
# ------------------------------------------------------------------------------
df8 <- as.data.table(copy(df7))

# Standardize to 5-digit ZIP (character)
df8[, Zip5 := substr(as.character(Zip_Code), 1, 5)]
df8[Zip5 %in% c("", "NA", "0"), Zip5 := NA_character_]

# ZIP × drug × year total detailing intensity (Payment_Count)
df8[, zip_dj_total_payment_count := sum(Payment_Count, na.rm = TRUE),
    by = .(Zip5, Brnd_Name, Period)]

# Leave-one-out instrument: total minus own
df8[, iv_zip_dj_loo_payment_count := zip_dj_total_payment_count - Payment_Count]

# If ZIP is missing, instrument should be NA (not 0)
df8[is.na(Zip5), `:=`(
  zip_dj_total_payment_count = NA_real_,
  iv_zip_dj_loo_payment_count = NA_real_
)]

df8[, zip_dj_total_payment_count := NULL]


# ------------------------------------------------------------------------------
# 8. Export final table.
# ------------------------------------------------------------------------------
write.csv(df8, file = output_file_name, row.names = FALSE)