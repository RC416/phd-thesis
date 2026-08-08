# ============================================================================
# First script to extract raw data
# ============================================================================
# Extracts prescriptions and payments (detailing) data for select drugs.
# Links payments, prescriptions, and other observables.
# Creates the raw physician-period-drug table used in reduced form analysis.
# Used in "build clean dataset - part 2.R" to make the structural model dataset.
# ============================================================================
library(tidyverse)

# Location of prescription, payments, and NPI data.
prescription_data_dir <- function(year){
  file.path("F:/Prescriptions Dataset", paste0("Medicare_Part_D_Prescribers_by_Provider_and_Drug_", year, ".csv"))
}

payments_data_dir <- function(year){
  file.path("F:/Payments Dataset", paste0("OP_DTL_GNRL_PGYR", year, "_P06302022.csv"))
}

NPPES_data_path = "F:/Payments Dataset/npidata_pfile_20050523-20260111.csv" # location of raw physician NPI file

# Names of key drugs.

# SGLT2 inhibitors.
invokana_drug_names <- c("Invokana","Invokamet","Invokamet XR")
jardiance_drug_names <- c("Jardiance","Synjardy","Synjardy XR","Glyxambi","Trijardy XR")
farxiga_drug_names   <- c("Farxiga","Xigduo XR","Qtern","Qternmet XR")
other_SGLT2_names    <- c("Steglatro","Brenzavvy")

# DPP4 inhibitors.
DPP4_names <- c("Januvia","Onglyza","Tradjenta","Nesina")

# GLP1 agonists.
GLP1_names <- c("Byetta","Bydureon","Victoza","Trulicity", "Ozempic","Rybelsus","Adlyxin","Tanzeum")

# All other significant diabetes drugs.
all_other_diabetes_drugs <- c(
  # Metformin
  "Metformin","Glucophage","Glumetza","Fortamet","Riomet",
  # Sulfonylureas
  "Glipizide","Glimepiride","Glyburide","Diabeta","Micronase","Amaryl",
  # TZDs
  "Actos","Pioglitazone","Avandia","Rosiglitazone",
  # Meglitinides
  "Prandin","Repaglinide","Starlix","Nateglinide",
  # Alpha-glucosidase inhibitors
  "Precose","Acarbose","Glyset","Miglitol",
  # Amylin analog
  "Symlin","Pramlintide",
  # Insulins – Basal
  "Lantus","Basaglar","Levemir","Tresiba",
  # Insulins – Rapid / Short acting
  "Humalog","Novolog","Apidra","Humulin","Novolin"
)

# Diabetes-only (excludes metformin, TZDs, alpha-glucosidase inhibitors).
other_diabetes_only_drugs <- c(
  # Sulfonylureas
  "Glipizide","Glimepiride","Glyburide","Diabeta","Micronase","Amaryl",
  # Meglitinides
  "Prandin","Repaglinide","Starlix","Nateglinide",
  # Amylin analog
  "Symlin","Pramlintide",
  # Insulins – Basal
  "Lantus","Basaglar","Levemir","Tresiba",
  # Insulins – Rapid / Short acting
  "Humalog","Novolog","Apidra","Humulin","Novolin"
)

# Distinguish inside/outside drugs. Inside drugs have detailing + combo product treatment.
inside_groups <- list(
  Invokana  = invokana_drug_names,
  Jardiance = jardiance_drug_names,
  Farxiga   = farxiga_drug_names)

outside_drug_names <- c(other_SGLT2_names, DPP4_names, GLP1_names, other_diabetes_only_drugs)

# Mapping of drug name in the data to group (parent molecule) and inside/outside status.
drug_map_inside <- purrr::imap_dfr(inside_groups, ~{
  tibble(drug_key = tolower(.x),
         Drug_Group = .y,
         is_inside = TRUE)
})

drug_map_outside <- tibble(
  drug_key = tolower(unlist(outside_drug_names)),
  Drug_Group = unlist(outside_drug_names),
  is_inside = FALSE
)

# Final mapping: raw name -> drug group -> inside/outside
drug_map <- bind_rows(drug_map_inside, drug_map_outside) %>%
  distinct(drug_key, .keep_all = TRUE)

years <- 2015:2022
Main_Table <- tibble()

# ------------------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------------------
# Process drug names to all for "contains" type matching.
make_match_key <- function(x){
  x2 <- tolower(trimws(as.character(x)))
  x2 <- gsub("[^a-z0-9 ]", " ", x2)
  x2 <- gsub("\\s+", " ", x2)
  
  first <- sub("^([a-z0-9]+).*", "\\1", x2)
  
  has_xr <- grepl("\\bxr\\b", x2)
  has_er <- grepl("\\ber\\b", x2)
  
  ifelse(has_xr, paste(first, "xr"),
         ifelse(has_er, paste(first, "er"), first))
}

# Rename payments columns that change between years.
rename_if_present <- function(df, old, new) {
  if (old %in% names(df) && !(new %in% names(df))) {
    df <- dplyr::rename(df, !!new := all_of(old))
  }
  df
}

standardize_payments_cols <- function(df) {
  # Covered recipient fields (older naming) -> your standardized naming
  df <- rename_if_present(df, "Covered_Recipient_NPI",            "Physician_NPI")
  df <- rename_if_present(df, "Covered_Recipient_First_Name",     "Physician_First_Name")
  df <- rename_if_present(df, "Covered_Recipient_Last_Name",      "Physician_Last_Name")
  df <- rename_if_present(df, "Covered_Recipient_Specialty_1",    "Physician_Specialty")
  
  # Drug columns (some years use the long “Name_of_Drug...” labels)
  df <- rename_if_present(df, "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_1",
                          "Name_of_Associated_Covered_Drug_or_Biological1")
  df <- rename_if_present(df, "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_2",
                          "Name_of_Associated_Covered_Drug_or_Biological2")
  df <- rename_if_present(df, "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_3",
                          "Name_of_Associated_Covered_Drug_or_Biological3")
  df <- rename_if_present(df, "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_4",
                          "Name_of_Associated_Covered_Drug_or_Biological4")
  df <- rename_if_present(df, "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_5",
                          "Name_of_Associated_Covered_Drug_or_Biological5")
  df
} 

# ------------------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------------------
for (year in years){
  
  message("Year: ", year)
  
  # 1. Prescription data.
  raw_prescriptions <- read.csv(prescription_data_dir(year), encoding="UTF-8") 
  
  # Process the data and then split for the brand/generic stack.
  processed_base <- raw_prescriptions %>%
    mutate(
      Tot_Clms        = suppressWarnings(as.numeric(Tot_Clms)),
      Tot_30day_Fills = suppressWarnings(as.numeric(Tot_30day_Fills)),
      Tot_Day_Suply   = suppressWarnings(as.numeric(Tot_Day_Suply)),
      Tot_Drug_Cst    = suppressWarnings(as.numeric(Tot_Drug_Cst)),
      Prscrbr_NPI     = suppressWarnings(as.numeric(Prscrbr_NPI)),
      year            = year,
      brnd_std        = tolower(trimws(as.character(Brnd_Name))),
      gnrc_std        = tolower(trimws(as.character(Gnrc_Name)))
    )
  
  # Stack brand and generic names so we catch the drug regardless of how it's listed
  year_prescriptions <- bind_rows(
    processed_base %>% select(Prscrbr_NPI, Prscrbr_Type, year, starts_with("Tot_"), drug_key = brnd_std),
    processed_base %>% select(Prscrbr_NPI, Prscrbr_Type, year, starts_with("Tot_"), drug_key = gnrc_std)
  ) %>%
    filter(!is.na(drug_key) & drug_key != "") %>%
    mutate(match_key = make_match_key(drug_key)) %>%
    inner_join(
      drug_map %>%
        mutate(match_key = make_match_key(drug_key)) %>%
        select(-drug_key),
      by = "match_key"
    ) %>%
    group_by(Prscrbr_NPI, Drug_Group, is_inside, year) %>%
    summarise(
      Prscrbr_Type = dplyr::first(Prscrbr_Type),
      across(starts_with("Tot_"), ~sum(.x, na.rm = TRUE)),
      .groups = "drop"
    )
  
  # Cleanup to free up RAM
  rm(raw_prescriptions, processed_base)
  gc()
  
  
  # 2. Payments data.
  raw_payments = read.csv(payments_data_dir(year))
  raw_payments <- standardize_payments_cols(raw_payments)
  
  # Relevant columns.
  detailing_payment_types <- c("Food and Beverage")
  
  # Columns that are static per physician (we want to keep the first value found)
  attribute_cols <- c("Physician_First_Name", "Physician_Last_Name", "Physician_Specialty")
  
  # Columns containing drug names
  drug_cols <- c("Name_of_Associated_Covered_Drug_or_Biological1",
                 "Name_of_Associated_Covered_Drug_or_Biological2",
                 "Name_of_Associated_Covered_Drug_or_Biological3",
                 "Name_of_Associated_Covered_Drug_or_Biological4",
                 "Name_of_Associated_Covered_Drug_or_Biological5")
  
  drug_cols_present <- intersect(drug_cols, names(raw_payments))
  
  # Process Payments with week/month/quarter presence
  payment_date_col <- "Date_of_Payment"
  year_payments <- raw_payments %>%
    
    # Filter i: Keep only detailing payments.
    filter(Nature_of_Payment_or_Transfer_of_Value %in% detailing_payment_types) %>%
    
    # Select relevant columns (include the payment date column!)
    select(
      Physician_NPI, all_of(attribute_cols),
      Total_Amount_of_Payment_USDollars,
      Number_of_Payments_Included_in_Total_Amount,
      payment_date_col,
      any_of(drug_cols_present)
    ) %>%
    
    # Pivot longer to check every drug column (Drug1..Drug5)
    pivot_longer(
      cols = all_of(drug_cols_present),
      values_to = "drug_raw_name",
      values_drop_na = TRUE
    ) %>%
    
    # Standardize drug name for joining
    mutate(
      drug_key = tolower(trimws(as.character(drug_raw_name))),
      pay_date = as.Date(.data[[payment_date_col]], format="%m/%d/%Y")
    ) %>%
    filter(drug_key != "", !is.na(pay_date)) %>%
    
    # Join with your master drug_map (brings in Drug_Group and is_inside)
    inner_join(drug_map, by = "drug_key") %>%
    
    # Create time bins
    mutate(
      week_id    = as.integer(strftime(pay_date, format = "%V")),          # ISO week 01-53
      month_id   = as.integer(strftime(pay_date, format = "%m")),          # 1-12
      quarter_id = ((month_id - 1) %/% 3) + 1                              # 1-4
    ) %>%
    
    # KEY STEP: unique presence by week (prevents multiple payments in same week inflating counts)
    group_by(Physician_NPI, Drug_Group, is_inside, week_id) %>%
    summarise(
      Payment_Value_wk = sum(Total_Amount_of_Payment_USDollars, na.rm = TRUE),
      Payment_Count_wk = sum(Number_of_Payments_Included_in_Total_Amount, na.rm = TRUE),
      month_id   = first(month_id),
      quarter_id = first(quarter_id),
      across(all_of(attribute_cols), ~first(.)),
      .groups = "drop"
    ) %>%
    
    # Collapse weeks -> physician-drug-year summary
    group_by(Physician_NPI, Drug_Group, is_inside) %>%
    summarise(
      Payment_Value = sum(Payment_Value_wk, na.rm = TRUE),
      Payment_Count = sum(Payment_Count_wk, na.rm = TRUE),
      
      Weeks_With_Payment    = n_distinct(week_id),
      Months_With_Payment   = n_distinct(month_id),
      Quarters_With_Payment = n_distinct(quarter_id),
      
      across(all_of(attribute_cols), ~first(.)),
      .groups = "drop"
    ) %>%
    mutate(year = year)
  
  # 3. Combine payments and prescriptions.
  year_panel <- full_join(
    year_prescriptions,
    year_payments,
    by = c("Prscrbr_NPI" = "Physician_NPI", "Drug_Group", "is_inside")
  ) %>%
    mutate(
      # Combine specialty columns
      Physician_Specialty = dplyr::coalesce(Physician_Specialty, Prscrbr_Type),
      
      across(c(Payment_Value, Payment_Count,
               Weeks_With_Payment, Months_With_Payment, Quarters_With_Payment,
               Tot_Clms, Tot_30day_Fills, Tot_Drug_Cst), ~replace_na(.x, 0)),
      
      Period = year
    ) %>%
    select(-any_of(c("Prscrbr_Type"))) %>%  # drop duplicate column
    filter(!is.na(Prscrbr_NPI)) %>%
    select(-any_of(c("year.x", "year.y")))
  
  # Add to main table.
  Main_Table <- bind_rows(Main_Table, year_panel)
  
  # Clean up memory for next iteration
  rm(year_payments, year_prescriptions, year_panel)
  gc()
}

# Save/export main table.
write.csv(Main_Table, "main_table_raw.csv", row.names = FALSE)
  
# ------------------------------------------------------------------------------
# 5. Final edits to main table.
# ------------------------------------------------------------------------------
# Load final table.
Main_Table <- read.csv(file.path(getwd(), "main_table_raw.csv"))

# A. Remove NPIs linked to organizations, not individual physicians.
NPPES_data <- read.csv(NPPES_data_path)

# Join to main table and keep key observables.
tmp2 <- Main_Table %>%
  left_join(
    NPPES_data %>%
      select(
        NPI,
        `Entity.Type.Code`,
        `Provider.Sex.Code`,
        `Is.Sole.Proprietor`,
        State = `Provider.Business.Practice.Location.Address.State.Name`,
        Zip_Code = `Provider.Business.Practice.Location.Address.Postal.Code`
      ),
    by = c("Prscrbr_NPI" = "NPI")
  )

# Drop NPIs associated with organizations (not individuals, ~2% of observations).
tmp3 <- tmp2 %>%
  filter(Entity.Type.Code == 1)

Main_Table <- tmp3

# Save updated main table.
main_table_path = file.path(getwd(), "main_table.csv")
write.csv(Main_Table, main_table_path, row.names=FALSE)