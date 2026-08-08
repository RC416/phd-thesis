# ------------------------------------------------------------------------------
# Pulls Google Trends data on drug search terms.
# 
# Relative search intensity in US averaged over each year.
# Adjusted upwards/downwards based on relative intensity between states.
# Initially used state-level trends but this data is missing for many states.
# More detail on key variables at the end.
# ------------------------------------------------------------------------------
library(gtrendsR)
library(dplyr)
library(purrr)
library(tidyr)
library(stringr)
library(lubridate)
library(readr)
library(rstudioapi)
library(ggplot2)

# Output file location.
setwd(dirname(rstudioapi::getSourceEditorContext()$path))
output_file_name <- "3 - Google Trends Dataset//Google trends data.csv"

terms <- c("Jardiance", "Farxiga", "Invokana")
years <- 2015:2022
time_window <- "2015-01-01 2022-12-31"

# US states + DC (2-letter USPS)
state_codes <- c(
  "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
  "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
  "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
  "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
  "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY","DC"
)

geo_states <- paste0("US-", state_codes)

# --- helper: safe numeric conversion for hits (sometimes "<1")
hits_to_num <- function(x) {
  x <- as.character(x)
  x[x == "<1"] <- "0"
  suppressWarnings(as.numeric(x))
}

# ------------------------------------------------------------------------------
# 1) Pull weekly series for ALL terms jointly for.
# ------------------------------------------------------------------------------
# --- pull weekly series for ALL terms jointly for the US, then aggregate annual
get_us_annual_multiterm <- function(terms, time = time_window, sleep_s = 1.5) {
  Sys.sleep(sleep_s)
  
  gt <- tryCatch(
    gtrends(keyword = terms, geo = "US", time = time),
    error = function(e) NULL
  )
  
  if (is.null(gt) || is.null(gt$interest_over_time) || nrow(gt$interest_over_time) == 0) {
    return(tibble(term = character(), year = integer(),
                  hits_mean = numeric(), hits_sum = numeric(), n_weeks = integer()))
  }
  
  gt$interest_over_time %>%
    transmute(
      term = as.character(keyword),
      date = as.Date(date),
      hits = hits_to_num(hits)
    ) %>%
    mutate(year = year(date)) %>%
    filter(year %in% years) %>%
    group_by(term, year) %>%
    summarise(
      hits_mean = mean(hits, na.rm = TRUE),
      hits_sum  = sum(hits, na.rm = TRUE),
      n_weeks   = sum(!is.na(hits)),
      .groups = "drop"
    )
}

# Pull once (national)
us_annual <- get_us_annual_multiterm(terms = terms, sleep_s = 2.0)

# Balanced national panel (term x year), fill missing with 0
us_annual_balanced <- expand_grid(term = terms, year = years) %>%
  left_join(us_annual, by = c("term","year")) %>%
  mutate(
    hits_mean = replace_na(hits_mean, 0),
    hits_sum  = replace_na(hits_sum,  0),
    n_weeks   = replace_na(n_weeks,   0)
  )

# Replicate national annual series to every state.
annual_balanced <- expand_grid(term = terms, state = state_codes, year = years) %>%
  left_join(us_annual_balanced, by = c("term","year"))

# ------------------------------------------------------------------------------
# 2) Pull full-period "interest by subregion" (state comparison) for each term
# ------------------------------------------------------------------------------
# Map full state names to abbreviations (plus DC)
state_map <- tibble(location = state.name, state = state.abb) %>%
  bind_rows(tibble(location = "District of Columbia", state = "DC"))

get_subregion_fullperiod <- function(term, time = time_window, sleep_s = 1.5) {
  Sys.sleep(sleep_s)
  
  gt <- tryCatch(
    gtrends(keyword = term, geo = "US", time = time),
    error = function(e) NULL
  )
  
  if (is.null(gt) || is.null(gt$interest_by_region) || nrow(gt$interest_by_region) == 0) {
    return(tibble(term = term, state = character(), hits_region_full = numeric()))
  }
  
  gt$interest_by_region %>%
    as_tibble() %>%
    transmute(
      term = term,
      location = as.character(location),
      hits_region_full = hits_to_num(hits)
    ) %>%
    left_join(state_map, by = "location") %>%
    filter(!is.na(state)) %>%
    select(term, state, hits_region_full)
}

state_region_full_raw <- map_dfr(terms, ~get_subregion_fullperiod(.x, sleep_s = 2.0))

# Balance to your current state_codes (CA/NY for testing; use full 51 when ready)
state_region_full <- expand_grid(term = terms, state = state_codes) %>%
  left_join(state_region_full_raw, by = c("term","state")) %>%
  mutate(hits_region_full = replace_na(hits_region_full, 0))


# ------------------------------------------------------------------------------
# 3) Merge the comparison data + build a weight + adjusted series
# ------------------------------------------------------------------------------
annual_with_statecomp <- annual_balanced %>%
  left_join(state_region_full, by = c("term","state")) %>%
  group_by(term) %>%
  mutate(
    mean_hits_region_full = mean(hits_region_full, na.rm = TRUE),
    w_state_full = ifelse(mean_hits_region_full == 0, 1, hits_region_full / mean_hits_region_full),
    adjusted_hits_full = hits_mean * w_state_full
  ) %>%
  ungroup()

# Save to csv file.
write.csv(annual_with_statecomp, file = output_file_name, row.names = FALSE)

# Plot data for a given state.
state = "NY"

plot_state_hits <- function(annual_with_statecomp, state_in = state) {
  df <- annual_with_statecomp %>%
    filter(state == state_in) %>%
    arrange(term, year)
  
  ggplot(df, aes(x = year, y = adjusted_hits_full, group = term, color = term)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    scale_x_continuous(breaks = sort(unique(df$year))) +
    labs(
      title = paste0("Google Trends (adjusted_hits_full) in ", state_in),
      x = "Year",
      y = "adjusted_hits_full",
      color = "Search term"
    ) +
    theme_minimal()
}

# Example:
plot_state_hits(annual_with_statecomp, state)

# adjusted_hits_full construction (intuition + interpretation)
#
# What the new code does:
# - We pull interest_over_time ONCE per state with keyword = c("Jardiance","Farxiga","Invokana")
#   over the full 2015–2022 window.
# - This is important because Google Trends scales the returned "hits" values 0–100
#   WITHIN each request. By putting all 3 drugs in the same request for a given state,
#   the three series are on a shared scale WITHIN that state (so cross-brand comparisons
#   within a state are meaningful).
#
# Variable meanings:
# - hits_mean:
#   Annual average of weekly Google Trends hits from interest_over_time for a given (term, state, year).
#   Because the request is geo = "US-XX" (one state at a time), hits_mean captures WITHIN-STATE
#   time variation. Even with the multi-term pull, hits_mean is still NOT directly comparable
#   in levels across states (AK=50 and CA=50 do not imply the same absolute search volume).
#
# - hits_region_full:
#   This comes from interest_by_region pulled with geo = "US" over the FULL PERIOD (2015–2022)
#   separately for each term.
#   It provides a cross-state comparison for each drug over the entire sample window:
#     100 = the top state over 2015–2022 for that term,
#     other states are scaled relative to that top state.
#   This is time-invariant (one number per term x state) and is comparable ACROSS STATES
#   for a given term.
#
# Goal:
# - Create a state-year proxy that preserves within-state time movement (from hits_mean)
#   but adjusts each state's series up/down to reflect that some states have systematically
#   higher or lower search intensity than others over the full sample window.
#
# Step 1: Convert hits_region_full into a centered state multiplier w_state_full within each term:
#   w_state_full_s = hits_region_full_s / mean_s(hits_region_full_s)
#
# Interpretation of w_state_full:
# - w_state_full = 1   => state is average intensity (over 2015–2022) for that term
# - w_state_full > 1   => state is systematically above-average intensity for that term
# - w_state_full < 1   => state is systematically below-average intensity for that term
#
# Step 2: Construct adjusted_hits_full:
#   adjusted_hits_full_{s,t} = hits_mean_{s,t} * w_state_full_s
#
# Interpretation of adjusted_hits_full:
# - Annual search intensity for this term in this state, adjusted upward/downward based on
#   the state's overall (full-period) relative intensity for that term.
# - This is NOT true absolute search volume, but it is a more defensible state-year exposure proxy
#   than using hits_mean alone, and it preserves cross-brand comparability WITHIN each state
#   because the interest_over_time series were pulled jointly across the 3 brands.