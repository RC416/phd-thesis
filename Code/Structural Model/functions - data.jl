#= This script loads real or simulated data.
Partially processed data from an R script is loaded and converted into a data struct.
    
To build the cleaned dataset, run the following R scripts:
- "Build clean dataset.R" : takes the raw downloaded files and combines into a single
csv file "main table.csv".
- "Build clean dataset part 2.R" takes the "main table.csv" file and converts it into a typical
panel data format while also adding some relevant variables.
=#

using CSV, DataFrames, Distributions, StatsBase, LinearAlgebra, 
    IterTools, Statistics, FixedEffectModels, StatsModels
include("functions - custom structs.jl")

# -----------------------------------------------------------------------------
# 1.0 - Load real data.
# -----------------------------------------------------------------------------
function load_data(n_subset; min_choice_threshold = 0.0, min_total_patients = 0.0, include_post_covid = true)

    # Get location of this script and the data file.
    script_path = abspath(@__FILE__)
    parent_dir = dirname(script_path)
    file_path = joinpath(parent_dir, "structural_dataset.csv")

    # Load dataframe
    raw_data = CSV.read(file_path, DataFrame)
    sort!(raw_data, :Prscrbr_NPI, rev = false)

    # ------------------------------------------------------------
    # Filter physicians:
    # 1) keep physician i only if, in every observed period t,
    #    total observed new patients across drugs is at least min_choice_threshold
    # 2) keep physician i only if total observed new patients across all rows
    #    is at least min_total_patients
    # ------------------------------------------------------------
    if (min_choice_threshold > 0.0) || (min_total_patients > 0.0)

        # Total new patients by physician-period
        phys_period_totals = DataFrames.combine(
            DataFrames.groupby(raw_data, [:Prscrbr_NPI, :Period]),
            :Estimated_New_Patients => sum => :period_total_choices
        )

        # Physician-level summaries for both filters
        phys_summary = DataFrames.combine(
            DataFrames.groupby(phys_period_totals, :Prscrbr_NPI),
            :period_total_choices => minimum => :min_period_total_choices,
            :period_total_choices => sum => :total_estimated_new_patients
        )

        keep_mask =
            (min_choice_threshold <= 0.0 || phys_summary.min_period_total_choices .>= min_choice_threshold) .&
            (min_total_patients   <= 0.0 || phys_summary.total_estimated_new_patients .>= min_total_patients)

        keep_ids = Set(phys_summary.Prscrbr_NPI[keep_mask])

        raw_data = raw_data[in.(raw_data.Prscrbr_NPI, Ref(keep_ids)), :]
    end

    # Group after filtering
    grouped_raw_data = DataFrames.groupby(raw_data, :Prscrbr_NPI)

    # Index variables
    physician_ids = unique(raw_data[:, "Prscrbr_NPI"])
    periods = unique(raw_data[:, "Period"])
    sort!(periods)

    # Optionally limit periods.
    if include_post_covid == false
        periods = periods[1:4]
    end

    drugs = ["Invokana", "Jardiance", "Farxiga", "Outside"]

    # Environment parameters
    n_individuals = min(length(physician_ids), Int(n_subset))
    n_periods = length(periods)
    n_choices = length(drugs)
    n_inside_choices = n_choices - 1

    # Arrays to store current period observables
    Choice_Count = zeros(Float64, (n_individuals, n_periods, n_choices))
    Choice_Probabilities = zeros(Float64, (n_individuals, n_periods, n_choices))
    Patient_Count = zeros(Float64, (n_individuals, n_periods))
    Detailing_Count = zeros(Float64, (n_individuals, n_periods, n_choices))

    # Past period observables
    Past_Detailing_Count = zeros(Float64, (n_individuals, n_periods, n_choices))
    Used_Last_Period = zeros(Float64, (n_individuals, n_periods, n_choices))
    
    # Other observables
    DTCA_Proxy = zeros(Float64, (n_individuals, n_periods, n_choices))
    Specialist_Endo = zeros(Float64, n_individuals)
    Specialist_Cardio_Renal = zeros(Float64, n_individuals)
    Specialist_Primary_Care = zeros(Float64, n_individuals)
    Gender_Male = zeros(Float64, n_individuals)
    Sole_Proprietor = zeros(Float64, n_individuals)
    Physician_NPI = zeros(Int64, n_individuals)

    # Detailing instruments
    Detailing_IV_ZIP_LOO = zeros(Float64, (n_individuals, n_periods, n_choices))
    Detailing_Residuals = zeros(Float64, (3, n_individuals, n_periods, n_choices))

    # Placeholders for predicted supply and demand during estimation
    Detailing_Supply = similar(Detailing_Count)
    Detailing_Demand = similar(Detailing_Count)

    # Flags for physician-periods and physician-period-drugs with/without observations
    Observed_it = falses(n_individuals, n_periods)
    Observed = falses(n_individuals, n_periods, n_choices)

    # Go through rows and collect raw observations
    for i in 1:n_individuals
        
        raw_physician_data = grouped_raw_data[i]
        obs_map = Dict((row.Period, row.Brnd_Name) => row for row in eachrow(raw_physician_data))
        
        recorded_physician_characteristics = false

        for t in 1:n_periods
            period = periods[t]

            for j in 1:n_choices
                
                drug = drugs[j]
                obs = get(obs_map, (period, drug), nothing)

                if obs === nothing
                    continue
                end

                Observed_it[i,t] = true
                Observed[i,t,j] = true

                Choice_Count[i,t,j] = obs.Estimated_New_Patients
                Detailing_Count[i,t,j] = obs.Months_With_Payment
                Used_Last_Period[i,t,j] = obs.used_last_period
                Past_Detailing_Count[i,t,j] = obs.lag_detailing
                DTCA_Proxy[i,t,j] = obs.DTCA_proxy

                Detailing_IV_ZIP_LOO[i,t,j] = obs.iv_zip_dj_loo_payment_count
                Detailing_Residuals[1,i,t,j] = obs.cf_detail_level
                Detailing_Residuals[2,i,t,j] = obs.cf_detail_ext
                Detailing_Residuals[3,i,t,j] = obs.cf_detail_int

                if !recorded_physician_characteristics
                    Specialist_Endo[i] = obs.flag_endocrinology == 1 ? 1.0 : 0.0
                    Specialist_Cardio_Renal[i] = obs.flag_cardio_renal == 1 ? 1.0 : 0.0
                    Specialist_Primary_Care[i] = obs.flag_primary_care == 1 ? 1.0 : 0.0
                    Gender_Male[i] = obs["Provider.Sex.Code"] == "M" ? 1.0 : 0.0
                    Sole_Proprietor[i] = obs["Is.Sole.Proprietor"] == "1" ? 1.0 : 0.0
                    Physician_NPI[i] = obs.Prscrbr_NPI
                    
                    recorded_physician_characteristics = true
                end
            end
        end
    end

    # Calculate choice probabilities
    Patient_Count = dropdims(sum(Choice_Count, dims=3), dims=3)

    @views for i in 1:n_individuals
        for t in 1:n_periods
            if Patient_Count[i,t] > 0
                Choice_Probabilities[i,t,:] = Choice_Count[i,t,:] ./ Patient_Count[i,t]
            else
                Choice_Probabilities[i,t,:] .= 0.0
            end
        end
    end

    # Standardize detailing IV
    zip_vals = vec(Detailing_IV_ZIP_LOO)
    zip_mean = mean(zip_vals)
    zip_sd = std(zip_vals)
    Detailing_IV_ZIP_LOO .= (Detailing_IV_ZIP_LOO .- zip_mean) ./ zip_sd

    # Create struct containing the data
    Data = Data_Struct(
        Choice_Count, Choice_Probabilities, Patient_Count, Detailing_Count,
        Past_Detailing_Count, Used_Last_Period, DTCA_Proxy, 
        Specialist_Endo, Specialist_Cardio_Renal, Specialist_Primary_Care, Gender_Male, Sole_Proprietor,
        Physician_NPI, Detailing_IV_ZIP_LOO, Detailing_Residuals,
        Detailing_Supply, Detailing_Demand,
        Observed_it, Observed,
        n_choices, n_inside_choices, n_periods, n_individuals
    )

    return Data
end

function spot_check(individual_index, Data)
    i = individual_index

    println("   NPI: $(Data.Physician_NPI[i])
    Endo: $(Data.Specialist_Endo[i])
    Card/Ren: $(Data.Specialist_Cardio_Renal[i])
    PCP: $(Data.Specialist_Primary_Care[i])
    Male: $(Data.Gender_Male[i])")

    display(DataFrame(
        Year = collect(2016:2022),
        Invokana = vec(Data.Choice_Count[i, :, 1]),
        Jardiance = vec(Data.Choice_Count[i, :, 2]),
        Farxiga = vec(Data.Choice_Count[i, :, 3]),
        Outside = vec(Data.Choice_Count[i, :, 4]),
        Detailing_Invokana = vec(Data.Detailing_Count[i, :, 1]),
        Detailing_Jardiance = vec(Data.Detailing_Count[i, :, 2]),
        Detailing_Farxiga = vec(Data.Detailing_Count[i, :, 3])
    ))
end

# -----------------------------------------------------------------------------
# 2.0 Build physician-period panel for reduced-form Nᶠ regression
# -----------------------------------------------------------------------------
function build_patient_forecast_panel(Data)

    @unpack Patient_Count, Detailing_Count,
        Specialist_Endo, Specialist_Cardio_Renal, Specialist_Primary_Care,
        Sole_Proprietor, Physician_NPI,
        Observed_it, n_individuals, n_periods, n_inside_choices = Data

    rows = NamedTuple[]

    for i in 1:n_individuals
        for t in 1:n_periods

            if !Observed_it[i,t]
                continue
            end

            N_it = Patient_Count[i,t]

            lag_patient_count = if t == 1
                0.0
            else
                Patient_Count[i,t-1]
            end

            lag_total_detail = if t == 1
                0.0
            else
                sum(Detailing_Count[i,t-1,1:n_inside_choices])
            end

            push!(rows, (
                i = i,
                t = t,
                Physician_NPI = Physician_NPI[i],
                Period = t,
                Patient_Count = N_it,
                log_patient_count = log1p(N_it),
                lag_patient_count = lag_patient_count,
                log_lag_patient_count = log1p(lag_patient_count),
                lag_total_detail = lag_total_detail,
                Specialist_Endo = Specialist_Endo[i],
                Specialist_Cardio_Renal = Specialist_Cardio_Renal[i],
                Specialist_Primary_Care = Specialist_Primary_Care[i],
                Sole_Proprietor = Sole_Proprietor[i]
            ))
        end
    end

    return DataFrame(rows)
end

# Estimate reduced-form physician-period patient forecast without physician FE
function estimate_patient_forecast(Data)

    df = build_patient_forecast_panel(Data)

    fml = @formula(
        log_patient_count ~ log_lag_patient_count +
                            Specialist_Endo +
                            Specialist_Primary_Care +
                            Specialist_Cardio_Renal +
                            Sole_Proprietor +
                            lag_total_detail +
                            fe(Period)
    )

    model = FixedEffectModels.reg(df, fml, save = :fe)

    df.log_Nf_hat = FixedEffectModels.predict(model, df)
    df.Nf_hat = max.(expm1.(df.log_Nf_hat), 0.0)

    return model, df
end

# Convert physician-period predictions into Nᶠ array aligned with Data
function build_Nf_from_regression(Data, df_forecast)

    Nf = zeros(Float64, Data.n_individuals, Data.n_periods)

    npi_to_i = Dict(Data.Physician_NPI[i] => i for i in 1:Data.n_individuals)

    for row in eachrow(df_forecast)
        i = npi_to_i[row.Physician_NPI]
        t = row.Period
        Nf[i,t] = row.Nf_hat
    end

    return Nf
end

# Full wrapper: estimate regression and build Nᶠ
function estimate_Nf(Data)

    model, df_forecast = estimate_patient_forecast(Data)
    Nf = build_Nf_from_regression(Data, df_forecast)

    println("--------------------------------------------------")
    println("Reduced-form patient forecast regression complete")
    println("--------------------------------------------------")
    println(model)

    println("\nForecast summary:")
    println("Mean realized Patient_Count: ", mean(df_forecast.Patient_Count))
    println("Mean predicted Nf_hat:       ", mean(df_forecast.Nf_hat))
    println("Correlation(realized, pred): ",
        cor(df_forecast.Patient_Count, df_forecast.Nf_hat))

    return (
        regression = model,
        forecast_df = df_forecast,
        Nf = Nf
    )
end