#=
Script for counterfactual and diagnostic functions.

1.0 - Counterfactual structs.
2.0 - Counterfactual initialization helpers.
3.0 - Solve detailing equilibrium for one physician-period.
4.0 - Simulate counterfactual outcomes for one physician-period.
5.0 - Full micro simulation.
6.0 - Period-level summary table.
7.0 - Top-level wrapper.
8.0 - Convenience constructors for named counterfactuals.
9.0 - Run a list of counterfactuals and stack period summaries.
10.1 - Diagnostics: Status Quo emulating real data and model fit.
10.2 - Diagnostics: fixed point convergence for simulated detailing choices.
=#

using Parameters, DataFrames, Statistics

# -----------------------------------------------------------------------------
# 1.0 - Counterfactual structs.
# -----------------------------------------------------------------------------
@with_kw struct Counterfactual_Spec
    name::String

    # Main switches
    no_detailing::Bool = false
    full_consideration::Bool = false
    remove_physician_brand_heterogeneity::Bool = false

    # Cost multipliers
    firm_cost_multiplier::Float64 = 1.0
    physician_cost_multiplier::Float64 = 1.0

    # Optional direct override for realized detailing
    force_detailing_value::Union{Nothing, Float64} = nothing

    # Cap on accepted detailing for each physician-period-product
    detailing_cap_per_physician_period::Union{Nothing, Float64} = nothing

    # Aggregate cap for each firm-period across all physicians
    aggregate_firm_period_cap::Union{Nothing, Float64} = nothing
end

@with_kw mutable struct Counterfactual_Micro_Result
    # Realized counterfactual detailing
    Detailing::Array{Float64, 3}

    # Desired detailing from each side
    Detailing_Supply::Array{Float64, 3}
    Detailing_Demand::Array{Float64, 3}

    # Final choice probabilities under the counterfactual
    Choice_Probabilities::Array{Float64, 3}

    # Expected utility (physician/patient welfare object)
    Expected_Utility::Array{Float64, 2}

    # Revenue in units of prescriptions sold
    Firm_Revenue::Array{Float64, 3}
end

@with_kw mutable struct Counterfactual_Convergence_Result
    Iterations::Array{Int, 2}
    Converged::BitMatrix
    Final_Max_Abs_Change::Array{Float64, 2}
    Initial_Total_Detailing::Array{Float64, 2}
    Final_Total_Detailing::Array{Float64, 2}
end

@with_kw struct Counterfactual_Output
    spec::Counterfactual_Spec
    micro::Counterfactual_Micro_Result
    convergence::Counterfactual_Convergence_Result
    period_summary::DataFrame
end

# -----------------------------------------------------------------------------
# 2.0 - Counterfactual initialization helpers.
# -----------------------------------------------------------------------------
function initialize_counterfactual_result(Data)
    @unpack n_individuals, n_periods, n_choices, n_inside_choices = Data

    return Counterfactual_Micro_Result(
        Detailing = zeros(n_individuals, n_periods, n_inside_choices),
        Detailing_Supply = zeros(n_individuals, n_periods, n_inside_choices),
        Detailing_Demand = zeros(n_individuals, n_periods, n_inside_choices),
        Choice_Probabilities = zeros(n_individuals, n_periods, n_choices),
        Expected_Utility = zeros(n_individuals, n_periods),
        Firm_Revenue = zeros(n_individuals, n_periods, n_inside_choices)
    )
end

# -----------------------------------------------------------------------------
# 3.0 - Solve detailing equilibrium for one physician-period.
# -----------------------------------------------------------------------------
function Solve_Counterfactual_Detailing_Vector!(
    X,
    i,
    t,
    Model_Parameters,
    Environment,
    Data,
    spec::Counterfactual_Spec,
    convergence_result::Union{Nothing, Counterfactual_Convergence_Result} = nothing;
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5,
    initialize_at_observed_detailing = true
)
    n_inside = Data.n_inside_choices

    # Trivial case: no detailing
    if spec.no_detailing
        initial_total = sum(Float64.(X[1, 1:n_inside]))

        d_supply_vec = zeros(n_inside)
        d_demand_vec = zeros(n_inside)
        d_realized_vec = zeros(n_inside)
        X[1, 1:n_inside] .= 0.0

        if !isnothing(convergence_result)
            convergence_result.Iterations[i, t] = 0
            convergence_result.Converged[i, t] = true
            convergence_result.Final_Max_Abs_Change[i, t] = 0.0
            convergence_result.Initial_Total_Detailing[i, t] = initial_total
            convergence_result.Final_Total_Detailing[i, t] = 0.0
        end

        return d_supply_vec, d_demand_vec, d_realized_vec
    end

    # Initial guess for current realized detailing vector
    if initialize_at_observed_detailing
        d_current = Float64.(X[1, 1:n_inside])
    else
        d_current = zeros(n_inside)
        X[1, 1:n_inside] .= 0.0
    end

    initial_total = sum(d_current)

    d_supply_vec = zeros(n_inside)
    d_demand_vec = zeros(n_inside)
    d_new = similar(d_current)

    for iter in 1:max_iterations
        X[1, 1:n_inside] .= d_current

        for j in 1:n_inside
            d_supply, d_demand = Get_Detailing_Supply_And_Demand!(
                X,
                i,
                t,
                j,
                Model_Parameters,
                Environment,
                Data;
                spec = spec
            )

            d_supply_vec[j] = d_supply
            d_demand_vec[j] = d_demand

            # Realized detailing rule
            if !isnothing(spec.force_detailing_value)
                d_realized_j = spec.force_detailing_value
            else
                d_realized_j = min(d_supply, d_demand)
            end

            if !isnothing(spec.detailing_cap_per_physician_period)
                d_realized_j = min(d_realized_j, spec.detailing_cap_per_physician_period)
            end

            d_new[j] = d_realized_j
        end

        # Damped update
        d_next = relaxation .* d_new .+ (1.0 - relaxation) .* d_current
        max_change = maximum(abs.(d_next .- d_current))

        # Check convergence
        if max_change < tolerance
            X[1, 1:n_inside] .= d_next

            if !isnothing(convergence_result)
                convergence_result.Iterations[i, t] = iter
                convergence_result.Converged[i, t] = true
                convergence_result.Final_Max_Abs_Change[i, t] = max_change
                convergence_result.Initial_Total_Detailing[i, t] = initial_total
                convergence_result.Final_Total_Detailing[i, t] = sum(d_next)
            end

            return d_supply_vec, d_demand_vec, d_next
        end

        d_current .= d_next
    end

    # Return last iterate if max iterations reached
    X[1, 1:n_inside] .= d_current

    if !isnothing(convergence_result)
        convergence_result.Iterations[i, t] = max_iterations
        convergence_result.Converged[i, t] = false
        convergence_result.Final_Max_Abs_Change[i, t] = maximum(abs.(d_new .- d_current))
        convergence_result.Initial_Total_Detailing[i, t] = initial_total
        convergence_result.Final_Total_Detailing[i, t] = sum(d_current)
    end

    return d_supply_vec, d_demand_vec, d_current
end

# -----------------------------------------------------------------------------
# 4.0 - Simulate counterfactual outcomes for one physician-period.
# -----------------------------------------------------------------------------
function Simulate_Counterfactual_Physician_Period!(
    result::Counterfactual_Micro_Result,
    convergence_result::Counterfactual_Convergence_Result,
    i,
    t,
    Model_Parameters,
    Environment,
    Data,
    spec::Counterfactual_Spec;
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5,
    initialize_at_observed_detailing = true
)
    if !Data.Observed_it[i, t]
        return nothing
    end

    X = Environment.prescription_workspace.X
    Construct_X!(X, i, t, Data)

    d_supply_vec, d_demand_vec, d_realized_vec = Solve_Counterfactual_Detailing_Vector!(
        X,
        i,
        t,
        Model_Parameters,
        Environment,
        Data,
        spec,
        convergence_result;
        max_iterations = max_iterations,
        tolerance = tolerance,
        relaxation = relaxation,
        initialize_at_observed_detailing = initialize_at_observed_detailing
    )

    result.Detailing_Supply[i, t, :] .= d_supply_vec
    result.Detailing_Demand[i, t, :] .= d_demand_vec
    result.Detailing[i, t, :] .= d_realized_vec

    # Get choice probabilities and expected (patient) utility)
    CCP, Eu = Calculate_Choice_Probabilities(
        X, # X already contains converged detailing vector from the solver
        i,
        t,
        Model_Parameters,
        Environment,
        Data;
        full_consideration = spec.full_consideration,
        λᵢ_override = spec.remove_physician_brand_heterogeneity ? zero(eltype(X)) : nothing,
        calculate_patient_welfare = true
    )

    result.Choice_Probabilities[i, t, :] .= CCP
    result.Expected_Utility[i, t] = Eu

    # Revenue in prescription units sold
    for j in 1:Data.n_inside_choices
        result.Firm_Revenue[i, t, j] = CCP[j] * Data.Patient_Count[i, t]
    end

    return nothing
end

# -----------------------------------------------------------------------------
# 5.0 - Full micro simulation.
# -----------------------------------------------------------------------------
function Simulate_Counterfactual_Micro(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    spec::Counterfactual_Spec;
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5,
    initialize_at_observed_detailing = true
)
    Environment = initialize_environment(Float64, Data, Static_Environment)
    result = initialize_counterfactual_result(Data)
    convergence_result = initialize_counterfactual_convergence_result(Data)

    for i in 1:Data.n_individuals
        for t in 1:Data.n_periods
            Simulate_Counterfactual_Physician_Period!(
                result,
                convergence_result,
                i,
                t,
                Model_Parameters_Estimated,
                Environment,
                Data,
                spec;
                max_iterations = max_iterations,
                tolerance = tolerance,
                relaxation = relaxation,
                initialize_at_observed_detailing = initialize_at_observed_detailing
            )
        end
    end

    return (
        micro = result,
        convergence = convergence_result
    )
end

# -----------------------------------------------------------------------------
# 6.0 - Period-level summary table.
# -----------------------------------------------------------------------------
function Summarize_Counterfactual_By_Period(
    result::Counterfactual_Micro_Result,
    spec::Counterfactual_Spec,
    Data;
    year_labels = collect(2016:(2016 + Data.n_periods - 1)),
    drug_names = ["Invokana", "Jardiance", "Farxiga"]
)
    rows = NamedTuple[]

    for t in 1:Data.n_periods
        observed_physicians_t = findall(Data.Observed_it[:, t])

        if isempty(observed_physicians_t)
            continue
        end

        n_physicians_t = length(observed_physicians_t)

        # Aggregators
        detail_sum_by_product = zeros(Float64, Data.n_inside_choices)
        inside_prescriptions_by_product = zeros(Float64, Data.n_inside_choices)

        total_patients_t = 0.0
        outside_prescriptions_t = 0.0
        patient_welfare_t = 0.0

        for i in observed_physicians_t
            N_it = Data.Patient_Count[i, t]
            total_patients_t += N_it

            # Detailing by product
            for j in 1:Data.n_inside_choices
                d_ijt = result.Detailing[i, t, j]
                detail_sum_by_product[j] += d_ijt
            end

            # Prescription quantities
            for j in 1:Data.n_inside_choices
                q_ijt = result.Choice_Probabilities[i, t, j] * N_it
                inside_prescriptions_by_product[j] += q_ijt
            end

            outside_prescriptions_t +=
                result.Choice_Probabilities[i, t, Data.n_choices] * N_it

            # Welfare
            patient_welfare_t += result.Expected_Utility[i, t] * N_it
        end

        # ---- Outputs ----

        # Detailing per physician (by product)
        detailing_per_physician =
            detail_sum_by_product ./ n_physicians_t

        # Shares (sum to 1 across inside + outside)
        inside_shares = total_patients_t > 0 ?
            inside_prescriptions_by_product ./ total_patients_t :
            fill(NaN, Data.n_inside_choices)

        outside_share = total_patients_t > 0 ?
            outside_prescriptions_t / total_patients_t :
            NaN

        # Mean patient count
        mean_patient_count = total_patients_t / n_physicians_t

        # Welfare per physician
        patient_welfare_per_physician =
            patient_welfare_t / Data.n_individuals

        #  Mean detailing per physician
        mean_detailing_per_physician = sum(detailing_per_physician)

        push!(rows, (
            counterfactual_name = spec.name,
            period_index = t,
            year = year_labels[t],

            mean_detailing_per_physician = mean_detailing_per_physician,

            detailing_Invokana = detailing_per_physician[1],
            detailing_Jardiance = detailing_per_physician[2],
            detailing_Farxiga = detailing_per_physician[3],

            share_Invokana = inside_shares[1],
            share_Jardiance = inside_shares[2],
            share_Farxiga = inside_shares[3],
            share_Outside = outside_share,

            patient_welfare_per_physician = patient_welfare_per_physician,
            mean_patient_count = mean_patient_count
        ))
    end

    return DataFrame(rows)
end

# -----------------------------------------------------------------------------
# 7.0 - Top-level wrapper.
# -----------------------------------------------------------------------------
function Run_Counterfactual(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    spec::Counterfactual_Spec;
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5,
    initialize_at_observed_detailing = true,
    year_labels = collect(2016:(2016 + Data.n_periods - 1)),
    drug_names = ["Invokana", "Jardiance", "Farxiga"]
)
    sim = Simulate_Counterfactual_Micro(
        Model_Parameters_Estimated,
        Static_Environment,
        Data,
        spec;
        max_iterations = max_iterations,
        tolerance = tolerance,
        relaxation = relaxation,
        initialize_at_observed_detailing = initialize_at_observed_detailing
    )

    period_summary = Summarize_Counterfactual_By_Period(
        sim.micro,
        spec,
        Data;
        year_labels = year_labels,
        drug_names = drug_names
    )

    return Counterfactual_Output(
        spec = spec,
        micro = sim.micro,
        convergence = sim.convergence,
        period_summary = period_summary
    )
end

# -----------------------------------------------------------------------------
# 8.0 - Convenience constructors for named counterfactuals.
# -----------------------------------------------------------------------------
Status_Quo() = Counterfactual_Spec(
    name = "Status Quo"
)

No_Detailing_Spec() = Counterfactual_Spec(
    name = "No detailing",
    no_detailing = true
)

Unlimited_Supply_Spec() = Counterfactual_Spec(
    name = "Unlimited supply",
    physician_cost_multiplier = 0.0
)

Unlimited_Demand_Spec() = Counterfactual_Spec(
    name = "Unlimited demand",
    firm_cost_multiplier = 0.0
)

Perfect_Information_Spec() = Counterfactual_Spec(
    name = "Perfect information",
    full_consideration = true
)

Remove_Heterogeneity_Spec() = Counterfactual_Spec(
    name = "Remove physician-brand heterogeneity",
    remove_physician_brand_heterogeneity = true
)

Firm_Cost_Multiplier_Spec(multiplier::Float64) = Counterfactual_Spec(
    name = "Firm cost multiplier = $(multiplier)",
    firm_cost_multiplier = multiplier
)

Physician_Period_Cap_Spec(cap::Float64) = Counterfactual_Spec(
    name = "Physician-period detailing cap = $(cap)",
    detailing_cap_per_physician_period = cap
)

Forced_Detailing_Spec(value::Float64) = Counterfactual_Spec(
    name = "Forced detailing = $(value)",
    force_detailing_value = value
)

# -----------------------------------------------------------------------------
# 9.0 - Run a list of counterfactuals and stack period summaries.
# -----------------------------------------------------------------------------
function Run_Counterfactual_Set(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    specs::Vector{Counterfactual_Spec};
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5,
    initialize_at_observed_detailing = true,
    year_labels = collect(2016:(2016 + Data.n_periods - 1)),
    drug_names = ["Invokana", "Jardiance", "Farxiga"]
)
    outputs = Counterfactual_Output[]

    for spec in specs
        push!(outputs,
            Run_Counterfactual(
                Model_Parameters_Estimated,
                Static_Environment,
                Data,
                spec;
                max_iterations = max_iterations,
                tolerance = tolerance,
                relaxation = relaxation,
                initialize_at_observed_detailing = initialize_at_observed_detailing,
                year_labels = year_labels,
                drug_names = drug_names
            )
        )
    end

    period_summary_all = vcat([output.period_summary for output in outputs]...)

    return (
        outputs = outputs,
        period_summary_all = period_summary_all
    )
end

# -----------------------------------------------------------------------------
# 10.1 - Diagnostics: Data vs fitted equilibrium vs simulated Status Quo.
# -----------------------------------------------------------------------------
function Summarize_Data_Fitted_StatusQuo_By_Period(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    statusquo_output;
    year_labels = collect(2016:(2016 + Data.n_periods - 1)),
    detail_unit = :physician
)
    @assert detail_unit in [:physician, :physician_product]

    Environment = initialize_environment(Float64, Data, Static_Environment)

    rows = NamedTuple[]

    # Pooled totals for the "All" row
    total_observed_physician_periods = 0
    total_observed_physician_product_periods = 0

    all_detailing_data = 0.0
    all_detailing_fitted_equilibrium = 0.0
    all_detailing_statusquo = 0.0

    all_patients = 0.0
    all_inside_data = 0.0
    all_inside_fitted_equilibrium = 0.0
    all_inside_statusquo = 0.0

    # Period-level errors, used for the "All" MAE row
    period_abs_error_detailing_fitted = Float64[]
    period_abs_error_detailing_statusquo = Float64[]
    period_abs_error_inside_share_fitted = Float64[]
    period_abs_error_inside_share_statusquo = Float64[]

    for t in 1:Data.n_periods
        observed_physicians_t = findall(Data.Observed_it[:, t])

        if isempty(observed_physicians_t)
            continue
        end

        n_physicians_t = length(observed_physicians_t)
        n_physician_products_t = n_physicians_t * Data.n_inside_choices

        detailing_denominator_t =
            detail_unit == :physician ?
            n_physicians_t :
            n_physician_products_t

        # Period totals
        detailing_data_t = 0.0
        detailing_fitted_equilibrium_t = 0.0
        detailing_statusquo_t = 0.0

        total_patients_t = 0.0
        inside_data_t = 0.0
        inside_fitted_equilibrium_t = 0.0
        inside_statusquo_t = 0.0

        for i in observed_physicians_t
            N_it = Data.Patient_Count[i, t]
            total_patients_t += N_it

            # Data
            detailing_data_t +=
                sum(Data.Detailing_Count[i, t, 1:Data.n_inside_choices])

            inside_data_t +=
                sum(Data.Choice_Count[i, t, 1:Data.n_inside_choices])

            # Fitted equilibrium
            fitted_d_vec = min.(
                Data.Detailing_Supply[i, t, 1:Data.n_inside_choices],
                Data.Detailing_Demand[i, t, 1:Data.n_inside_choices]
            )

            detailing_fitted_equilibrium_t += sum(fitted_d_vec)

            X = Environment.prescription_workspace.X
            Construct_X!(X, i, t, Data)

            # Replace observed detailing in X with fitted-equilibrium detailing.
            X[1, 1:Data.n_inside_choices] .= fitted_d_vec

            CCP_fitted, _ = Calculate_Choice_Probabilities(
                X,
                i,
                t,
                Model_Parameters_Estimated,
                Environment,
                Data;
                full_consideration = false,
                λᵢ_override = nothing,
                calculate_patient_welfare = false
            )

            inside_fitted_equilibrium_t +=
                sum(CCP_fitted[1:Data.n_inside_choices]) * N_it

            # Status Quo / counterfactual simulation
            detailing_statusquo_t +=
                sum(statusquo_output.micro.Detailing[i, t, 1:Data.n_inside_choices])

            inside_statusquo_t +=
                sum(statusquo_output.micro.Choice_Probabilities[i, t, 1:Data.n_inside_choices]) * N_it
        end

        # Detailing per physician or per physician-product
        mean_detailing_data_t =
            _safe_divide(detailing_data_t, detailing_denominator_t)

        mean_detailing_fitted_equilibrium_t =
            _safe_divide(detailing_fitted_equilibrium_t, detailing_denominator_t)

        mean_detailing_statusquo_t =
            _safe_divide(detailing_statusquo_t, detailing_denominator_t)

        # Inside shares
        inside_share_data_t =
            _safe_divide(inside_data_t, total_patients_t)

        inside_share_fitted_equilibrium_t =
            _safe_divide(inside_fitted_equilibrium_t, total_patients_t)

        inside_share_statusquo_t =
            _safe_divide(inside_statusquo_t, total_patients_t)

        # Absolute errors versus data
        abs_error_detailing_fitted_t =
            abs(mean_detailing_fitted_equilibrium_t - mean_detailing_data_t)

        abs_error_detailing_statusquo_t =
            abs(mean_detailing_statusquo_t - mean_detailing_data_t)

        abs_error_inside_share_fitted_t =
            abs(inside_share_fitted_equilibrium_t - inside_share_data_t)

        abs_error_inside_share_statusquo_t =
            abs(inside_share_statusquo_t - inside_share_data_t)

        push!(period_abs_error_detailing_fitted, abs_error_detailing_fitted_t)
        push!(period_abs_error_detailing_statusquo, abs_error_detailing_statusquo_t)
        push!(period_abs_error_inside_share_fitted, abs_error_inside_share_fitted_t)
        push!(period_abs_error_inside_share_statusquo, abs_error_inside_share_statusquo_t)

        push!(rows, (
            period_index = t,
            period = year_labels[t],

            detailing_data = mean_detailing_data_t,
            detailing_fitted_equilibrium = mean_detailing_fitted_equilibrium_t,
            detailing_statusquo = mean_detailing_statusquo_t,

            inside_share_data = inside_share_data_t,
            inside_share_fitted_equilibrium = inside_share_fitted_equilibrium_t,
            inside_share_statusquo = inside_share_statusquo_t,

            abs_error_detailing_fitted_equilibrium = abs_error_detailing_fitted_t,
            abs_error_detailing_statusquo = abs_error_detailing_statusquo_t,

            abs_error_inside_share_fitted_equilibrium = abs_error_inside_share_fitted_t,
            abs_error_inside_share_statusquo = abs_error_inside_share_statusquo_t
        ))

        # Update pooled totals
        total_observed_physician_periods += n_physicians_t
        total_observed_physician_product_periods += n_physician_products_t

        all_detailing_data += detailing_data_t
        all_detailing_fitted_equilibrium += detailing_fitted_equilibrium_t
        all_detailing_statusquo += detailing_statusquo_t

        all_patients += total_patients_t
        all_inside_data += inside_data_t
        all_inside_fitted_equilibrium += inside_fitted_equilibrium_t
        all_inside_statusquo += inside_statusquo_t
    end

    # All-period pooled row
    all_detailing_denominator =
        detail_unit == :physician ?
        total_observed_physician_periods :
        total_observed_physician_product_periods

    all_detailing_data_mean =
        _safe_divide(all_detailing_data, all_detailing_denominator)

    all_detailing_fitted_equilibrium_mean =
        _safe_divide(all_detailing_fitted_equilibrium, all_detailing_denominator)

    all_detailing_statusquo_mean =
        _safe_divide(all_detailing_statusquo, all_detailing_denominator)

    all_inside_share_data =
        _safe_divide(all_inside_data, all_patients)

    all_inside_share_fitted_equilibrium =
        _safe_divide(all_inside_fitted_equilibrium, all_patients)

    all_inside_share_statusquo =
        _safe_divide(all_inside_statusquo, all_patients)

    push!(rows, (
        period_index = missing,
        period = "All",

        detailing_data = all_detailing_data_mean,
        detailing_fitted_equilibrium = all_detailing_fitted_equilibrium_mean,
        detailing_statusquo = all_detailing_statusquo_mean,

        inside_share_data = all_inside_share_data,
        inside_share_fitted_equilibrium = all_inside_share_fitted_equilibrium,
        inside_share_statusquo = all_inside_share_statusquo,

        # Mean absolute error across period-level rows
        abs_error_detailing_fitted_equilibrium =
            mean(period_abs_error_detailing_fitted),

        abs_error_detailing_statusquo =
            mean(period_abs_error_detailing_statusquo),

        abs_error_inside_share_fitted_equilibrium =
            mean(period_abs_error_inside_share_fitted),

        abs_error_inside_share_statusquo =
            mean(period_abs_error_inside_share_statusquo)
    ))

    return DataFrame(rows)
end

function Status_Quo_Fit(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    statusquo_output;
    year_labels = collect(2016:(2016 + Data.n_periods - 1)),
    detail_unit = :physician
)
    return Summarize_Data_Fitted_StatusQuo_By_Period(
        Model_Parameters_Estimated,
        Static_Environment,
        Data,
        statusquo_output;
        year_labels = year_labels,
        detail_unit = detail_unit
    )
end

function _safe_divide(numerator, denominator)
    return denominator > 0 ? numerator / denominator : NaN
end

# -----------------------------------------------------------------------------
# 10.2 - Diagnostics: fixed point convergence for simulated detailing choices.
# -----------------------------------------------------------------------------
function initialize_counterfactual_convergence_result(Data)
    @unpack n_individuals, n_periods = Data

    return Counterfactual_Convergence_Result(
        Iterations = zeros(Int, n_individuals, n_periods),
        Converged = falses(n_individuals, n_periods),
        Final_Max_Abs_Change = fill(NaN, n_individuals, n_periods),
        Initial_Total_Detailing = fill(NaN, n_individuals, n_periods),
        Final_Total_Detailing = fill(NaN, n_individuals, n_periods)
    )
end

function Build_Counterfactual_Diagnostic_DataFrame(
    result::Counterfactual_Micro_Result,
    convergence_result::Counterfactual_Convergence_Result,
    spec::Counterfactual_Spec,
    Data;
    year_labels = collect(2016:(2016 + Data.n_periods - 1))
)
    rows = NamedTuple[]

    for i in 1:Data.n_individuals
        for t in 1:Data.n_periods
            if !Data.Observed_it[i, t]
                continue
            end

            ccp_vec = result.Choice_Probabilities[i, t, :]
            ccp_sum = sum(ccp_vec)
            inside_share = sum(ccp_vec[1:Data.n_inside_choices])
            outside_share = ccp_vec[Data.n_choices]

            realized_detailing = result.Detailing[i, t, :]
            supply_detailing = result.Detailing_Supply[i, t, :]
            demand_detailing = result.Detailing_Demand[i, t, :]

            implied_realized = min.(supply_detailing, demand_detailing)

            if !isnothing(spec.force_detailing_value)
                implied_realized .= spec.force_detailing_value
            end

            if !isnothing(spec.detailing_cap_per_physician_period)
                implied_realized .= min.(implied_realized, spec.detailing_cap_per_physician_period)
            end

            push!(rows, (
                physician = i,
                year = year_labels[t],

                converged = convergence_result.Converged[i, t],
                iterations = convergence_result.Iterations[i, t],
                final_max_abs_change = convergence_result.Final_Max_Abs_Change[i, t],

                total_detailing = sum(realized_detailing),
                total_supply = sum(supply_detailing),
                total_demand = sum(demand_detailing),

                max_abs_detailing_rule_error = maximum(abs.(realized_detailing .- implied_realized)),

                ccp_sum = ccp_sum,
                ccp_sum_error = abs(ccp_sum - 1.0),
                min_ccp = minimum(ccp_vec),
                max_ccp = maximum(ccp_vec),

                inside_share = inside_share,
                outside_share = outside_share,
                inside_outside_sum_error = abs((inside_share + outside_share) - 1.0),

                expected_utility = result.Expected_Utility[i, t],
                total_revenue = sum(result.Firm_Revenue[i, t, :]),

                any_nan_ccp = any(isnan.(ccp_vec)),
                any_nan_detailing = any(isnan.(realized_detailing)),
                any_negative_ccp = any(ccp_vec .< -1e-10),
                any_negative_detailing = any(realized_detailing .< -1e-10)
            ))
        end
    end

    return DataFrame(rows)
end

function Summarize_Counterfactual_Diagnostics(df::DataFrame; label = "Overall")
    return DataFrame(
        sample = [label],
        count = [nrow(df)],
        share_converged = [mean(df.converged)],
        mean_iterations = [mean(df.iterations)],
        max_iterations = [maximum(df.iterations)],
        mean_final_max_abs_change = [mean(df.final_max_abs_change)],
        max_final_max_abs_change = [maximum(df.final_max_abs_change)],
        mean_ccp_sum_error = [mean(df.ccp_sum_error)],
        max_ccp_sum_error = [maximum(df.ccp_sum_error)],
        mean_inside_outside_sum_error = [mean(df.inside_outside_sum_error)],
        max_inside_outside_sum_error = [maximum(df.inside_outside_sum_error)],
        mean_detailing_rule_error = [mean(df.max_abs_detailing_rule_error)],
        max_detailing_rule_error = [maximum(df.max_abs_detailing_rule_error)],
        share_any_nan_ccp = [mean(df.any_nan_ccp)],
        share_any_nan_detailing = [mean(df.any_nan_detailing)],
        share_any_negative_ccp = [mean(df.any_negative_ccp)],
        share_any_negative_detailing = [mean(df.any_negative_detailing)]
    )
end