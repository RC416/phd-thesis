#=
Script for model setup and likelihood functions.
Contains the key functions that define the economic model used in estimation and counterfactual analysis.

1.0 - Utility, consideration, and setup functions.
        smooth_argmax (differentiable argmax function)
        initialize_static_environment
        initialize_environment
        Construct_X!
        Calculate_Choice_Probabilities
        Get_Detailing_Supply_And_Demand

2.0 - Likelihood functions.
        Log_Likelihood_Prescription_Market (individual + full sample versions)
        Log_Likelihood_Detailing_Market (individual + full sample versions)
=#

# -----------------------------------------------------------------------------
# 1.0 - Utility, consideration, and setup functions.
# -----------------------------------------------------------------------------
if informative_detailing
    
    # Utility.
    uⱼ(Xⱼ,αⱼ,β; patient_welfare = true) = αⱼ 

    # Consideration (concave).
    function ϕ(Xⱼ,λ,λᵢ) 
        c1 = @views λᵢ + λ[1] + dot(λ[2:lastindex(λ)], Xⱼ[1:length(λ)-1])
        c2 = max(1e-8, c1)      # ensures monotonicity and probabilities in [0,1]; for logistic use c2 = exp(c1)
        c3 = c2 / (1.0 + c2)
        return c3
    end

else

    # Utility with persuasive detailing impact.
    function uⱼ(Xⱼ,αⱼ,β; patient_welfare = false)
        
        if patient_welfare
            αⱼ                                          # patient welfare utility
        else
            αⱼ + β[1]*Xⱼ[1] + β[2]*Xⱼ[2] + β[3]*Xⱼ[3]   # physician choice utility
        end
    end


    # Consideration without informative detailing.
    function ϕ(Xⱼ,λ,λᵢ) 
        c1 = @views λᵢ + λ[1] + dot(λ[2:lastindex(λ)], Xⱼ[3 .+ (1:(lastindex(λ)-1))]) # exclude Xⱼ[1:3] for use in detailing function.
        c2 = max(1e-8, c1)      # ensures monotonicity and probabilities in [0,1]; for logistic use c2 = exp(c1)
        c3 = c2 / (1.0 + c2)
        return c3
    end
end


# Smooth argmax function compatible with autodiff.
function smooth_argmax(grid, values; τ = 2.0)

    T = eltype(values)
    w_num = zero(T)
    w_denom = zero(T)

    m = maximum(values)

    # Weighted average over grid with smoothing τ.
    for d_index in eachindex(grid)
        weight = exp((values[d_index] - m) / τ)
        w_num += weight * grid[d_index]
        w_denom += weight
    end

    return w_num / w_denom
end

# Initialize the static environment.
function initialize_static_environment(Data; firms_know_patient_numbers = true)

    # Static environment parameters.
    n_inside_choices = Data.n_inside_choices

    # Detailing problem.
    max_detailing = maximum(Data.Detailing_Count[:, :, 1:n_inside_choices])
    min_detailing = 0
    detailing_values = min_detailing : 1.0 : max_detailing

    # Beliefs about patients in current period:
    Nᵖ = Data.Patient_Count # physicians know the exact amount
    if firms_know_patient_numbers
        Nᶠ = Data.Patient_Count
    else
        Nᶠ_regression = estimate_Nf(Data) # firms make prediction based on past observables
        Nᶠ = Nᶠ_regression.Nf
    end

    # Precalculated choice sets.
    choice_sets = Vector{Vector{Int64}}(undef, 2^n_inside_choices)      # store all the pre-calculated possible choice sets
    permutations = collect(product(fill((0,1), n_inside_choices)...))
    binary_vectors = [collect(p) for p in permutations]
    for i in eachindex(binary_vectors)
        choice_sets[i] = Vector{Int64}([binary_vectors[i]; 1.0]) # add 1.0 for outside option with 100% consideration probability
    end

    # Initialize static environment components.
    Static_Environment = Static_Environment_Struct(choice_sets, detailing_values, Nᶠ, Nᵖ, 0)

    return Static_Environment
end

# Initialize full environment for a given numeric type T (Float64 or AutoDiff).
function initialize_environment(::Type{T}, Data, Static_Environment; n_rows_X = 20) where {T}

    n_choices = Data.n_choices

    Prescription_Workspace = Prescription_Workspace_Struct{T}(
        choice_set_probabilities = Vector{T}(undef, n_choices),
        exp_u = Vector{T}(undef, n_choices),
        u_physician_values = Vector{T}(undef, n_choices),
        u_patient_values = Vector{T}(undef, n_choices),
        CCP = Vector{T}(undef, n_choices),
        X = Matrix{T}(undef, n_rows_X, n_choices)
    )

    n_grid = length(Static_Environment.detailing_values)

    Detailing_Workspace = Detailing_Workspace_Struct{T}(
        Π = zeros(T, n_grid),
        B = zeros(T, n_grid)
    )

    return Environment_Struct{T}(
        static = Static_Environment,
        prescription_workspace = Prescription_Workspace,
        detailing_workspace = Detailing_Workspace
    )
end

# Fill in array of observables X 
function Construct_X!(X, i, t, Data)
    
    @unpack Detailing_Count, Past_Detailing_Count, Used_Last_Period, DTCA_Proxy, 
        Specialist_Endo, Specialist_Cardio_Renal, Specialist_Primary_Care, Gender_Male, 
        Sole_Proprietor, Detailing_Residuals, n_choices = Data

    for j in 1:n_choices

        # Outside option: zero out product-specific marketing variables.
        if j == n_choices
            X[1,j] = 0.0
            X[2,j] = 0.0
            X[3,j] = 0.0
            X[4,j] = 0.0
            X[5,j] = 0.0
        
        # Inside options: detailing, choice count, etc.
        else
            X[1,j] = Detailing_Count[i,t,j]
            X[2,j] = Past_Detailing_Count[i,t,j]
            X[3,j] = Detailing_Residuals[1,i,t,j]
            X[4,j] = Used_Last_Period[i,t,j]
            X[5,j] = DTCA_Proxy[i,t,j]
        end

        # Physician characteristics.
        X[6,j] = Specialist_Endo[i]
        X[7,j] = Specialist_Primary_Care[i]
        X[8,j] = Gender_Male[i]
        X[9,j] = Sole_Proprietor[i]
    end
end

# Calculate choice probabilities for a given physician-period, compatible with estimation + CFs.
# Calculate choice probabilities for a given physician-period, compatible with
# estimation and counterfactuals.
function Calculate_Choice_Probabilities(
    X,
    i,
    t,
    Model_Parameters,
    Environment,
    Data;
    λᵢ_override = nothing,
    full_consideration = false,
    calculate_patient_welfare = false
)

    @unpack λ, λᵢ, α, β = Model_Parameters
    @unpack choice_sets = Environment.static
    @unpack choice_set_probabilities, exp_u, u_physician_values,
        u_patient_values, CCP = Environment.prescription_workspace

    n_choices = Data.n_choices
    Tnum = eltype(CCP)

    # Calculate consideration probabilities.
    if full_consideration

        # All inside products and the outside option are considered.
        choice_set_probabilities .= one(Tnum)

    else

        for j in 1:n_choices
            Xⱼ = @views X[:, j]

            if j == n_choices

                # Outside option is always considered.
                choice_set_probabilities[j] = one(Tnum)

            else

                λᵢ_i = isnothing(λᵢ_override) ? λᵢ[i] : λᵢ_override
                choice_set_probabilities[j] = ϕ(Xⱼ, λ, λᵢ_i)

            end
        end
    end

    # Calculate physician and patient utility for each product.
    for j in 1:n_choices
        Xⱼ = @views X[:, j]

        # Normalize the outside-option intercept to zero.
        αⱼ = (j == n_choices) ? zero(Tnum) : α[t, j]

        # Physician utility determines prescription choices.
        u_physician = uⱼ(Xⱼ, αⱼ, β)

        u_physician_values[j] = u_physician
        exp_u[j] = exp(u_physician)

        # Patient utility excludes components that influence physician choices
        # but do not directly benefit the patient.
        if calculate_patient_welfare
            u_patient_values[j] = uⱼ(
                Xⱼ,
                αⱼ,
                β;
                patient_welfare = true
            )
        end
    end

    # Integrate over all possible consideration sets.
    CCP .= zero(Tnum)
    expected_welfare = zero(Tnum)

    for c in eachindex(choice_sets)
        choice_set = choice_sets[c]

        # Probability of this consideration set.
        p_c = one(Tnum)

        @inbounds for j in 1:n_choices
            if choice_set[j] == 1
                p_c *= choice_set_probabilities[j]
            else
                p_c *= one(Tnum) - choice_set_probabilities[j]
            end
        end

        # Skip consideration sets with zero probability.
        if p_c == zero(Tnum)
            continue
        end

        # Denominator for physician choice probabilities.
        sum_exp_u = zero(Tnum)

        @inbounds for j in 1:n_choices
            if choice_set[j] == 1
                sum_exp_u += exp_u[j]
            end
        end

        # Update unconditional physician choice probabilities.
        @inbounds for j in 1:n_choices
            if choice_set[j] == 1
                conditional_CCP_j = exp_u[j] / sum_exp_u
                CCP[j] += p_c * conditional_CCP_j
            end
        end

        # Calculate physician or patient welfare.
        if calculate_patient_welfare

            # Expected utility component that influences physician choices but
            # does not directly benefit the patient.
            expected_nonpatient_utility_c = zero(Tnum)

            @inbounds for j in 1:n_choices
                if choice_set[j] == 1
                    conditional_CCP_j = exp_u[j] / sum_exp_u

                    nonpatient_utility_j =
                        u_physician_values[j] - u_patient_values[j]

                    expected_nonpatient_utility_c +=
                        conditional_CCP_j * nonpatient_utility_j
                end
            end

            # Patient welfare:
            #
            # physician-side log-sum
            # minus expected non-patient utility of the selected treatment.
            expected_patient_welfare_c =
                log(sum_exp_u) - expected_nonpatient_utility_c

            expected_welfare += p_c * expected_patient_welfare_c

        else

            # Physician-side expected maximum utility.
            expected_welfare += p_c * log(sum_exp_u)

        end
    end

    return CCP, expected_welfare
end

# Calculate detailing supply and demand; compatible with estimation + CFs.
function Get_Detailing_Supply_And_Demand!(
    X,
    i,
    t,
    j,
    Model_Parameters,
    Environment,
    Data;
    λᵢ_override = nothing,
    spec = nothing
)
    @unpack cᵖ, cᶠ, cᵖᵢ = Model_Parameters
    @unpack detailing_values, Nᶠ, Nᵖ = Environment.static
    @unpack Π, B = Environment.detailing_workspace

    # Optional counterfactual settings.
    full_consideration = false
    firm_cost_multiplier = 1.0
    physician_cost_multiplier = 1.0
    local_λᵢ_override = λᵢ_override
    local_detailing_values = detailing_values

    if !isnothing(spec)
        full_consideration = spec.full_consideration
        firm_cost_multiplier = spec.firm_cost_multiplier
        physician_cost_multiplier = spec.physician_cost_multiplier

        if spec.remove_physician_brand_heterogeneity
            local_λᵢ_override = zero(eltype(X))
        end

        if !isnothing(spec.detailing_cap_per_physician_period)
            local_detailing_values = filter(d -> d <= spec.detailing_cap_per_physician_period,
                                            detailing_values)
        end
    end

    # Arrays to store detailing benefits and detailing value.
    Π .= -Inf
    B .= -Inf
    original_detailing_j = X[1, j]

    for d_index in eachindex(local_detailing_values)
        d = local_detailing_values[d_index]
        X[1, j] = d

        # Choice probabilities for given detailing.
        CCP, Eu = Calculate_Choice_Probabilities(
            X,
            i,
            t,
            Model_Parameters,
            Environment,
            Data;
            λᵢ_override = local_λᵢ_override,
            full_consideration = full_consideration
        )

        # Firm payoff from accepted detailing d for product j
        firm_cost = firm_cost_multiplier * exp(
            cᶠ[1] +
            cᶠ[2] * Data.Detailing_IV_ZIP_LOO[i, t, j] +
            cᶠ[3] * Data.Specialist_Endo[i] +
            cᶠ[4] * Data.Specialist_Primary_Care[i] +
            cᶠ[5] * Data.Sole_Proprietor[i]
        ) * d

        firm_revenue = CCP[j] * Nᶠ[i, t]
        Π[d_index] = firm_revenue - firm_cost

        # Physician payoff from accepting detailing d for product j
        physician_cost = physician_cost_multiplier * exp(cᵖ[1] + cᵖᵢ[i]) * d
        physician_benefit = Eu * Nᵖ[i, t]
        B[d_index] = physician_benefit - physician_cost
    end

    X[1, j] = original_detailing_j

    n_grid_used = length(local_detailing_values)

    d_supply = smooth_argmax(local_detailing_values, view(Π, 1:n_grid_used))
    d_demand = smooth_argmax(local_detailing_values, view(B, 1:n_grid_used))

    return d_supply, d_demand
end

# -----------------------------------------------------------------------------
# 2.0 - Likelihood functions.
# -----------------------------------------------------------------------------
# Prescription market log-likelihood (for one physician).
function Log_Likelihood_Prescription_Market(
    individual_index,
    Model_Parameters,
    Environment,
    Data;
    λᵢ_override = nothing
)
    
    @unpack Choice_Count, Observed_it, n_periods, n_choices = Data
    @unpack X, CCP = Environment.prescription_workspace

    Tnum = eltype(CCP)
    logL = zero(Tnum)
    clamp_probability = Tnum(1e-12)

    i = individual_index

    for t in 1:n_periods

        if !Observed_it[i,t]
            continue
        end

        # Construct covariates and compute CCPs
        Construct_X!(X, i, t, Data)

        CCP, Eu = Calculate_Choice_Probabilities(
            X, i, t, Model_Parameters, Environment, Data;
            λᵢ_override = λᵢ_override
        )

        # Multinomial log-likelihood contribution
        for j in 1:n_choices
            n_ijt = Choice_Count[i,t,j]

            if n_ijt > 0.0
                p_ijt = max(CCP[j], clamp_probability)
                logL += n_ijt * log(p_ijt)
            end
        end
    end

    return logL
end

# Prescription market full log-likelihood.
function Log_Likelihood_Prescription_Market(Model_Parameters, Environment, Data)

    @unpack n_individuals = Data
    @unpack CCP = Environment.prescription_workspace

    T = eltype(CCP)
    logL = zero(T)

    for i in 1:n_individuals
        logL += Log_Likelihood_Prescription_Market(
            i,
            Model_Parameters,
            Environment,
            Data
        )
    end

    return logL
end

# Detailing market log-likelihood (for one physician).
function Log_Likelihood_Detailing_Market(individual_index, Model_Parameters, Environment, Data)

    @unpack Detailing_Count, Detailing_Supply, Detailing_Demand,
        Observed_it, n_periods, n_inside_choices = Data
    @unpack σ = Model_Parameters
    @unpack X = Environment.prescription_workspace
    @unpack Π = Environment.detailing_workspace

    Tnum = eltype(Π)
    logL = zero(Tnum)
    clamp_probability = Tnum(1e-12)
    i = individual_index

    Φ(u) = cdf(Normal(0.0, 1.0), u)

    for t in 1:n_periods

        if !Observed_it[i, t]
            continue
        end

        # X contains the observed environment in estimation
        Construct_X!(X, i, t, Data)

        for j in 1:n_inside_choices
            d_obs = Detailing_Count[i, t, j]

            d_supply, d_demand = Get_Detailing_Supply_And_Demand!(
                X,
                i,
                t,
                j,
                Model_Parameters,
                Environment,
                Data
            )

            if Tnum == Float64
                Detailing_Supply[i, t, j] = d_supply
                Detailing_Demand[i, t, j] = d_demand
            end

            # Likelihood for rounded observed detailing when realized detailing
            # is min(latent supply, latent demand), each with normal shocks.
            y_lower = d_obs - 0.5
            y_upper = d_obs + 0.5

            Pr_supply_gt_lower = 1 - Φ((y_lower - d_supply) / exp(σ[1]))
            Pr_supply_gt_upper = 1 - Φ((y_upper - d_supply) / exp(σ[1]))

            Pr_demand_gt_lower = 1 - Φ((y_lower - d_demand) / exp(σ[2]))
            Pr_demand_gt_upper = 1 - Φ((y_upper - d_demand) / exp(σ[2]))

            Pr_min_leq_lower = 1 - Pr_supply_gt_lower * Pr_demand_gt_lower
            Pr_min_leq_upper = 1 - Pr_supply_gt_upper * Pr_demand_gt_upper

            Pr_itj = Pr_min_leq_upper - Pr_min_leq_lower

            logL += log(max(Pr_itj, clamp_probability))
        end
    end

    return logL
end 

# Detailing market full log-likelihood.
function Log_Likelihood_Detailing_Market(Model_Parameters, Environment, Data)

    @unpack n_individuals = Data
    @unpack Π = Environment.detailing_workspace

    T = eltype(Π)
    logL = zero(T)

    for i in 1:n_individuals
        logL += Log_Likelihood_Detailing_Market(i, Model_Parameters, Environment, Data)
    end

    return logL
end