#=
Script for estimation and diagnostic functions.

1.0 - Helper functions for estimation.
2.0 - Estimation functions.

3.0 - Standard errors and results table.
4.0 - Analyze estimates.

5.0 - Prescription market diagnostics.
6.0 - Detailing market diagnostics.

7.0 - Extreme share diagnostics.
7.1 - Predicted share diagnostics.
=#

# -----------------------------------------------------------------------------
# 1.0 - Helper functions for estimation.
# -----------------------------------------------------------------------------
# Helper to estimate subset of all parameters.
function update_parameter_vector(full_vector, active_vector, active_index)
    T = eltype(active_vector)
    new_vector = T.(full_vector)
    new_vector[active_index] .= active_vector
    return new_vector
end

# Negative log-likelihood wrapper for Optim; common prescription parameters.
function Negative_Log_Likelihood_Prescription_Market(
    parameter_vector,
    parameter_template,
    Static_Environment,
    Data
)

    T = eltype(parameter_vector)
    Environment = initialize_environment(T, Data, Static_Environment)
    Model_Parameters = vector_to_struct(parameter_vector, parameter_template)
    logL = Log_Likelihood_Prescription_Market(Model_Parameters, Environment, Data)

    return -logL
end

# Penalized objective for physician-specific λᵢ[i].
function Negative_Log_Likelihood_Prescription_Market_Individual_Effects(
    λᵢ_i,                     
    individual_index,
    Model_Parameters_Current,
    Static_Environment,
    Data
)

    T = eltype(λᵢ_i)
    σ_val = T(Model_Parameters_Current.σ_λᵢ[1])

    Environment = initialize_environment(T, Data, Static_Environment)

    logL_i = Log_Likelihood_Prescription_Market(
        individual_index,
        Model_Parameters_Current,
        Environment,
        Data;
        λᵢ_override = λᵢ_i[1]
    )

    penalty_i = -0.5 * sqrt((λᵢ_i[1]/ σ_val)^2)

    return -(logL_i + penalty_i)
end

# Negative log-likelihood wrapper for Optim; common detailing parameters.
function Negative_Log_Likelihood_Detailing_Market(
    θ_full,
    Model_Parameters_Template,
    Static_Environment,
    Data
)
    # Ensure type consistency (important for autodiff)
    T = eltype(θ_full)

    # Reconstruct parameter struct
    Model_Parameters = vector_to_struct(θ_full, Model_Parameters_Template)

    # Initialize environment with correct numeric type
    Environment = initialize_environment(T, Data, Static_Environment)

    # Compute full log-likelihood
    logL = Log_Likelihood_Detailing_Market(
        Model_Parameters,
        Environment,
        Data
    )

    # Return negative log-likelihood
    return -logL
end

# Penalized objective for a single physician-specific effect cᵖᵢ[i].
function Negative_Log_Likelihood_Detailing_Market_Individual_Effect_Local(
    cᵖᵢ,
    individual_index,
    Model_Parameters_Current,
    Environment,
    Data
)
    @unpack σ_cᵖᵢ = Model_Parameters_Current

    i = individual_index
    old_val = Model_Parameters_Current.cᵖᵢ[i]

    # Temporarily overwrite only this physician effect
    Model_Parameters_Current.cᵖᵢ[i] = cᵖᵢ

    # Physician-specific log-likelihood contribution
    logL_i = Log_Likelihood_Detailing_Market(
        i,
        Model_Parameters_Current,
        Environment,
        Data
    )

    # Restore original value
    Model_Parameters_Current.cᵖᵢ[i] = old_val

    # Gaussian shrinkage penalty
    penalty_i = -0.5 * (cᵖᵢ / σ_cᵖᵢ[1])^2

    return -(logL_i + penalty_i)
end

# -----------------------------------------------------------------------------
# 2.0 - Estimation functions.
# -----------------------------------------------------------------------------
# Update all physician-specific λᵢ one by one.
function Update_Physician_Lambda_i!(
    Model_Parameters_Current,
    Static_Environment,
    Data;
    show_progress_every = 10000,
    iterations = 100,          # kept for interface compatibility; not used here
    g_abstol = 1e-6,           # kept for interface compatibility; not used here
    f_abstol = 1e-6,
    search_radius = 10.0,
    x_abstol = 1e-4
)
    @unpack n_individuals = Data
    @unpack σ_λᵢ = Model_Parameters_Current

    λᵢ_old = copy(Model_Parameters_Current.λᵢ)

    println("--------------------------------------------------")
    println("Updating physician-specific effects λᵢ")
    println("σ_λᵢ = ", σ_λᵢ[1])
    println("Optimization: scalar derivative-free")
    println("--------------------------------------------------")

    # Build once and reuse for all physician updates
    Environment = initialize_environment(Float64, Data, Static_Environment)

    for i in 1:n_individuals
        old_val = Model_Parameters_Current.λᵢ[i]

        obj_i(lambda_i) = Negative_Log_Likelihood_Prescription_Market_Individual_Effect_Local(
            lambda_i,
            i,
            Model_Parameters_Current,
            Environment,
            Data
        )

        lower, upper = find_bracket_for_cpi(
            obj_i,
            old_val;
            initial_radius = search_radius
        )

        result_i = Optim.optimize(
            obj_i,
            lower,
            upper;
            rel_tol = f_abstol,
            abs_tol = x_abstol
        )

        Model_Parameters_Current.λᵢ[i] = Optim.minimizer(result_i)

        if (i % show_progress_every == 0) || (i == n_individuals)
            println("Updated physician ", i, " / ", n_individuals)
        end
    end

    λᵢ_new = Model_Parameters_Current.λᵢ

    println("--------------------------------------------------")
    println("λᵢ summary after update")
    println("Mean old: ", mean(λᵢ_old))
    println("Mean new: ", mean(λᵢ_new))
    println("SD new:   ", std(λᵢ_new))
    println("Min new:  ", minimum(λᵢ_new))
    println("Max new:  ", maximum(λᵢ_new))
    println("Mean |Δ|: ", mean(abs.(λᵢ_new .- λᵢ_old)))
    println("--------------------------------------------------")

    return Model_Parameters_Current
end

# Scalar local objective.
function Negative_Log_Likelihood_Prescription_Market_Individual_Effect_Local(
    λᵢ_i,
    individual_index,
    Model_Parameters_Current,
    Environment,
    Data
)

    σ_val = Model_Parameters_Current.σ_λᵢ[1]

    logL_i = Log_Likelihood_Prescription_Market(
        individual_index,
        Model_Parameters_Current,
        Environment,
        Data;
        λᵢ_override = λᵢ_i
    )

    penalty_i = -0.5 * (λᵢ_i / σ_val)^2

    return -(logL_i + penalty_i)
end

# Restricted common-parameter update conditional on λᵢ fixed.
function Estimate_Prescription_Market_Common_Parameters_Restricted(
    Model_Parameters_Current,
    Static_Environment,
    Data,
    active_index;
    show_trace = true,
    iterations = 100,
    g_abstol = 1e-6,
    f_abstol = 1e-6
)
    θ_full_0 = struct_to_vector(Model_Parameters_Current)
    θ_active_0 = θ_full_0[active_index]

    objective_restricted = θ_active -> begin
        θ_full = update_parameter_vector(θ_full_0, θ_active, active_index)

        Negative_Log_Likelihood_Prescription_Market(
            θ_full,
            Model_Parameters_Current,
            Static_Environment,
            Data
        )
    end

    options = Optim.Options(
        iterations = iterations,
        show_trace = show_trace,
        g_abstol = g_abstol,
        f_abstol = f_abstol
    )

    result = optimize(
        objective_restricted,
        θ_active_0,
        LBFGS(),
        options;
        autodiff = ADTypes.AutoForwardDiff()
    )

    θ_active_hat = Optim.minimizer(result)
    θ_full_hat = update_parameter_vector(θ_full_0, θ_active_hat, active_index)
    Model_Parameters_Updated = vector_to_struct(θ_full_hat, Model_Parameters_Current)

    return (
        result = result,
        Model_Parameters_Updated = Model_Parameters_Updated,
        logL_initial = -objective_restricted(θ_active_0),
        logL_final = -Optim.minimum(result)
    )
end

# Alternating routine:
#   Step A: update λᵢ physician by physician
#   Step B: update selected common params conditional on λᵢ
function Estimate_Prescription_Market_With_Physician_Effects(
    Model_Parameters_Initial,
    Static_Environment,
    Data,
    prescription_demand_heterogeneity;
    common_blocks = Symbol[:λ, :α],   # adjust as needed
    n_outer_iterations = 15,
    show_trace_common = true,
    common_iterations = 1000,
    g_abstol = 1e-6,
    f_abstol = 1e-6,
    physician_iterations = 1000,
    physician_g_abstol = 1e-6,
    physician_f_abstol = 1e-6
)

    Model_Parameters_Current = deepcopy(Model_Parameters_Initial)

    active_index_common = get_active_indices(Model_Parameters_Current, common_blocks)

    logL_path = Float64[]

    println("==================================================")
    println("Alternating estimation with physician effects λᵢ")
    println("Common blocks updated: ", common_blocks)
    println("Outer iterations: ", n_outer_iterations)
    println("==================================================")

    for outer_it in 1:n_outer_iterations
        println("\n##################################################")
        println("Outer iteration ", outer_it, " / ", n_outer_iterations)
        println("##################################################")

        # --------------------------------------------------
        # A. Update physician-specific λᵢ
        # --------------------------------------------------
        if prescription_demand_heterogeneity
            Update_Physician_Lambda_i!(
                Model_Parameters_Current,
                Static_Environment,
                Data;
                iterations = physician_iterations,
                g_abstol = physician_g_abstol,
                f_abstol = physician_f_abstol
            )

            # Normalize λᵢ so its grand mean is zero,
            # and move that mean into the common intercept λ[1]
            μ = mean(Model_Parameters_Current.λᵢ)
            Model_Parameters_Current.λᵢ .-= μ
            Model_Parameters_Current.λ[1] += μ

        else
            Model_Parameters_Current.λᵢ .= 0.0
        end

        # --------------------------------------------------
        # B. Update common parameters conditional on λᵢ
        # --------------------------------------------------
        common_result = Estimate_Prescription_Market_Common_Parameters_Restricted(
            Model_Parameters_Current,
            Static_Environment,
            Data,
            active_index_common;
            show_trace = show_trace_common,
            iterations = common_iterations,
            g_abstol = g_abstol,
            f_abstol = f_abstol
        )

        Model_Parameters_Current = common_result.Model_Parameters_Updated

        # --------------------------------------------------
        # Track log-likelihood
        # --------------------------------------------------
        Environment_eval = initialize_environment(Float64, Data, Static_Environment)

        current_logL = Log_Likelihood_Prescription_Market(
            Model_Parameters_Current,
            Environment_eval,
            Data
        )

        push!(logL_path, current_logL)

        println("--------------------------------------------------")
        println("End of outer iteration ", outer_it)
        println("Current logL: ", current_logL)
        println("λᵢ mean: ", mean(Model_Parameters_Current.λᵢ))
        println("λᵢ sd:   ", std(Model_Parameters_Current.λᵢ))
        println("λᵢ min:  ", minimum(Model_Parameters_Current.λᵢ))
        println("λᵢ max:  ", maximum(Model_Parameters_Current.λᵢ))
        println("--------------------------------------------------")

        # Only do one outer iteration if not estimating individual physician effects.
        if !prescription_demand_heterogeneity
            break 
        end
    end


    return (
        Model_Parameters_Estimated = Model_Parameters_Current,
        logL_path = logL_path,
        common_blocks = common_blocks,
        σ_λᵢ = Model_Parameters_Current.σ_λᵢ[1]
    )
end

# Update all physician-specific effects one by one, conditional on common params.
function find_bracket_for_cpi(
    obj_i,
    center;
    initial_radius = 2.0,
    expansion_factor = 2.0,
    max_expansions = 4
)
    radius = initial_radius
    lower = center - radius
    upper = center + radius

    f_lower = obj_i(lower)
    f_center = obj_i(center)
    f_upper = obj_i(upper)

    n_expand = 0
    while n_expand < max_expansions && (f_lower < f_center || f_upper < f_center)
        radius *= expansion_factor
        lower = center - radius
        upper = center + radius

        f_lower = obj_i(lower)
        f_center = obj_i(center)
        f_upper = obj_i(upper)

        n_expand += 1
    end

    return lower, upper
end

function Update_Physician_Effects!(
    Model_Parameters_Current,
    Static_Environment,
    Data;
    show_progress_every = 10000,
    iterations = 100,          # kept for interface compatibility; not used here
    g_abstol = 1e-6,           # kept for interface compatibility; not used here
    f_abstol = 1e-6,
    search_radius = 10.0,
    x_abstol = 1e-4
)
    @unpack n_individuals = Data
    @unpack σ_cᵖᵢ = Model_Parameters_Current

    cᵖᵢ_old = copy(Model_Parameters_Current.cᵖᵢ)

    println("--------------------------------------------------")
    println("Updating physician-specific effects cᵖᵢ")
    println("σ_cᵖᵢ = ", σ_cᵖᵢ[1])
    println("Optimization: scalar derivative-free")
    println("--------------------------------------------------")

    # Build once and reuse for all physician updates
    Environment = initialize_environment(Float64, Data, Static_Environment)

    for i in 1:n_individuals
        old_val = Model_Parameters_Current.cᵖᵢ[i]

        obj_i(cpi) = Negative_Log_Likelihood_Detailing_Market_Individual_Effect_Local(
            cpi, i, Model_Parameters_Current, Environment, Data
        )

        lower, upper = find_bracket_for_cpi(
            obj_i,
            old_val;
            initial_radius = search_radius
        )

        result_i = Optim.optimize(
            obj_i,
            lower,
            upper;
            rel_tol = f_abstol,
            abs_tol = x_abstol
        )

        Model_Parameters_Current.cᵖᵢ[i] = Optim.minimizer(result_i)

        if (i % show_progress_every == 0) || (i == n_individuals)
            println("Updated physician ", i, " / ", n_individuals)
        end
    end

    cᵖᵢ_new = Model_Parameters_Current.cᵖᵢ

    println("--------------------------------------------------")
    println("cᵖᵢ summary after update")
    println("Mean old: ", mean(cᵖᵢ_old))
    println("Mean new: ", mean(cᵖᵢ_new))
    println("SD new:   ", std(cᵖᵢ_new))
    println("Min new:  ", minimum(cᵖᵢ_new))
    println("Max new:  ", maximum(cᵖᵢ_new))
    println("Mean |Δ|: ", mean(abs.(cᵖᵢ_new .- cᵖᵢ_old)))
    println("--------------------------------------------------")

    return Model_Parameters_Current
end

# Restricted common-parameter update conditional on cᵖᵢ fixed.
function Estimate_Detailing_Market_Common_Parameters_Restricted(
    Model_Parameters_Current,
    Static_Environment,
    Data,
    active_index;
    show_trace = true,
    iterations = 100,
    g_abstol = 1e-6,
    f_abstol = 1e-6
)
    θ_full_0 = struct_to_vector(Model_Parameters_Current)
    θ_active_0 = θ_full_0[active_index]

    objective_restricted = θ_active -> begin
        θ_full = update_parameter_vector(θ_full_0, θ_active, active_index)

        Negative_Log_Likelihood_Detailing_Market(
            θ_full,
            Model_Parameters_Current,
            Static_Environment,
            Data
        )
    end

    options = Optim.Options(
        iterations = iterations,
        show_trace = show_trace,
        g_abstol = g_abstol,
        f_abstol = f_abstol
    )

    result = optimize(
        objective_restricted,
        θ_active_0,
        LBFGS(),
        options;
        autodiff = ADTypes.AutoForwardDiff()
    )

    θ_active_hat = Optim.minimizer(result)
    θ_full_hat = update_parameter_vector(θ_full_0, θ_active_hat, active_index)
    Model_Parameters_Updated = vector_to_struct(θ_full_hat, Model_Parameters_Current)

    return (
        result = result,
        Model_Parameters_Updated = Model_Parameters_Updated,
        logL_initial = -objective_restricted(θ_active_0),
        logL_final = -Optim.minimum(result)
    )
end

# Alternating routine:
#   Step A: update cᵖᵢ physician by physician
#   Step B: update selected common params conditional on cᵖᵢ
function Estimate_Detailing_Market_With_Physician_Effects(
    Model_Parameters_Initial,
    Static_Environment,
    Data,
    include_detailing_demand;
    common_blocks = Symbol[:σ],          # e.g. [:σ] or [:cᶠ, :σ] or [:cᵖ, :cᶠ, :σ]
    n_outer_iterations = 5,
    show_trace_common = true,
    common_iterations = 100,
    g_abstol = 1e-6,
    f_abstol = 1e-6,
    physician_iterations = 100,
    physician_g_abstol = 1e-6,
    physician_f_abstol = 1e-6
)
    Model_Parameters_Current = deepcopy(Model_Parameters_Initial)

    active_index_common = get_active_indices(Model_Parameters_Current, common_blocks)

    logL_path = Float64[]

    if !include_detailing_demand
        common_blocks = filter(!=(:cᵖ), common_blocks)
    end

    println("==================================================")
    println("Alternating estimation with physician effects cᵖᵢ")
    println("Common blocks updated: ", common_blocks)
    println("Outer iterations: ", n_outer_iterations)
    println("==================================================")

    for outer_it in 1:n_outer_iterations
        println("\n##################################################")
        println("Outer iteration ", outer_it, " / ", n_outer_iterations)
        println("##################################################")

        # --------------------------------------------------
        # A. Update physician-specific effects one by one
        # --------------------------------------------------
        if include_detailing_demand
            Update_Physician_Effects!(
                Model_Parameters_Current,
                Static_Environment,
                Data;
                iterations = physician_iterations,
                g_abstol = physician_g_abstol,
                f_abstol = physician_f_abstol
            )
        else
            Model_Parameters_Current.cᵖᵢ .= -Inf
        end

        # --------------------------------------------------
        # B. Update common parameters conditional on cᵖᵢ
        # --------------------------------------------------
        common_result = Estimate_Detailing_Market_Common_Parameters_Restricted(
            Model_Parameters_Current,
            Static_Environment,
            Data,
            active_index_common;
            show_trace = show_trace_common,
            iterations = common_iterations,
            g_abstol = g_abstol,
            f_abstol = f_abstol
        )

        Model_Parameters_Current = common_result.Model_Parameters_Updated

        # --------------------------------------------------
        # Track current full detailing log-likelihood
        # --------------------------------------------------
        Environment_eval = initialize_environment(Float64, Data, Static_Environment)
        current_logL = Log_Likelihood_Detailing_Market(
            Model_Parameters_Current,
            Environment_eval,
            Data
        )
        push!(logL_path, current_logL)

        println("--------------------------------------------------")
        println("End of outer iteration ", outer_it)
        println("Current logL: ", current_logL)
        println("Current cᶠ: ", Model_Parameters_Current.cᶠ)
        println("Current σ:  ", Model_Parameters_Current.σ)
        println("cᵖᵢ mean:   ", mean(Model_Parameters_Current.cᵖᵢ))
        println("cᵖᵢ sd:     ", std(Model_Parameters_Current.cᵖᵢ))
        println("cᵖᵢ min:    ", minimum(Model_Parameters_Current.cᵖᵢ))
        println("cᵖᵢ max:    ", maximum(Model_Parameters_Current.cᵖᵢ))
        println("--------------------------------------------------")
    end

    return (
        Model_Parameters_Estimated = Model_Parameters_Current,
        logL_path = logL_path,
        common_blocks = common_blocks,
        σ_cᵖᵢ = σ_cᵖᵢ[1]
    )
end

# -----------------------------------------------------------------------------
# 3.0 - Standard errors and results table.
# -----------------------------------------------------------------------------
# Helper functions for parameter names / vector updates.
function update_parameter_vector(
    θ_full_base::AbstractVector,
    θ_active::AbstractVector,
    active_index::AbstractVector{Int}
)
    T = eltype(θ_active)
    θ_full = T.(θ_full_base)
    θ_full[active_index] = θ_active
    return θ_full
end

function parameter_vector_names(Model_Parameters)
    names = String[]

    for field in fieldnames(typeof(Model_Parameters))
        value = getfield(Model_Parameters, field)
        field_str = string(field)

        for I in CartesianIndices(value)
            idx_tuple = Tuple(I)
            idx_str = join(idx_tuple, ",")
            push!(names, string(field_str, "[", idx_str, "]"))
        end
    end

    return names
end

function parameter_vector_blocks(Model_Parameters)
    blocks = String[]

    for field in fieldnames(typeof(Model_Parameters))
        value = getfield(Model_Parameters, field)
        field_str = string(field)

        for _ in CartesianIndices(value)
            push!(blocks, field_str)
        end
    end

    return blocks
end

function get_active_parameter_names(Model_Parameters, active_index::AbstractVector{Int})
    full_names = parameter_vector_names(Model_Parameters)
    return full_names[active_index]
end

function get_active_parameter_blocks(Model_Parameters, active_index::AbstractVector{Int})
    full_blocks = parameter_vector_blocks(Model_Parameters)
    return full_blocks[active_index]
end

# Restricted negative log-likelihood wrappers.
function Negative_Log_Likelihood_Prescription_Market_Restricted(
    θ_active,
    θ_full_base,
    active_index,
    Model_Parameters_Template,
    Static_Environment,
    Data
)
    θ_full = update_parameter_vector(θ_full_base, θ_active, active_index)

    return Negative_Log_Likelihood_Prescription_Market(
        θ_full,
        Model_Parameters_Template,
        Static_Environment,
        Data
    )
end

function Negative_Log_Likelihood_Detailing_Market_Restricted(
    θ_active,
    θ_full_base,
    active_index,
    Model_Parameters_Template,
    Static_Environment,
    Data
)
    θ_full = update_parameter_vector(θ_full_base, θ_active, active_index)

    return Negative_Log_Likelihood_Detailing_Market(
        θ_full,
        Model_Parameters_Template,
        Static_Environment,
        Data
    )
end

# Generic Hessian-based standard error routine.
function Compute_Standard_Errors(
    objective_restricted_builder,
    Model_Parameters_Estimated,
    Static_Environment,
    Data;
    active_blocks,
    use_pinv = false)

    active_index = get_active_indices(Model_Parameters_Estimated, collect(active_blocks))

    θ_full_hat = struct_to_vector(Model_Parameters_Estimated)
    θ_active_hat = θ_full_hat[active_index]

    objective_active = θ_active -> objective_restricted_builder(
        θ_active,
        θ_full_hat,
        active_index,
        Model_Parameters_Estimated,
        Static_Environment,
        Data
    )

    println("--------------------------------------------------")
    println("Computing Hessian for selected parameters")
    println("Active blocks: ", active_blocks)
    println("Number of active parameters: ", length(θ_active_hat))
    println("--------------------------------------------------")

    H_raw = ForwardDiff.hessian(objective_active, θ_active_hat)
    H = Matrix(Symmetric((H_raw + H_raw') / 2))

    V = if use_pinv
        pinv(H)
    else
        inv(H)
    end

    se = sqrt.(abs.(diag(V)))

    param_names = get_active_parameter_names(Model_Parameters_Estimated, active_index)
    param_blocks = get_active_parameter_blocks(Model_Parameters_Estimated, active_index)

    z_stat = θ_active_hat ./ se
    p_value = 2 .* (1 .- cdf.(Normal(), abs.(z_stat)))
    ci_lower = θ_active_hat .- 1.96 .* se
    ci_upper = θ_active_hat .+ 1.96 .* se

    results_table = DataFrame(
        block = param_blocks,
        parameter = param_names,
        estimate = θ_active_hat,
        std_error = se,
        z_stat = z_stat,
        p_value = p_value,
        ci_lower_95 = ci_lower,
        ci_upper_95 = ci_upper
    )

    return (
        results_table = results_table,
        vcov = V,
        hessian = H,
        active_index = active_index,
        active_blocks = active_blocks,
        parameter_names = param_names,
        estimates = θ_active_hat,
        std_errors = se
    )
end

# Convenience wrappers for each market
function Compute_Prescription_Standard_Errors(
    Model_Parameters_Prescription_Estimated,
    Static_Environment,
    Data;
    active_blocks = [:λ, :α],
    use_pinv = false
)
    Compute_Standard_Errors(
        Negative_Log_Likelihood_Prescription_Market_Restricted,
        Model_Parameters_Prescription_Estimated,
        Static_Environment,
        Data;
        active_blocks = active_blocks,
        use_pinv = use_pinv
    )
end

function Compute_Detailing_Standard_Errors(
    Model_Parameters_Detailing_Estimated,
    Static_Environment,
    Data;
    active_blocks = [:cᶠ, :cᵖ, :σ],
    use_pinv = false
)
    Compute_Standard_Errors(
        Negative_Log_Likelihood_Detailing_Market_Restricted,
        Model_Parameters_Detailing_Estimated,
        Static_Environment,
        Data;
        active_blocks = active_blocks,
        use_pinv = use_pinv
    )
end

# Table formatting / diagnostics
function Make_Pretty_Parameter_Table(results_table::DataFrame; digits = 4)
    table_out = copy(results_table)

    numeric_cols = [:estimate, :std_error, :z_stat, :p_value, :ci_lower_95, :ci_upper_95]
    for col in numeric_cols
        table_out[!, col] = round.(table_out[!, col], digits = digits)
    end

    return table_out
end

function Hessian_Diagnostics(H::AbstractMatrix)
    eigvals_H = eigvals(Symmetric(H))

    return (
        min_eigenvalue = minimum(real.(eigvals_H)),
        max_eigenvalue = maximum(real.(eigvals_H)),
        condition_number = cond(H),
        rank = rank(H),
        dimension = size(H, 1)
    )
end

# -----------------------------------------------------------------------------
# 4.0 - Analyze estimates.
# -----------------------------------------------------------------------------
function create_drug_quality_plot(alpha_mat)

    years = collect(2016:(2016 + size(alpha_mat,1) - 1))
    year_midpoints = years .+ 0.5
    drug_names = ["Invokana", "Jardiance", "Farxiga"]

    trial_readout_dates = Dict(
        "Invokana"  => 2017.468,
        "Jardiance" => NaN,
        "Farxiga"   => 2018.875
    )

    fda_label_update_dates = Dict(
        "Invokana"  => 2018.792,
        "Jardiance" => 2016.958,
        "Farxiga"   => 2019.792
    )

    # Build long dataframe for export / plotting elsewhere
    alpha_rows = NamedTuple[]

    for (j, drug) in enumerate(drug_names)
        for (t, xyear) in enumerate(year_midpoints)
            push!(alpha_rows, (
                year = years[t],
                xyear = xyear,
                drug = drug,
                alpha = alpha_mat[t, j]
            ))
        end
    end

    df_alpha = DataFrame(alpha_rows)

    # Build highlight-point dataframe
    # Each event is plotted at the α value of the closest midpoint year.
    highlight_rows = NamedTuple[]

    for drug in drug_names
        d = df_alpha[df_alpha.drug .== drug, :]

        for (event_name, event_dict) in [("Trial readout", trial_readout_dates),
                                        ("FDA label update", fda_label_update_dates)]

            x_event = get(event_dict, drug, NaN)

            if isfinite(x_event)
                closest_idx = argmin(abs.(d.xyear .- x_event))
                y_event = d.alpha[closest_idx]

                push!(highlight_rows, (
                    drug = drug,
                    event = event_name,
                    event_x = x_event,
                    alpha_at_nearest_year = y_event,
                    nearest_model_xyear = d.xyear[closest_idx],
                    nearest_model_year = d.year[closest_idx]
                ))
            end
        end
    end

    df_alpha_highlights = DataFrame(highlight_rows)

    # Plot all three series on one graph
    x_ticks = year_midpoints
    x_tick_labels = string.(years)

    p_alpha = plot(
        size = (950, 500),
        xlabel = "Year",
        ylabel = "α estimate",
        title = "Prescription Utility Intercepts (α) by Drug, 2016–2022",
        legend = :outerright,
        xticks = (x_ticks, x_tick_labels),
        linewidth = 2,
        markershape = :circle,
        markersize = 5,
        left_margin = 8Plots.mm,
        right_margin = 4Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm
    )

    for drug in drug_names
        d = df_alpha[df_alpha.drug .== drug, :]

        plot!(
            p_alpha,
            d.xyear,
            d.alpha;
            label = drug
        )
    end

    # Add highlight markers
    for drug in drug_names
        d_h = df_alpha_highlights[df_alpha_highlights.drug .== drug, :]

        if nrow(d_h) == 0
            continue
        end

        # Trial readout
        d_trial = d_h[d_h.event .== "Trial readout", :]
        if nrow(d_trial) > 0
            scatter!(
                p_alpha,
                d_trial.event_x,
                d_trial.alpha_at_nearest_year;
                label = "$(drug): Trial readout",
                markershape = :diamond,
                markersize = 7
            )
        end

        # FDA label update
        d_fda = d_h[d_h.event .== "FDA label update", :]
        if nrow(d_fda) > 0
            scatter!(
                p_alpha,
                d_fda.event_x,
                d_fda.alpha_at_nearest_year;
                label = "$(drug): FDA label update",
                markershape = :star5,
                markersize = 8
            )
        end
    end

    return p_alpha, df_alpha
end

# Build consideration-probability and CCP vs detailing data
function Build_Consideration_and_CCP_vs_Detailing_Data(
    i_plot,
    t_plot,
    j_plot,
    d_grid,
    Model_Parameters,
    Static_Environment,
    Data;
    drug_names = ["Invokana", "Jardiance", "Farxiga"],
    year_labels = collect(2016:2022)
)
    Environment = initialize_environment(Float64, Data, Static_Environment)
    X = Environment.prescription_workspace.X

    # Build baseline X for this physician-period
    Construct_X!(X, i_plot, t_plot, Data)

    # Store observed baseline inputs
    baseline_detailing = copy(X[1, :])
    baseline_past_detailing = copy(X[2, :])
    baseline_used_last_period = copy(X[3, :])
    baseline_dtca = copy(X[4, :])
    baseline_detailing_residual = copy(X[5, :])

    # Pull parameter values for this period / physician
    alpha_t = Model_Parameters.α[t_plot, :]
    lambda_common = copy(Model_Parameters.λ)
    lambda_i = copy(Model_Parameters.λᵢ[i_plot])
    cpi_i = Model_Parameters.cᵖᵢ[i_plot]

    # Stored model predictions at observed detailing
    predicted_demand_j = Data.Detailing_Demand[i_plot, t_plot, j_plot]
    predicted_supply_j = Data.Detailing_Supply[i_plot, t_plot, j_plot]
    observed_detailing_j = baseline_detailing[j_plot]

    rows = NamedTuple[]

    for d in d_grid
        # Restore baseline, then overwrite chosen product's detailing
        X[1, :] .= baseline_detailing
        X[1, j_plot] = d

        # Consideration probability for product j at this d
        Xj = @view X[:, j_plot]
        consideration_prob_j = ϕ(Xj, Model_Parameters.λ, Model_Parameters.λᵢ[i_plot])

        # Full CCPs at this d
        CCP, Eu = Calculate_Choice_Probabilities(
            X, i_plot, t_plot, Model_Parameters, Environment, Data
        )

        push!(rows, (
            physician = i_plot,
            period_index = t_plot,
            year = year_labels[t_plot],
            product_index = j_plot,
            product = drug_names[j_plot],

            detailing_value = d,
            consideration_prob_j = consideration_prob_j,
            ccp_j = CCP[j_plot],
            ccp_1 = CCP[1],
            ccp_2 = CCP[2],
            ccp_3 = CCP[3],
            ccp_outside = CCP[Data.n_choices],
            eu = Eu,

            # Chosen-product observed inputs / parameters
            observed_detailing_j = observed_detailing_j,
            past_detailing_j = baseline_past_detailing[j_plot],
            used_last_period_j = baseline_used_last_period[j_plot],
            dtca_j = baseline_dtca[j_plot],
            detailing_residual_j = baseline_detailing_residual[j_plot],
            alpha_j = alpha_t[j_plot],
            lambda_i = lambda_i,

            # Added observables / parameters
            predicted_demand_j = predicted_demand_j,
            predicted_supply_j = predicted_supply_j,
            cpi_i = cpi_i,

            # Common λ parameters
            lambda_1 = lambda_common[1],
            lambda_2 = lambda_common[2],
            lambda_3 = lambda_common[3],
            lambda_4 = lambda_common[4],
            lambda_5 = lambda_common[5],
            lambda_6 = lambda_common[6],

            # Period-specific α values for all inside products
            alpha_1 = alpha_t[1],
            alpha_2 = alpha_t[2],
            alpha_3 = alpha_t[3],

            # Baseline observables for all inside products
            baseline_detailing_1 = baseline_detailing[1],
            baseline_detailing_2 = baseline_detailing[2],
            baseline_detailing_3 = baseline_detailing[3],

            past_detailing_1 = baseline_past_detailing[1],
            past_detailing_2 = baseline_past_detailing[2],
            past_detailing_3 = baseline_past_detailing[3],

            used_last_period_1 = baseline_used_last_period[1],
            used_last_period_2 = baseline_used_last_period[2],
            used_last_period_3 = baseline_used_last_period[3],

            dtca_1 = baseline_dtca[1],
            dtca_2 = baseline_dtca[2],
            dtca_3 = baseline_dtca[3],

            detailing_residual_1 = baseline_detailing_residual[1],
            detailing_residual_2 = baseline_detailing_residual[2],
            detailing_residual_3 = baseline_detailing_residual[3]
        ))
    end

    DataFrame(rows)
end

function consideration_ccp_analysis(i_plot, t_plot, j_plot, d_grid)

    drug_names = ["Invokana", "Jardiance", "Farxiga"]
    year_labels = collect(2016:2022)

    df_consideration_ccp = Build_Consideration_and_CCP_vs_Detailing_Data(
        i_plot,
        t_plot,
        j_plot,
        d_grid,
        Model_Parameters_Estimated,
        Static_Environment,
        Data;
        drug_names = drug_names,
        year_labels = year_labels
    )

    # Main annotation text: observables / parameters
    annotation_text_main = string(
        "DTCA = ", round(df_consideration_ccp.dtca_j[1], digits = 3), "\n",
        "Past detailing = ", round(df_consideration_ccp.past_detailing_j[1], digits = 3), "\n",
        "Used last period = ", round(df_consideration_ccp.used_last_period_j[1], digits = 3), "\n",
        "Detail residual = ", round(df_consideration_ccp.detailing_residual_j[1], digits = 3), "\n",
        "cᵖᵢ = ", round(df_consideration_ccp.cpi_i[1], digits = 3), "\n",
        "α[j] = ", round(df_consideration_ccp.alpha_j[1], digits = 3), "\n",
        "λᵢ = ", round(df_consideration_ccp.lambda_i[1], digits = 3), "\n",
        "λ = (",
            round(df_consideration_ccp.lambda_1[1], digits = 2), ", ",
            round(df_consideration_ccp.lambda_2[1], digits = 2), ", ",
            round(df_consideration_ccp.lambda_3[1], digits = 2), ", ",
            round(df_consideration_ccp.lambda_4[1], digits = 2), ", ",
            round(df_consideration_ccp.lambda_5[1], digits = 2), ", ",
            round(df_consideration_ccp.lambda_6[1], digits = 2), ")"
    )

    # Separate annotation text: detailing quantities
    annotation_text_detailing = string(
        "Observed detailing = ", round(df_consideration_ccp.observed_detailing_j[1], digits = 3), "\n",
        "Predicted demand = ", round(df_consideration_ccp.predicted_demand_j[1], digits = 3), "\n",
        "Predicted supply = ", round(df_consideration_ccp.predicted_supply_j[1], digits = 3)
    )

    # Plot consideration probability and CCP on same figure
    plot_title_str = string(
        "Consideration Probability and CCP vs Accepted Detailing: ",
        df_consideration_ccp.product[1],
        " (physician ", i_plot,
        ", year ", df_consideration_ccp.year[1], ")"
    )

    p_consideration_ccp = plot(
        df_consideration_ccp.detailing_value,
        df_consideration_ccp.consideration_prob_j;
        linewidth = 2,
        markershape = :circle,
        markersize = 5,
        label = "Consideration probability",
        xlabel = "Accepted detailing d",
        ylabel = "Probability / detailing",
        title = plot_title_str,
        ylim = (0, 1.01),
        xlim = (minimum(d_grid), maximum(d_grid)),
        size = (1200, 560),
        left_margin = 8Plots.mm,
        right_margin = 14Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm,
        legend=:outerright
    )

    plot!(
        p_consideration_ccp,
        df_consideration_ccp.detailing_value,
        df_consideration_ccp.ccp_j;
        linewidth = 2,
        markershape = :diamond,
        markersize = 5,
        label = "CCP"
    )

    # Horizontal lines for observed detailing, predicted demand, predicted supply
    vline!(
        p_consideration_ccp,
        [df_consideration_ccp.observed_detailing_j[1] + 0.05];
        linestyle = :solid,
        linewidth = 2,
        label = "Observed detailing"
    )

    vline!(
        p_consideration_ccp,
        [df_consideration_ccp.predicted_demand_j[1] + 0.07];
        linestyle = :dash,
        linewidth = 2,
        label = "Predicted demand"
    )

    vline!(
        p_consideration_ccp,
        [df_consideration_ccp.predicted_supply_j[1] + 0.07];
        linestyle = :dashdot,
        linewidth = 2,
        label = "Predicted supply"
    )

    # Add two annotation boxes
    annotate!(
        p_consideration_ccp,
        maximum(d_grid) * 1.03,
        0.80,
        text(annotation_text_main, 11, :left)
    )

    annotate!(
        p_consideration_ccp,
        maximum(d_grid) * 1.07,
        0.2,
        text(annotation_text_detailing, 12, :left)
    )

    return df_consideration_ccp, p_consideration_ccp
end

# -----------------------------------------------------------------------------
# 5.0 - Prescription market diagnostics.
# -----------------------------------------------------------------------------
# Small helper functions.
safe_mean(x) = isempty(x) ? NaN : mean(x)
safe_std(x)  = length(x) <= 1 ? NaN : std(x)

function safe_rmse(x, y)
    isempty(x) ? NaN : sqrt(mean((x .- y).^2))
end

function safe_mae(x, y)
    isempty(x) ? NaN : mean(abs.(x .- y))
end

function safe_corr(x, y)
    if length(x) <= 1
        return NaN
    end
    if std(x) == 0 || std(y) == 0
        return NaN
    end
    return cor(x, y)
end

function physician_type_label(Data, i)
    if Data.Specialist_Endo[i] == 1
        return "Endo"
    elseif Data.Specialist_Primary_Care[i] == 1
        return "PCP"
    else
        return "Other"
    end
end

# Build prescription diagnostic dataframe.
function Build_Prescription_Diagnostic_DataFrame(
    Model_Parameters,
    Static_Environment,
    Data
)
    Environment = initialize_environment(Float64, Data, Static_Environment)

    Choice_Count = Data.Choice_Count
    Observed_it = Data.Observed_it
    n_individuals = Data.n_individuals
    n_periods = Data.n_periods

    X = Environment.prescription_workspace.X

    year_labels = collect(2016:(2016 + n_periods - 1))

    rows = NamedTuple[]

    for i in 1:n_individuals
        phys_type = physician_type_label(Data, i)

        for t in 1:n_periods
            if !Observed_it[i, t]
                continue
            end

            Construct_X!(X, i, t, Data)
            CCP, Eu = Calculate_Choice_Probabilities(X, i, t, Model_Parameters, Environment, Data)

            total_patients_it = sum(Choice_Count[i, t, :])

            for j in 1:3
                obs_count = Choice_Count[i, t, j]
                pred_prob = CCP[j]
                pred_count = pred_prob * total_patients_it

                obs_share = total_patients_it > 0 ? obs_count / total_patients_it : NaN

                push!(rows, (
                    year = year_labels[t],
                    physician_type = phys_type,
                    choice = j,
                    total_patients = total_patients_it,
                    observed = obs_count,
                    predicted = pred_count,
                    observed_share = obs_share,
                    predicted_share = pred_prob,
                    positive_observed = obs_count > 0
                ))
            end
        end
    end

    return DataFrame(rows)
end

# Summary function.
function Summarize_Prescription_Diagnostics(df::DataFrame; label = "Overall")
    obs  = df.observed
    pred = df.predicted

    return DataFrame(
        sample = [label],
        count = [nrow(df)],

        mean_observed = [safe_mean(obs)],
        mean_predicted = [safe_mean(pred)],

        sd_observed = [safe_std(obs)],
        sd_predicted = [safe_std(pred)],

        mae = [safe_mae(obs, pred)],
        rmse = [safe_rmse(obs, pred)],
        corr = [safe_corr(obs, pred)],

        mean_observed_share = [safe_mean(df.observed_share)],
        mean_predicted_share = [safe_mean(df.predicted_share)],

        share_positive_observed = [safe_mean(df.positive_observed)]
    )
end

# Grouped summaries.
function Summarize_Prescription_By_Group(df::DataFrame, group_var::Symbol)
    tables = DataFrame[]

    for g in sort(unique(df[!, group_var]))
        df_g = df[df[!, group_var] .== g, :]
        push!(tables, Summarize_Prescription_Diagnostics(df_g; label = string(g)))
    end

    result = vcat(tables...)
    rename!(result, :sample => group_var)
    return result
end

# Main wrapper.
function Compute_Prescription_Diagnostics(
    Model_Parameters,
    Static_Environment,
    Data
)
    df = Build_Prescription_Diagnostic_DataFrame(
        Model_Parameters,
        Static_Environment,
        Data
    )

    df_positive = df[df.positive_observed .== true, :]

    overall_table = Summarize_Prescription_Diagnostics(df; label = "Overall")
    positive_table = Summarize_Prescription_Diagnostics(df_positive; label = "Positive observed prescriptions")

    by_type_table = Summarize_Prescription_By_Group(df, :physician_type)
    by_type_positive_table = Summarize_Prescription_By_Group(df_positive, :physician_type)

    by_year_table = Summarize_Prescription_By_Group(df, :year)
    by_year_positive_table = Summarize_Prescription_By_Group(df_positive, :year)

    return (
        overall_table = overall_table,
        positive_table = positive_table,
        by_type_table = by_type_table,
        by_type_positive_table = by_type_positive_table,
        by_year_table = by_year_table,
        by_year_positive_table = by_year_positive_table
    )
end

# Round tables for display
function Round_Table(df::DataFrame; digits = 4)
    out = copy(df)
    for c in names(out)
        if eltype(out[!, c]) <: AbstractFloat
            out[!, c] = round.(out[!, c], digits = digits)
        end
    end
    return out
end

# -----------------------------------------------------------------------------
# 6.0 - Detailing market diagnostics.
# -----------------------------------------------------------------------------
# Build detailing diagnostics data
function Build_Detailing_Diagnostic_DataFrame(Data)

    observed_array = Data.Detailing_Count[:, :, 1:3]
    supply_array   = Data.Detailing_Supply[:, :, 1:3]
    demand_array   = Data.Detailing_Demand[:, :, 1:3]
    observed_it    = Data.Observed_it

    n_individuals, n_periods, n_products = size(observed_array)
    year_labels = collect(2016:(2016 + n_periods - 1))

    rows = NamedTuple[]

    for i in 1:n_individuals, t in 1:n_periods
        if observed_it[i, t] == 1
            phys_type = physician_type_label(Data, i)

            for j in 1:n_products
                obs    = observed_array[i, t, j]
                supply = supply_array[i, t, j]
                demand = demand_array[i, t, j]
                eq     = min(supply, demand)

                supply_binds = supply < demand
                demand_binds = demand < supply
                tie = isapprox(supply, demand; atol = 1e-8)

                zero_observed = obs == 0
                ever_supply_positive = supply > 0

                at_supply_limit = isapprox(obs, supply; atol = 1e-8)
                at_demand_limit = isapprox(obs, demand; atol = 1e-8)

                push!(rows, (
                    physician = i,
                    year = year_labels[t],
                    physician_type = phys_type,
                    product = j,

                    observed = obs,
                    supply = supply,
                    demand = demand,
                    equilibrium = eq,

                    positive_observed = obs > 0,
                    zero_observed = zero_observed,
                    ever_supply_positive = ever_supply_positive,

                    supply_binds = supply_binds,
                    demand_binds = demand_binds,
                    tie = tie,

                    at_supply_limit = at_supply_limit,
                    at_demand_limit = at_demand_limit
                ))
            end
        end
    end

    return DataFrame(rows)
end

# Check whether physician costs are well-identified.
function Classify_Physicians_By_Binding(df_detail)

    df_phys = combine(
        DataFrames.groupby(df_detail, :physician),

        :demand_binds => mean => :share_demand_binds,
        :supply_binds => mean => :share_supply_binds,
        :zero_observed => (x -> all(x)) => :always_zero,
        :ever_supply_positive => (x -> any(x)) => :ever_supply_positive
    )

    df_phys.case = Vector{String}(undef, nrow(df_phys))

    for i in 1:nrow(df_phys)
        if df_phys.always_zero[i] && df_phys.ever_supply_positive[i]
            df_phys.case[i] = "Always zero (high cost)"
        elseif df_phys.share_demand_binds[i] > 0
            df_phys.case[i] = "Sometimes binding (identified)"
        else
            df_phys.case[i] = "Never binding (low cost)"
        end
    end

    return df_phys
end

# Core summary function.
function Summarize_Detailing_Diagnostics(df::DataFrame; label = "Overall")
    obs    = df.observed
    supply = df.supply
    demand = df.demand
    eq     = df.equilibrium

    return DataFrame(
        sample = [label],
        count = [nrow(df)],

        mean_observed = [safe_mean(obs)],
        sd_observed = [safe_std(obs)],

        mean_supply = [safe_mean(supply)],
        mean_demand = [safe_mean(demand)],
        mean_equilibrium = [safe_mean(eq)],

        mae_supply = [safe_mae(obs, supply)],
        rmse_supply = [safe_rmse(obs, supply)],
        corr_supply = [safe_corr(obs, supply)],

        mae_demand = [safe_mae(obs, demand)],
        rmse_demand = [safe_rmse(obs, demand)],
        corr_demand = [safe_corr(obs, demand)],

        mae_equilibrium = [safe_mae(obs, eq)],
        rmse_equilibrium = [safe_rmse(obs, eq)],
        corr_equilibrium = [safe_corr(obs, eq)],

        mean_error_equilibrium = [safe_mean(eq .- obs)],
        mean_abs_error_equilibrium = [safe_mean(abs.(eq .- obs))],

        share_positive_observed = [safe_mean(df.positive_observed)],
        share_supply_binds = [safe_mean(df.supply_binds)],
        share_demand_binds = [safe_mean(df.demand_binds)],
        share_tie = [safe_mean(df.tie)]
    )
end

# Grouped summary helpers.
function Summarize_Detailing_By_Group(df::DataFrame, group_var::Symbol)
    
    tables = DataFrame[]

    for g in sort(unique(df[!, group_var]))
        df_g = df[df[!, group_var] .== g, :]
        push!(tables, Summarize_Detailing_Diagnostics(df_g; label = string(g)))
    end

    result = vcat(tables...)
    rename!(result, :sample => group_var)
    return result
end

function Summarize_Binding_Shares_By_Group(df::DataFrame, group_var::Symbol)
    return combine(
        DataFrames.groupby(df, group_var),
        :observed => length => :count,
        :positive_observed => mean => :share_positive_observed,
        :supply_binds => mean => :share_supply_binds,
        :demand_binds => mean => :share_demand_binds,
        :tie => mean => :share_tie
    )
end

# Main wrapper.
function Compute_Detailing_Diagnostics(Data)

    # --------------------------------------------------
    # Build base dataset
    # --------------------------------------------------
    df_detail = Build_Detailing_Diagnostic_DataFrame(Data)

    # --------------------------------------------------
    # NEW: classify physicians
    # --------------------------------------------------
    df_phys = Classify_Physicians_By_Binding(df_detail)

    # Merge case back to observation-level data
    df_detail = leftjoin(
        df_detail,
        df_phys[:, [:physician, :case]],
        on = :physician
    )

    # --------------------------------------------------
    # Existing splits
    # --------------------------------------------------
    df_positive = df_detail[df_detail.positive_observed .== true, :]

    # --------------------------------------------------
    # Existing summary tables
    # --------------------------------------------------
    overall_table = Summarize_Detailing_Diagnostics(df_detail; label = "Overall")
    positive_table = Summarize_Detailing_Diagnostics(df_positive; label = "Positive observed detailing")

    by_type_table = Summarize_Detailing_By_Group(df_detail, :physician_type)
    by_type_positive_table = Summarize_Detailing_By_Group(df_positive, :physician_type)

    by_year_table = Summarize_Detailing_By_Group(df_detail, :year)
    by_year_positive_table = Summarize_Detailing_By_Group(df_positive, :year)

    binding_by_type = Summarize_Binding_Shares_By_Group(df_detail, :physician_type)
    binding_by_year = Summarize_Binding_Shares_By_Group(df_detail, :year)

    # --------------------------------------------------
    # NEW: case-based tables
    # --------------------------------------------------
    by_case_table = Summarize_Detailing_By_Group(df_detail, :case)
    binding_by_case = Summarize_Binding_Shares_By_Group(df_detail, :case)

    return (
        overall_table = overall_table,
        positive_table = positive_table,
        by_type_table = by_type_table,
        by_type_positive_table = by_type_positive_table,
        by_year_table = by_year_table,
        by_year_positive_table = by_year_positive_table,
        binding_by_type = binding_by_type,
        binding_by_year = binding_by_year,

        # NEW outputs
        by_case_table = by_case_table,
        binding_by_case = binding_by_case,
        physician_classification = df_phys
    )
end

function Summarize_Cpi_By_Case(df_phys, Model_Parameters)

    cpi = Model_Parameters.cᵖᵢ

    df = DataFrame(
        physician = df_phys.physician,
        case = df_phys.case,
        cpi = cpi[df_phys.physician]
    )

    return combine(
        DataFrames.groupby(df, :case),

        :cpi => length => :n_physicians,
        :cpi => mean => :mean_cpi,
        :cpi => std => :sd_cpi,
        :cpi => minimum => :min_cpi,
        :cpi => maximum => :max_cpi,
        :cpi => (x -> quantile(x, 0.25)) => :p25_cpi,
        :cpi => (x -> quantile(x, 0.5)) => :p50_cpi,
        :cpi => (x -> quantile(x, 0.75)) => :p75_cpi
    )
end

# -----------------------------------------------------------------------------
# 7.0 - Extreme share diagnostics.
# -----------------------------------------------------------------------------
# Helpers.
function volume_bin(x)
    if x <= 0
        return "0"
    elseif x <= 5
        return "1-5"
    elseif x <= 10
        return "6-10"
    elseif x <= 25
        return "11-25"
    elseif x <= 50
        return "26-50"
    else
        return "50+"
    end
end

# Build physician-period level concentration diagnostics
function Build_Extreme_Share_Diagnostic_DataFrame(
    Model_Parameters,
    Static_Environment,
    Data
)
    Environment = initialize_environment(Float64, Data, Static_Environment)

    Choice_Count = Data.Choice_Count
    Observed_it = Data.Observed_it
    n_individuals = Data.n_individuals
    n_periods = Data.n_periods

    X = Environment.prescription_workspace.X
    year_labels = collect(2015:(2015 + n_periods - 1))

    rows = NamedTuple[]

    for i in 1:n_individuals
        phys_type = physician_type_label(Data, i)

        for t in 1:n_periods
            if !Observed_it[i, t]
                continue
            end

            # Predicted CCPs from model
            Construct_X!(X, i, t, Data)
            CCP, Eu = Calculate_Choice_Probabilities(X, i, t, Model_Parameters, Environment, Data)

            # Inside products only
            obs_inside = Float64.(Choice_Count[i, t, 1:3])
            pred_inside = Float64.(CCP[1:3])

            obs_inside_total = sum(obs_inside)
            pred_inside_total_prob = sum(pred_inside)

            # Skip periods with zero observed inside use if you want diagnostics
            # specifically for inside-prescribing concentration
            if obs_inside_total <= 0
                continue
            end

            obs_share = obs_inside ./ obs_inside_total

            # Predicted inside shares conditional on being inside
            pred_share = pred_inside_total_prob > 0 ? pred_inside ./ pred_inside_total_prob : fill(NaN, 3)

            obs_top_share = maximum(obs_share)
            pred_top_share = maximum(pred_share)

            obs_n_brands = sum(obs_inside .> 0)
            pred_n_brands_1pct = sum(pred_share .> 0.01)
            pred_n_brands_5pct = sum(pred_share .> 0.05)
            pred_n_brands_10pct = sum(pred_share .> 0.10)

            push!(rows, (
                physician = i,
                year = year_labels[t],
                physician_type = phys_type,

                inside_total_observed = obs_inside_total,
                log_inside_total_observed = log(obs_inside_total + 1),
                volume_bin = volume_bin(obs_inside_total),

                obs_share_1 = obs_share[1],
                obs_share_2 = obs_share[2],
                obs_share_3 = obs_share[3],

                pred_share_1 = pred_share[1],
                pred_share_2 = pred_share[2],
                pred_share_3 = pred_share[3],

                obs_top_share = obs_top_share,
                pred_top_share = pred_top_share,

                obs_n_brands = obs_n_brands,
                pred_n_brands_1pct = pred_n_brands_1pct,
                pred_n_brands_5pct = pred_n_brands_5pct,
                pred_n_brands_10pct = pred_n_brands_10pct,

                obs_top_ge_80 = obs_top_share >= 0.80,
                obs_top_ge_90 = obs_top_share >= 0.90,
                obs_top_ge_95 = obs_top_share >= 0.95,

                pred_top_ge_80 = pred_top_share >= 0.80,
                pred_top_ge_90 = pred_top_share >= 0.90,
                pred_top_ge_95 = pred_top_share >= 0.95
            ))
        end
    end

    return DataFrame(rows)
end

# Overall summary.
function Summarize_Extreme_Shares(df::DataFrame; label = "Overall")
    return DataFrame(
        sample = [label],
        count = [nrow(df)],

        mean_inside_total = [safe_mean(df.inside_total_observed)],
        sd_inside_total = [safe_std(df.inside_total_observed)],

        mean_obs_top_share = [safe_mean(df.obs_top_share)],
        mean_pred_top_share = [safe_mean(df.pred_top_share)],

        share_obs_top_ge_80 = [safe_mean(df.obs_top_ge_80)],
        share_pred_top_ge_80 = [safe_mean(df.pred_top_ge_80)],

        share_obs_top_ge_90 = [safe_mean(df.obs_top_ge_90)],
        share_pred_top_ge_90 = [safe_mean(df.pred_top_ge_90)],

        share_obs_top_ge_95 = [safe_mean(df.obs_top_ge_95)],
        share_pred_top_ge_95 = [safe_mean(df.pred_top_ge_95)],

        mean_obs_n_brands = [safe_mean(df.obs_n_brands)],
        mean_pred_n_brands_1pct = [safe_mean(df.pred_n_brands_1pct)],
        mean_pred_n_brands_5pct = [safe_mean(df.pred_n_brands_5pct)],
        mean_pred_n_brands_10pct = [safe_mean(df.pred_n_brands_10pct)]
    )
end

# Grouped summaries.
function Summarize_Extreme_Shares_By_Group(df::DataFrame, group_var::Symbol)
    tables = DataFrame[]

    for g in sort(unique(df[!, group_var]))
        df_g = df[df[!, group_var] .== g, :]
        push!(tables, Summarize_Extreme_Shares(df_g; label = string(g)))
    end

    result = vcat(tables...)
    rename!(result, :sample => group_var)
    return result
end

# Simple "observed vs predicted" concentration table.
function Build_Extreme_Share_Gap_Table(df::DataFrame)
    return DataFrame(
        metric = [
            "Mean top share",
            "Share top share >= 0.80",
            "Share top share >= 0.90",
            "Share top share >= 0.95",
            "Mean number of brands used (observed)",
            "Mean number of brands with predicted share > 1%",
            "Mean number of brands with predicted share > 5%",
            "Mean number of brands with predicted share > 10%"
        ],
        observed = [
            safe_mean(df.obs_top_share),
            safe_mean(df.obs_top_ge_80),
            safe_mean(df.obs_top_ge_90),
            safe_mean(df.obs_top_ge_95),
            safe_mean(df.obs_n_brands),
            NaN,
            NaN,
            NaN
        ],
        predicted = [
            safe_mean(df.pred_top_share),
            safe_mean(df.pred_top_ge_80),
            safe_mean(df.pred_top_ge_90),
            safe_mean(df.pred_top_ge_95),
            NaN,
            safe_mean(df.pred_n_brands_1pct),
            safe_mean(df.pred_n_brands_5pct),
            safe_mean(df.pred_n_brands_10pct)
        ]
    )
end

function Extreme_Share_Diagnostics(Model_Parameters_Estimated, Static_Environment, Data)

    extreme_share_df = Build_Extreme_Share_Diagnostic_DataFrame(
        Model_Parameters_Estimated,
        Static_Environment,
        Data
    )

    extreme_share_overall = Round_Table(
        Summarize_Extreme_Shares(extreme_share_df; label = "Overall");
        digits = 4
    )

    extreme_share_by_type = Round_Table(
        Summarize_Extreme_Shares_By_Group(extreme_share_df, :physician_type);
        digits = 4
    )

    extreme_share_by_year = Round_Table(
        Summarize_Extreme_Shares_By_Group(extreme_share_df, :year);
        digits = 4
    )

    extreme_share_by_volume = Round_Table(
        Summarize_Extreme_Shares_By_Group(extreme_share_df, :volume_bin);
        digits = 4
    )

    extreme_share_gap_table = Round_Table(
        Build_Extreme_Share_Gap_Table(extreme_share_df);
        digits = 4
    )

    return extreme_share_df, extreme_share_overall, extreme_share_gap_table, extreme_share_by_type, extreme_share_by_year, extreme_share_by_volume
end

# -----------------------------------------------------------------------------
# 7.1 - Predicted share diagnostics.
# -----------------------------------------------------------------------------
# Put physician-period-product shares into long form.
function Build_Product_Share_Distribution_DataFrame(extreme_share_df)
    rows = NamedTuple[]

    for r in eachrow(extreme_share_df)
        for j in 1:3
            obs_share = r[Symbol("obs_share_$j")]
            pred_share = r[Symbol("pred_share_$j")]

            push!(rows, (
                physician_type = r.physician_type,
                year = r.year,
                volume_bin = r.volume_bin,
                product = "Product $j",
                observed_share = obs_share,
                predicted_share = pred_share
            ))
        end
    end

    return DataFrame(rows)
end

# Share bins.
function share_bin(x)
    if isnan(x)
        return "Missing"
    elseif x == 0.0
        return "0"
    elseif x < 0.05
        return "(0, 0.05)"
    elseif x < 0.10
        return "[0.05, 0.10)"
    elseif x < 0.20
        return "[0.10, 0.20)"
    elseif x < 0.33
        return "[0.20, 0.33)"
    elseif x < 0.50
        return "[0.33, 0.50)"
    elseif x < 0.70
        return "[0.50, 0.70)"
    elseif x < 0.90
        return "[0.70, 0.90)"
    else
        return "[0.90, 1.00]"
    end
end

# Table: distribution across bins by product.
function Summarize_Share_Distribution_By_Product(df_long::DataFrame)
    df_obs = DataFrame(
        product = df_long.product,
        share_bin = share_bin.(df_long.observed_share),
        type = fill("Observed", nrow(df_long))
    )

    df_pred = DataFrame(
        product = df_long.product,
        share_bin = share_bin.(df_long.predicted_share),
        type = fill("Predicted", nrow(df_long))
    )

    df_all = vcat(df_obs, df_pred)

    out = combine(
        DataFrames.groupby(df_all, [:product, :type, :share_bin]),
        nrow => :count
    )

    out = sort(out, [:product, :type, :share_bin])

    # Convert counts to shares within product × type
    totals = combine(
        DataFrames.groupby(out, [:product, :type]),
        :count => sum => :total_count
    )

    out = leftjoin(out, totals, on = [:product, :type])
    out.share = out.count ./ out.total_count

    return select(out, :product, :type, :share_bin, :count, :share)
end

# Table: compact summary moments by product.
function Summarize_Share_Moments_By_Product(df_long::DataFrame)
    tables = DataFrame[]

    for p in sort(unique(df_long.product))
        df_p = df_long[df_long.product .== p, :]

        push!(tables, DataFrame(
            product = [p],

            mean_observed_share = [mean(df_p.observed_share)],
            mean_predicted_share = [mean(df_p.predicted_share)],

            share_obs_eq_0 = [mean(df_p.observed_share .== 0.0)],
            share_pred_lt_0_05 = [mean(df_p.predicted_share .< 0.05)],

            share_obs_ge_0_50 = [mean(df_p.observed_share .>= 0.50)],
            share_pred_ge_0_50 = [mean(df_p.predicted_share .>= 0.50)],

            share_obs_ge_0_80 = [mean(df_p.observed_share .>= 0.80)],
            share_pred_ge_0_80 = [mean(df_p.predicted_share .>= 0.80)],

            share_obs_ge_0_90 = [mean(df_p.observed_share .>= 0.90)],
            share_pred_ge_0_90 = [mean(df_p.predicted_share .>= 0.90)]
        ))
    end

    return vcat(tables...)
end

# Optional: by product and year.
function Summarize_Share_Moments_By_Product_And_Year(df_long::DataFrame)
    out = combine(
        DataFrames.groupby(df_long, [:product, :year]),
        :observed_share => mean => :mean_observed_share,
        :predicted_share => mean => :mean_predicted_share,
        :observed_share => (x -> mean(x .>= 0.80)) => :share_obs_ge_0_80,
        :predicted_share => (x -> mean(x .>= 0.80)) => :share_pred_ge_0_80,
        :observed_share => (x -> mean(x .>= 0.90)) => :share_obs_ge_0_90,
        :predicted_share => (x -> mean(x .>= 0.90)) => :share_pred_ge_0_90
    )

    return sort(out, [:product, :year])
end

# Long raw dataset: one row per physician-year-product
function Build_Product_Share_Raw_Data(extreme_share_df; product_names = ["Invokana", "Jardiance", "Farxiga"])
    rows = NamedTuple[]

    for r in eachrow(extreme_share_df)
        for j in 1:3
            push!(rows, (
                physician = r.physician,
                year = r.year,
                physician_type = r.physician_type,
                volume_bin = r.volume_bin,
                inside_total_observed = r.inside_total_observed,
                log_inside_total_observed = r.log_inside_total_observed,
                product = product_names[j],
                product_index = j,
                observed_share = r[Symbol("obs_share_$j")],
                predicted_share = r[Symbol("pred_share_$j")]
            ))
        end
    end

    DataFrame(rows)
end

# Quantiles of inside prescribing to help choose "high prescriber" cutoff
function Summarize_Inside_Presc_Quantiles(extreme_share_df)
    x = extreme_share_df.inside_total_observed
    DataFrame(
        p0  = quantile(x, 0.00),
        p10 = quantile(x, 0.10),
        p20 = quantile(x, 0.20),
        p25 = quantile(x, 0.25),
        p50 = quantile(x, 0.50),
        p75 = quantile(x, 0.75),
        p80 = quantile(x, 0.80),
        p90 = quantile(x, 0.90),
        p95 = quantile(x, 0.95),
        p99 = quantile(x, 0.99)
    )
end

# Histogram table builder
function Build_Share_Histogram_Table(
    df_long;
    share_var::Symbol,
    group_vars = [:product],
    bins = 10,
    sample_label = "all"
)
    breaks = collect(range(0.0, 1.0; length = bins + 1))
    mids = (breaks[1:end-1] .+ breaks[2:end]) ./ 2

    rows = NamedTuple[]

    gdf = DataFrames.groupby(df_long, group_vars)

    for subdf in gdf
        shares = subdf[!, share_var]

        group_vals = Dict{Symbol,Any}()
        for g in group_vars
            group_vals[g] = subdf[1, g]
        end

        counts = zeros(Int, bins)

        for x in shares
            if ismissing(x) || isnan(x)
                continue
            end

            if x == 1.0
                bin_idx = bins
            else
                bin_idx = searchsortedlast(breaks, x)
                bin_idx = clamp(bin_idx, 1, bins)
            end
            counts[bin_idx] += 1
        end

        total_count = sum(counts)

        for b in 1:bins
            row = (
                sample = sample_label,
                series = String(share_var),
                bin = b,
                bin_left = breaks[b],
                bin_right = breaks[b+1],
                bin_mid = mids[b],
                count = counts[b],
                share = total_count > 0 ? counts[b] / total_count : NaN
            )

            row_full = merge(NamedTuple{Tuple(keys(group_vals))}(Tuple(values(group_vals))), row)
            push!(rows, row_full)
        end
    end

    DataFrame(rows)
end

# Combined observed + predicted histogram table
function Build_Observed_Predicted_Histograms(
    df_long;
    group_vars = [:product],
    bins = 10,
    sample_label = "all"
)
    hist_obs = Build_Share_Histogram_Table(
        df_long;
        share_var = :observed_share,
        group_vars = group_vars,
        bins = bins,
        sample_label = sample_label
    )

    hist_pred = Build_Share_Histogram_Table(
        df_long;
        share_var = :predicted_share,
        group_vars = group_vars,
        bins = bins,
        sample_label = sample_label
    )

    vcat(hist_obs, hist_pred)
end

# Plot helpers
function plot_share_histograms_by_product(
    df;
    share_var::Symbol,
    bins = 10,
    product_names = ["Invokana", "Jardiance", "Farxiga"],
    plot_title = ""
)
    plt_list = Plots.Plot[]

    for prod in product_names
        d = df[df.product .== prod, :]

        p = histogram(
            d[!, share_var];
            bins = bins,
            legend = false,
            title = prod,
            xlabel = "Market Share",
            ylabel = "Count"
        )

        push!(plt_list, p)
    end

    plot(
        plt_list...;
        layout = (1, 3),
        size = (1200, 420),
        plot_title = plot_title,
        plot_titlefontsize = 16,
        left_margin = 8Plots.mm,
        right_margin = 4Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm
    )
end

function plot_share_overlay_histograms_by_product(
    df;
    bins = 10,
    normalize = :pdf,
    product_names = ["Invokana", "Jardiance", "Farxiga"],
    plot_title = ""
)
    plt_list = Plots.Plot[]

    for prod in product_names
        d = df[df.product .== prod, :]

        p = histogram(
            d.observed_share;
            bins = bins,
            normalize = normalize,
            alpha = 0.5,
            label = "Observed",
            title = prod,
            xlabel = "Market Share",
            ylabel = "Density",
            legend = :topright
        )

        histogram!(
            p,
            d.predicted_share;
            bins = bins,
            normalize = normalize,
            alpha = 0.5,
            label = "Predicted"
        )

        push!(plt_list, p)
    end

    plot(
        plt_list...;
        layout = (1, 3),
        size = (1200, 420),
        plot_title = plot_title,
        plot_titlefontsize = 16,
        left_margin = 8Plots.mm,
        right_margin = 4Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm
    )
end

function plot_share_overlay_stephists_by_product(
    df;
    bins = 10,
    normalize = :pdf,
    product_names = ["Invokana", "Jardiance", "Farxiga"],
    plot_title = ""
)
    plt_list = Plots.Plot[]

    for prod in product_names
        d = df[df.product .== prod, :]

        p = stephist(
            d.observed_share;
            bins = bins,
            normalize = normalize,
            linewidth = 2,
            label = "Observed",
            title = prod,
            xlabel = "Market Share",
            ylabel = "Density",
            legend = :topright
        )

        stephist!(
            p,
            d.predicted_share;
            bins = bins,
            normalize = normalize,
            linewidth = 2,
            label = "Predicted"
        )

        push!(plt_list, p)
    end

    plot(
        plt_list...;
        layout = (1, 3),
        size = (1200, 420),
        plot_title = plot_title,
        plot_titlefontsize = 16,
        left_margin = 8Plots.mm,
        right_margin = 4Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm
    )
end

function plot_share_density_by_product(
    df;
    product_names = ["Invokana", "Jardiance", "Farxiga"],
    plot_title = ""
)
    plt_list = Plots.Plot[]

    for prod in product_names
        d = df[df.product .== prod, :]

        p = density(
            d.observed_share;
            linewidth = 2,
            label = "Observed",
            title = prod,
            xlabel = "Market Share",
            ylabel = "Density",
            legend = :topright
        )

        density!(
            p,
            d.predicted_share;
            linewidth = 2,
            label = "Predicted"
        )

        push!(plt_list, p)
    end

    plot(
        plt_list...;
        layout = (1, 3),
        size = (1200, 420),
        plot_title = plot_title,
        plot_titlefontsize = 16,
        left_margin = 8Plots.mm,
        right_margin = 4Plots.mm,
        top_margin = 10Plots.mm,
        bottom_margin = 8Plots.mm
    )
end

function Predicted_Share_Data(extreme_share_df)

    # Build exports.
    # Raw long data for plotting/export
    product_share_raw = Build_Product_Share_Raw_Data(extreme_share_df)

    # Quantiles of inside prescribing
    inside_presc_quantiles = Summarize_Inside_Presc_Quantiles(extreme_share_df)

    # Choose high-prescriber cutoff (adjust if desired)
    high_prescriber_cutoff = 25

    product_share_raw_high = product_share_raw[
        product_share_raw.inside_total_observed .> high_prescriber_cutoff, :
    ]

    # Histogram-ready tables
    share_hist_all = Build_Observed_Predicted_Histograms(
        product_share_raw;
        group_vars = [:product],
        bins = 10,
        sample_label = "all"
    )

    share_hist_high = Build_Observed_Predicted_Histograms(
        product_share_raw_high;
        group_vars = [:product],
        bins = 10,
        sample_label = "high_prescriber"
    )

    # Optional: also by physician type if useful later
    share_hist_all_by_type = Build_Observed_Predicted_Histograms(
        product_share_raw;
        group_vars = [:product, :physician_type],
        bins = 10,
        sample_label = "all"
    )

    share_hist_high_by_type = Build_Observed_Predicted_Histograms(
        product_share_raw_high;
        group_vars = [:product, :physician_type],
        bins = 10,
        sample_label = "high_prescriber"
    )

    # Plots
    p_obs_all = plot_share_histograms_by_product(
        product_share_raw;
        share_var = :observed_share,
        bins = 10,
        plot_title = "Observed Distribution of Physician-Year Market Shares"
    )
    display(p_obs_all)

    p_pred_all = plot_share_histograms_by_product(
        product_share_raw;
        share_var = :predicted_share,
        bins = 10,
        plot_title = "Predicted Distribution of Physician-Year Market Shares"
    )
    display(p_pred_all)

    p_overlay_all = plot_share_overlay_histograms_by_product(
        product_share_raw;
        bins = 10,
        normalize = :pdf,
        plot_title = "Observed vs Predicted Physician-Year Market Shares"
    )
    display(p_overlay_all)

    p_steps_all = plot_share_overlay_stephists_by_product(
        product_share_raw;
        bins = 10,
        normalize = :pdf,
        plot_title = "Observed vs Predicted Physician-Year Market Shares"
    )
    display(p_steps_all)

    p_density_all = plot_share_density_by_product(
        product_share_raw;
        plot_title = "Observed vs Predicted Physician-Year Market Shares"
    )
    display(p_density_all)

    p_obs_high = plot_share_histograms_by_product(
        product_share_raw_high;
        share_var = :observed_share,
        bins = 10,
        plot_title = "Observed Distribution of Physician-Year Market Shares: High Prescribers"
    )
    display(p_obs_high)

    p_pred_high = plot_share_histograms_by_product(
        product_share_raw_high;
        share_var = :predicted_share,
        bins = 10,
        plot_title = "Predicted Distribution of Physician-Year Market Shares: High Prescribers"
    )
    display(p_pred_high)

    p_overlay_high = plot_share_overlay_histograms_by_product(
        product_share_raw_high;
        bins = 10,
        normalize = :pdf,
        plot_title = "Observed vs Predicted Physician-Year Market Shares: High Prescribers"
    )
    display(p_overlay_high)

    p_steps_high = plot_share_overlay_stephists_by_product(
        product_share_raw_high;
        bins = 50,
        normalize = :pdf,
        plot_title = "Observed vs Predicted Physician-Year Market Shares: High Prescribers"
    )
    display(p_steps_high)

    return (p_obs_all=p_obs_all,
            p_pred_all = p_pred_all,
            p_overlay_all = p_overlay_all,
            p_steps_all = p_steps_all,
            p_density_all = p_density_all, 
            p_obs_high = p_obs_high, 
            p_pred_high = p_pred_high, 
            p_overlay_high = p_overlay_high, 
            p_steps_high = p_steps_high),

            (product_share_raw = product_share_raw,
            product_share_raw_high = product_share_raw_high,
            inside_presc_quantiles = inside_presc_quantiles,
            share_hist_all = share_hist_all,
            share_hist_high = share_hist_high,
            share_hist_all_by_type = share_hist_all_by_type,
            share_hist_high_by_type = share_hist_high_by_type)
end