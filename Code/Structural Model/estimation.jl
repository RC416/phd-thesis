#=
Script for model estimation.

0.0 - Data and estimation options.
1.0 - Model setup.
2.0 - Estimation.

4.0 - Compute prescription-market SEs (demand parameters only).
4.1 - Compute detailing-market SEs (supply / detailing parameters only).
4.2 - Save outputs.
4.3 - Analyze drug quality estimates over time.
4.4 - Distribution of λᵢ estimates.
4.5 - Distribution of cᵖᵢ estimates.
4.6 - CCP and Consideration Probabilities for select physician.

5.0 - Prescription market diagnostics.
6.0 - Detailing market diagnostics.

7.0 - Extreme share diagnostics.
7.1 - Predicted share diagnostics by product.
7.2 - Plots of predicted shares.
=#

using Distributions, StatsBase, LinearAlgebra, Plots, ForwardDiff, ADTypes,
    Optim, DataFrames, CSV, Serialization, StatsPlots

script_dir = dirname(abspath(@__FILE__))
mkpath(joinpath(script_dir, "Estimation"))
mkpath(joinpath(script_dir, "Estimation", "Estimates"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Consideration Probabilities"))
mkpath(joinpath(script_dir, "Estimation", "Diagnostics", "Detailing Market"))
 
# -----------------------------------------------------------------------------
# 0.0 - Data and estimation options.
# -----------------------------------------------------------------------------
include_detailing_demand = true             # false => assume physicians accept all detailing; detailing is purely a firm problem
prescription_demand_heterogeneity = false   # false => no physician-product FE, only observed heterogeneity
firms_know_patient_numbers = true           # false => firms make reduced form prediction for patient numbers, instead of full information
informative_detailing = true                # false => detailing enters utility (through β) instead of consideration (λ)
include_post_covid = true                   # false => exclude periods beyond 2019

include("functions - data.jl")
include("functions - model.jl")
include("functions - estimation.jl")

n_individuals = 10000 # any value above ~244K runs the full dataset
Data = load_data(n_individuals, min_choice_threshold = 0.0, min_total_patients = 0.0, include_post_covid = include_post_covid)

# -----------------------------------------------------------------------------
# 1.0 - Model setup.
# -----------------------------------------------------------------------------
# Initial/guess parameter values.
if prescription_demand_heterogeneity
    λ = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
else
    λ = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]  # extra parameters for observed physician characteristics
end

if informative_detailing
    β = Vector{Float64}()
else 
    λ = λ[4:lastindex(λ)]   # replace detailing consideration parameters...
    β = [0.1, 0.1, 0.1]     # ... with utility parameters
end

λᵢ = zeros(Data.n_individuals)
σ_λᵢ = [5.0]

if include_post_covid
    α = [-4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;
        -4.0 -2.0 -3.0;]
else
    α = [-4.0 -2.0 -3.0;
    -4.0 -2.0 -3.0;
    -4.0 -2.0 -3.0;
    -4.0 -2.0 -3.0;]
end

cᶠ = [0.00, 0.00, 0.00, 0.00, 0.00]
cᵖ = [-0.5]       
cᵖᵢ = zeros(Data.n_individuals)
σ_cᵖᵢ = [100.0]
σ = [1.0, 1.0]

Model_Parameters_Guess = Model_Parameter_Struct(λ, λᵢ, σ_λᵢ, α, β, cᶠ, cᵖ, cᵖᵢ, σ_cᵖᵢ, σ)

# Initialize static environment components.
Static_Environment = initialize_static_environment(Data, firms_know_patient_numbers = firms_know_patient_numbers)

# -----------------------------------------------------------------------------
# 2.0 - Estimation.
# -----------------------------------------------------------------------------
Model_Parameters_Initial = deepcopy(Model_Parameters_Guess)

if informative_detailing
    active_blocks = [:α, :λ]
else
    active_blocks = [:α, :λ, :β]
end

active_index = get_active_indices(Model_Parameters_Initial, active_blocks)

estimation_results_prescription_homogeneous = Estimate_Prescription_Market_Common_Parameters_Restricted(
    Model_Parameters_Initial,
    Static_Environment,
    Data,
    active_index;
    iterations = 1000,
    show_trace = true,
    g_abstol = 1e-6,
    f_abstol = 1e-6
)

Model_Parameters_Prescription = deepcopy(
    estimation_results_prescription_homogeneous.Model_Parameters_Updated
)

# Prescription market with physician effects λᵢ
estimation_results_prescription_full = Estimate_Prescription_Market_With_Physician_Effects(
    Model_Parameters_Prescription,
    Static_Environment,
    Data,
    prescription_demand_heterogeneity;
    common_blocks = [:α, :λ, :β],
    n_outer_iterations = 25,
    show_trace_common = true,
    common_iterations = 1000,
    g_abstol = 1e-6,
    f_abstol = 1e-6,
    physician_iterations = 1000,
    physician_g_abstol = 1e-6,
    physician_f_abstol = 1e-6
)

display(plot(estimation_results_prescription_full.logL_path, xlabel="outer iteration count", label="log likelihood", title="Prescription Market"))

Model_Parameters_Prescription_Estimated =
    estimation_results_prescription_full.Model_Parameters_Estimated

# Detailing market (conditional on prescription estimates).
Model_Parameters_Initial = deepcopy(Model_Parameters_Prescription_Estimated)

estimation_results_full = Estimate_Detailing_Market_With_Physician_Effects(
    Model_Parameters_Initial,
    Static_Environment,
    Data,
    include_detailing_demand;
    common_blocks = [:cᵖ, :cᶠ, :σ],
    n_outer_iterations = 10,
    show_trace_common = true,
    common_iterations = 1000,
    g_abstol = 5e-3,
    f_abstol = 1e-6,
    physician_iterations = 100,
    physician_g_abstol = 1e-6,
    physician_f_abstol = 1e-6
)

display(plot(estimation_results_full.logL_path, xlabel="outer iteration count", label="log likelihood", title="Detailing Market"))

# Final parameter object.
Model_Parameters_Estimated = estimation_results_full.Model_Parameters_Estimated

# -----------------------------------------------------------------------------
# 4.0 - Compute prescription-market SEs (demand parameters only)
# -----------------------------------------------------------------------------
# These are based on the prescription likelihood only.
prescription_se_results = Compute_Prescription_Standard_Errors(
    Model_Parameters_Prescription_Estimated,
    Static_Environment,
    Data;
    active_blocks = active_blocks,
    use_pinv = false
)

prescription_parameter_table = prescription_se_results.results_table
prescription_parameter_table_pretty = Make_Pretty_Parameter_Table(
    prescription_parameter_table;
    digits = 4
)

println("--------------------------------------------------")
println("Prescription parameter estimates table (excluding λᵢ)")
println("--------------------------------------------------")
show(prescription_parameter_table_pretty, allrows = true, allcols = true)
println()

println("--------------------------------------------------")
println("Prescription Hessian diagnostics")
println("--------------------------------------------------")
prescription_hess_diag = Hessian_Diagnostics(prescription_se_results.hessian)
println("Min eigenvalue:  ", prescription_hess_diag.min_eigenvalue)
println("Max eigenvalue:  ", prescription_hess_diag.max_eigenvalue)
println("Condition number:", prescription_hess_diag.condition_number)
println("Rank:            ", prescription_hess_diag.rank)
println("Dimension:       ", prescription_hess_diag.dimension)
println("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 4.1 - Compute detailing-market SEs (supply / detailing parameters only)
# -----------------------------------------------------------------------------
# These are based on the detailing likelihood only.
if include_detailing_demand
    detailing_se_results = Compute_Detailing_Standard_Errors(
        Model_Parameters_Estimated,
        Static_Environment,
        Data;
        active_blocks = [:cᶠ, :cᵖ, :σ],
        use_pinv = false
    )
else
    detailing_se_results = Compute_Detailing_Standard_Errors(
    Model_Parameters_Estimated,
    Static_Environment,
    Data;
    active_blocks = [:cᶠ, :σ],
    use_pinv = false
    )
end

detailing_parameter_table = detailing_se_results.results_table
detailing_parameter_table_pretty = Make_Pretty_Parameter_Table(
    detailing_parameter_table;
    digits = 4
)

println("--------------------------------------------------")
println("Detailing parameter estimates table (excluding cᵖᵢ)")
println("--------------------------------------------------")
show(detailing_parameter_table_pretty, allrows = true, allcols = true)
println()

println("--------------------------------------------------")
println("Detailing Hessian diagnostics")
println("--------------------------------------------------")
detailing_hess_diag = Hessian_Diagnostics(detailing_se_results.hessian)
println("Min eigenvalue:  ", detailing_hess_diag.min_eigenvalue)
println("Max eigenvalue:  ", detailing_hess_diag.max_eigenvalue)
println("Condition number:", detailing_hess_diag.condition_number)
println("Rank:            ", detailing_hess_diag.rank)
println("Dimension:       ", detailing_hess_diag.dimension)
println("--------------------------------------------------")

# -----------------------------------------------------------------------------
# 4.2 - Save estimation outputs.
# -----------------------------------------------------------------------------
CSV.write(joinpath(script_dir, "Estimation", "Estimates", "prescription_parameter_table_pretty.csv"), prescription_parameter_table_pretty)
CSV.write(joinpath(script_dir, "Estimation", "Estimates", "detailing_parameter_table_pretty.csv"), detailing_parameter_table_pretty)

serialize(joinpath(script_dir, "Estimation", "Estimates", "Model_Parameters_Prescription_Estimated.jls"), Model_Parameters_Prescription_Estimated)
serialize(joinpath(script_dir, "Estimation", "Estimates", "Model_Parameters_Estimated.jls"), Model_Parameters_Estimated)

# To load later:
# Model_Parameters_Prescription_Estimated = deserialize(joinpath(script_dir, "Estimates", "Model_Parameters_Prescription_Estimated.jls"))
# Model_Parameters_Estimated = deserialize(joinpath(script_dir, "Estimates", "Model_Parameters_Estimated.jls"))

# -----------------------------------------------------------------------------
# 4.3 - Analyze drug quality estimates over time.
# -----------------------------------------------------------------------------
# Extract α matrix (assumed 7 x 3 for 2016:2022 x 3 inside drugs)
alpha_mat = Model_Parameters_Estimated.α

p_alpha, df_alpha = create_drug_quality_plot(alpha_mat)
display(p_alpha)

# Save figure
savefig(p_alpha, joinpath(script_dir, "Estimation", "Estimates", "alpha_by_drug_2016_2022.png"))

# Export raw data
CSV.write(
    joinpath(script_dir, "Estimation", "Estimates", "alpha_by_drug_2016_2022.csv"),
    df_alpha
)

# -----------------------------------------------------------------------------
# 4.4 - Distribution of λᵢ estimates.
# -----------------------------------------------------------------------------
λi = DataFrame(λi = Model_Parameters_Estimated.λᵢ)

# Plot histograms separately by product
p = histogram(
    λi.λi;
    bins = 50,
    title = prod,
    xlabel = "λᵢ",
    ylabel = "Count",
    legend = false
)

p_lambda_hist = plot(
    p;
    layout = (1, 3),
    size = (1200, 420),
    plot_title = "Distribution of λᵢ Across Physicians",
    plot_titlefontsize = 16,
    left_margin = 8Plots.mm,
    right_margin = 4Plots.mm,
    top_margin = 10Plots.mm,
    bottom_margin = 8Plots.mm
)

display(p_lambda_hist)

# Save figure
savefig(p_lambda_hist, joinpath(script_dir, "Estimation", "Estimates", "lambda_ij_histograms.png"))

# Export raw draws for plotting elsewhere
CSV.write(
    joinpath(script_dir, "Estimation", "Estimates", "lambda_ij_draws_long.csv"),
    λi
)

# -----------------------------------------------------------------------------
# 4.5 - Distribution of cᵖᵢ estimates (by physician group).
# Groups: Endo, Primary Care, Sole Proprietor, Male, All Others, All Physicians.
# -----------------------------------------------------------------------------

# Physician-specific detailing cost estimates
cpi = Model_Parameters_Estimated.cᵖᵢ

# Safety check: cᵖᵢ should be one value per physician
@assert length(cpi) == Data.n_individuals "Length of cᵖᵢ does not match Data.n_individuals."

# Build physician-level dataframe
df_cpi = DataFrame(
    physician = 1:Data.n_individuals,
    Physician_NPI = Data.Physician_NPI,
    cpi = cpi,
    Specialist_Endo = Data.Specialist_Endo,
    Specialist_Primary_Care = Data.Specialist_Primary_Care,
    Sole_Proprietor = Data.Sole_Proprietor,
    Gender_Male = Data.Gender_Male
)

# Assign mutually exclusive physician group
# Priority: Endo, then Primary Care, then Sole Proprietor, then Male, then All Others.
df_cpi.physician_group = ifelse.(
    df_cpi.Specialist_Endo .== 1.0,
    "Endocrinology",
    ifelse.(
        df_cpi.Specialist_Primary_Care .== 1.0,
        "Primary Care",
        ifelse.(
            df_cpi.Sole_Proprietor .== 1.0,
            "Sole Proprietor",
            ifelse.(
                df_cpi.Gender_Male .== 1.0,
                "Male",
                "All Others"
            )
        )
    )
)

# Panel order
group_order = [
    "Endocrinology",
    "Primary Care",
    "Sole Proprietor",
    "Male",
    "All Others",
    "All Physicians"
]

# Common x-axis limits so panels are comparable
xlims_cpi = extrema(skipmissing(df_cpi.cpi))

# Create one normalized histogram per group, plus all physicians
plots_by_group = [
    begin
        group_data = group_name == "All Physicians" ?
            df_cpi.cpi :
            df_cpi.cpi[df_cpi.physician_group .== group_name]

        n_group = length(group_data)

        histogram(
            group_data;
            bins = 50,
            normalize = :pdf,
            title = "$(group_name) (N = $(n_group))",
            xlabel = "cᵖᵢ",
            ylabel = "Density",
            legend = false,
            xlims = xlims_cpi,
            left_margin = 6Plots.mm,
            right_margin = 3Plots.mm,
            top_margin = 6Plots.mm,
            bottom_margin = 6Plots.mm
        )
    end
    for group_name in group_order
]

# Combine panels
p_cpi_hist_panels = plot(
    plots_by_group...;
    layout = (3, 2),
    size = (1000, 850),
    plot_title = "Distribution of Physician-Specific Detailing Costs (cᵖᵢ) by Physician Group",
    plot_titlefontsize = 15
)

display(p_cpi_hist_panels)

# Save figure
savefig(p_cpi_hist_panels, joinpath(script_dir, "Estimation", "Estimates", "cpi_histogram.png"))

# Export raw draws
CSV.write(
    joinpath(script_dir, "Estimation", "Estimates", "cpi_draws.csv"),
    df_cpi
)

# -----------------------------------------------------------------------------
# 4.6 - CCP and Consideration Probabilities for select physician.
# -----------------------------------------------------------------------------
# User inputs.
i_plot = 33          # physician index
t_plot = 4           # period index
j_plot = 2           # inside product index: 1, 2, or 3
d_grid = Static_Environment.detailing_values

df_consideration_ccp, p_consideration_ccp = consideration_ccp_analysis(i_plot, t_plot, j_plot, d_grid)
display(p_consideration_ccp)

savefig(
    p_consideration_ccp,
    joinpath(
        script_dir, "Estimation", "Diagnostics", "Prescription Market", "Consideration Probabilities",
        "consideration_and_ccp_vs_detailing_i$(i_plot)_t$(t_plot)_j$(j_plot).png"
    )
)

# Export raw data
CSV.write(
    joinpath(
        script_dir, "Estimation", "Diagnostics", "Prescription Market", "Consideration Probabilities",
        "consideration_and_ccp_vs_detailing_i$(i_plot)_t$(t_plot)_j$(j_plot).csv"
    ),
    df_consideration_ccp
)

# -----------------------------------------------------------------------------
# 5.0 - Prescription market diagnostics
# -----------------------------------------------------------------------------
# Run diagnostics.
prescription_diagnostics = Compute_Prescription_Diagnostics(
    Model_Parameters_Estimated,
    Static_Environment,
    Data
)

prescription_overall_table = Round_Table(prescription_diagnostics.overall_table; digits = 4)
prescription_positive_table = Round_Table(prescription_diagnostics.positive_table; digits = 4)

prescription_by_type_table = Round_Table(prescription_diagnostics.by_type_table; digits = 4)
prescription_by_type_positive_table = Round_Table(prescription_diagnostics.by_type_positive_table; digits = 4)

prescription_by_year_table = Round_Table(prescription_diagnostics.by_year_table; digits = 4)
prescription_by_year_positive_table = Round_Table(prescription_diagnostics.by_year_positive_table; digits = 4)

# Save tables.
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_overall.csv"), prescription_overall_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_positive.csv"), prescription_positive_table)

CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_by_type.csv"), prescription_by_type_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_by_type_positive.csv"), prescription_by_type_positive_table)

CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_by_year.csv"), prescription_by_year_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Aggregate Diagnostics", "prescription_diagnostics_by_year_positive.csv"), prescription_by_year_positive_table)

# -----------------------------------------------------------------------------
# 6.0 - Detailing market diagnostics.
# -----------------------------------------------------------------------------
# Re-fresh detailing supply and demand from parameter estimates.
Environment = initialize_environment(Float64, Data, Static_Environment)
Log_Likelihood_Detailing_Market(Model_Parameters_Estimated, Environment, Data)

# Run diagnostics
detailing_diagnostics = Compute_Detailing_Diagnostics(Data)

detailing_overall_table = Round_Table(detailing_diagnostics.overall_table; digits = 4)
detailing_positive_table = Round_Table(detailing_diagnostics.positive_table; digits = 4)

detailing_by_type_table = Round_Table(detailing_diagnostics.by_type_table; digits = 4)
detailing_by_type_positive_table = Round_Table(detailing_diagnostics.by_type_positive_table; digits = 4)

detailing_by_year_table = Round_Table(detailing_diagnostics.by_year_table; digits = 4)
detailing_by_year_positive_table = Round_Table(detailing_diagnostics.by_year_positive_table; digits = 4)

detailing_binding_by_type = Round_Table(detailing_diagnostics.binding_by_type; digits = 4)
detailing_binding_by_year = Round_Table(detailing_diagnostics.binding_by_year; digits = 4)

# case-based tables.
detailing_by_case_table = Round_Table(detailing_diagnostics.by_case_table; digits = 4)
detailing_binding_by_case = Round_Table(detailing_diagnostics.binding_by_case; digits = 4)

# Physician classification.
physician_classification = detailing_diagnostics.physician_classification

# cᵖᵢ distribution by case.
cpi_by_case = Round_Table(
    Summarize_Cpi_By_Case(
        physician_classification,
        Model_Parameters_Estimated
    );
    digits = 4
)

# Save tables
base_path = joinpath(script_dir, "Estimation", "Diagnostics", "Detailing Market")

CSV.write(joinpath(base_path, "detailing_diagnostics_overall.csv"), detailing_overall_table)
CSV.write(joinpath(base_path, "detailing_diagnostics_positive.csv"), detailing_positive_table)

CSV.write(joinpath(base_path, "detailing_diagnostics_by_type.csv"), detailing_by_type_table)
CSV.write(joinpath(base_path, "detailing_diagnostics_by_type_positive.csv"), detailing_by_type_positive_table)

CSV.write(joinpath(base_path, "detailing_diagnostics_by_year.csv"), detailing_by_year_table)
CSV.write(joinpath(base_path, "detailing_diagnostics_by_year_positive.csv"), detailing_by_year_positive_table)

CSV.write(joinpath(base_path, "detailing_binding_by_type.csv"), detailing_binding_by_type)
CSV.write(joinpath(base_path, "detailing_binding_by_year.csv"), detailing_binding_by_year)

CSV.write(joinpath(base_path, "detailing_diagnostics_by_case.csv"), detailing_by_case_table)
CSV.write(joinpath(base_path, "detailing_binding_by_case.csv"), detailing_binding_by_case)

CSV.write(joinpath(base_path, "physician_classification.csv"), physician_classification)
CSV.write(joinpath(base_path, "cpi_by_case.csv"), cpi_by_case)

# -----------------------------------------------------------------------------
# 7.0 - Extreme-share diagnostics.
# -----------------------------------------------------------------------------
# Run diagnostics.
extreme_share_df, extreme_share_overall, extreme_share_gap_table, extreme_share_by_type, extreme_share_by_year, extreme_share_by_volume =
    Extreme_Share_Diagnostics(Model_Parameters_Estimated, Static_Environment, Data)

# Save
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_diagnostics_overall.csv"), extreme_share_overall)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_diagnostics_gap_table.csv"), extreme_share_gap_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_diagnostics_by_type.csv"), extreme_share_by_type)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_diagnostics_by_year.csv"), extreme_share_by_year)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_diagnostics_by_volume.csv"), extreme_share_by_volume)

# -----------------------------------------------------------------------------
# 7.1 - Share distribution diagnostics by product.
# -----------------------------------------------------------------------------
# Run product share diagnostics.
product_share_df = Build_Product_Share_Distribution_DataFrame(extreme_share_df)

product_share_distribution_table = Round_Table(
    Summarize_Share_Distribution_By_Product(product_share_df);
    digits = 4
)

product_share_moments_table = Round_Table(
    Summarize_Share_Moments_By_Product(product_share_df);
    digits = 4
)

product_share_moments_by_year_table = Round_Table(
    Summarize_Share_Moments_By_Product_And_Year(product_share_df);
    digits = 4
)

# Save.
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_product_distribution.csv"), product_share_distribution_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_product_moments.csv"), product_share_moments_table)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Extreme Shares", "extreme_share_product_moments_by_year.csv"), product_share_moments_by_year_table)

# -----------------------------------------------------------------------------
# 7.2 - Plots of predicted shares.
# -----------------------------------------------------------------------------
plots, plot_data = Predicted_Share_Data(extreme_share_df)

# Save plots.
savefig(plots.p_obs_all, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_observed_all.png"))
savefig(plots.p_pred_all, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_predicted_all.png"))
savefig(plots.p_overlay_all, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_overlay_all.png"))
savefig(plots.p_steps_all, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_stephist_overlay_all.png"))

savefig(plots.p_obs_high, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_observed_high_prescribers.png"))
savefig(plots.p_pred_high, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_predicted_high_prescribers.png"))
savefig(plots.p_overlay_high, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_hist_overlay_high_prescribers.png"))
savefig(plots.p_steps_high, joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "share_stephist_overlay_high_prescribers.png"))

# Save exports.
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_raw_product_shares.csv"), plot_data.product_share_raw)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_raw_product_shares_high_prescribers.csv"), plot_data.product_share_raw_high)

CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_inside_presc_quantiles.csv"), plot_data.inside_presc_quantiles)

CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_histograms_all.csv"), plot_data.share_hist_all)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_histograms_high_prescribers.csv"), plot_data.share_hist_high)

CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_histograms_all_by_type.csv"), plot_data.share_hist_all_by_type)
CSV.write(joinpath(script_dir, "Estimation", "Diagnostics", "Prescription Market", "Predicted Shares", "extreme_share_histograms_high_prescribers_by_type.csv"), plot_data.share_hist_high_by_type)