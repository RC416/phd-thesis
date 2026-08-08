#=
Script for counterfactual analysis.

Load parameter estimates and data.
Specify counterfactual specs.
Run counterfactual specs and record results.
Diagnostics: Status Quo correctly emulates real data and fitted equilibrium.
Diagnostics: Fixed point convergence for simulated detailing choices.
=#

using Plots, DataFrames, CSV, Serialization
include("functions - data.jl")
informative_detailing = true; include("functions - model.jl")
include("functions - counterfactuals.jl")

# Load parameter estimates.
script_dir = dirname(abspath(@__FILE__))
Model_Parameters_Estimated = deserialize(joinpath(script_dir, "Estimation", "Estimates", "Model_Parameters_Estimated.jls"))
n_estimated_individuals = length(Model_Parameters_Estimated.cᵖᵢ)

# Load dataset.
n_subset = 10000
Data = load_data(min(n_subset, n_estimated_individuals))
Static_Environment = initialize_static_environment(Data)

# If using persuasive detailing:
#informative_detailing = false; include("functions - model.jl")

# One likelihood run to get predicted supply/demand given these parameters.
_ = Log_Likelihood_Detailing_Market(Model_Parameters_Estimated, initialize_environment(Float64, Data, Static_Environment), Data)

# Output location.
counterfactual_path = joinpath(script_dir, "Counterfactuals")
mkpath(counterfactual_path)
mkpath(joinpath(counterfactual_path, "Diagnostics"))
mkpath(joinpath(counterfactual_path, "Convergence Diagnostics", "Full"))
mkpath(joinpath(counterfactual_path, "Convergence Diagnostics", "Summary"))

# Counterfactual specifications.
specs = [
    Counterfactual_Spec(name = "Status Quo")
    Counterfactual_Spec(name = "No Detailing", no_detailing = true)
    Counterfactual_Spec(name = "Unlimited Demand", physician_cost_multiplier = 0.0)
    Counterfactual_Spec(name = "Unlimited Supply", firm_cost_multiplier = 0.0)
    Counterfactual_Spec(name = "Max Detailing", force_detailing_value = maximum(Static_Environment.detailing_values))
    Counterfactual_Spec(name = "Full Information", full_consideration = true)
    Counterfactual_Spec(name = "Remove physician-brand heterogeneity", remove_physician_brand_heterogeneity = true)
    Counterfactual_Spec(name = "Physician-period detailing cap (3)", detailing_cap_per_physician_period = 3)
    Counterfactual_Spec(name = "Firm Cost Multiplier 0.5", firm_cost_multiplier = 0.5)
]

cf_results = Run_Counterfactual_Set(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    specs;
    max_iterations = 100,
    tolerance = 1e-6,
    relaxation = 0.5
)

# Report and record results.
cf_results.period_summary_all
CSV.write(joinpath(counterfactual_path, "counterfactual_results.csv"), cf_results.period_summary_all)

# Diagnostics: Data vs fitted equilibrium vs simulated Status Quo.
status_quo_diagnostic_table = Status_Quo_Fit(
    Model_Parameters_Estimated,
    Static_Environment,
    Data,
    cf_results.outputs[1];
    detail_unit = :physician
)

CSV.write(
    joinpath(counterfactual_path, "Diagnostics", "status_quo_fit.csv"),
    status_quo_diagnostic_table
)

# Diagnostics: fixed point convergence for each counterfactual spec.
for (index, spec) in enumerate(specs)

    # Get name and output.
    cf_name = spec.name
    cf_output = cf_results.outputs[index]

    # Full diagnostics.
    diag_df = Build_Counterfactual_Diagnostic_DataFrame(
        cf_output.micro,
        cf_output.convergence,
        cf_output.spec,
        Data
    )

    # Record diagnostics.
    CSV.write(joinpath(counterfactual_path, "Convergence Diagnostics", "Full", "counterfactual_diagnostics_full_$(cf_name).csv"), diag_df)
    CSV.write(joinpath(counterfactual_path, "Convergence Diagnostics", "Summary", "counterfactual_diagnostics_summary_$(cf_name).csv"), Summarize_Counterfactual_Diagnostics(diag_df))
end