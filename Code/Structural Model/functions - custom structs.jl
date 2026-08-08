#=
This script contains custom data structures used in most other scripts.
These structs enclose data and key parameters into single objects for easily
passing between functions and avoiding the use of global variables.
It also contains helpful functions for working with structs.

The structs:
    1. Data_Struct: stores simulated or real observations (states and choices). 
    2. Environment_Struct: stores model information (numbers of variables), 
    available states and choices, and preallocated arrays used by functions.
    3. Model_Parameter_Struct: stores the utility/cost parameters, transition
    probabilities, and additonal parameters used in both NFXP and PSE methods.

The functions:
    1. Helpful functions for working with structs.
=#

# Required packages.
using Parameters

# -------------------------------------------------------------------------------------------
# 1. Structs used to store data, other model information, and parameters.
# -------------------------------------------------------------------------------------------
@with_kw struct Data_Struct
    
    # Current period observables.
    Choice_Count::Array{Float64, 3}
    Choice_Probabilities::Array{Float64, 3}
    Patient_Count::Array{Float64, 2}
    Detailing_Count::Array{Float64, 3}

    # Past period observables.
    Past_Detailing_Count::Array{Float64, 3}
    Used_Last_Period::Array{Float64, 3}

    # Other observables.
    DTCA_Proxy::Array{Float64, 3}
    Specialist_Endo::Array{Float64, 1}
    Specialist_Cardio_Renal::Array{Float64, 1}
    Specialist_Primary_Care::Array{Float64, 1}
    Gender_Male::Array{Float64, 1}
    Sole_Proprietor::Array{Float64, 1}
    Physician_NPI::Array{Int64, 1}

    # Detailing instrument and residuals.
    Detailing_IV_ZIP_LOO::Array{Float64, 3}
    Detailing_Residuals::Array{Float64, 4}

    # Predicted supply and demand for debugging and interpretation.
    Detailing_Supply::Array{Float64, 3}
    Detailing_Demand::Array{Float64, 3}

    # Flag for physician-periods and physician-period-drugs with/without observations.
    Observed_it::Array{Bool, 2}
    Observed::Array{Bool, 3}

    # Array dimensions.
    n_choices::Int64
    n_inside_choices::Int64
    n_periods::Int64
    n_individuals::Int64
end

@with_kw mutable struct Model_Parameter_Struct{T}
    λ::Array{T, 1}      # consideration set parameters
    λᵢ::Array{T, 1}     # heterogeneous consideration set parameters 
    σ_λᵢ::Array{T, 1}   # variance of heterogeneous consideration set parameters 
    α::Array{T, 2}      # brand quality parameters
    β::Array{T, 1}      # choice utility parameters (other than α)
    cᶠ::Array{T, 1}     # firm detailing  cost parameters 
    cᵖ::Array{T, 1}     # physician detailing homogeneous cost parameters
    cᵖᵢ::Array{T, 1}    # physician detailing heterogeneous cost parameters 
    σ_cᵖᵢ::Array{T, 1}  # variance of physician heterogeneous cost parameters
    σ::Array{T, 1}      # detailing market error term variances
end

# Environment objects that do not depend on type.
@with_kw struct Static_Environment_Struct

    # Precalculated choice sets.
    choice_sets::Vector{Vector{Int64}}

    # Grid of possible detailing values.
    detailing_values::Array{Float64, 1}

    # Beliefs about patient counts.
    Nᶠ::Array{Float64, 2}       # firm beliefs about patient numbers
    Nᵖ::Array{Float64, 2}       # physician beliefs about patient numbers

    # Fixed settings for detailing solution.
    n_best_response_iterations::Int64
end

# Prescription workspace: typed scratch arrays used in demand / CCP calculation.
@with_kw mutable struct Prescription_Workspace_Struct{T}

    # Preallocated arrays for CCP calculation.
    choice_set_probabilities::Array{T, 1}
    exp_u::Array{T, 1}
    u_physician_values::Vector{T}
    u_patient_values::Vector{T}
    CCP::Array{T, 1}
    X::Array{T, 2}
end

# Detailing workspace: typed scratch arrays used in detailing calculations.
@with_kw mutable struct Detailing_Workspace_Struct{T}

    # Preallocated arrays for best response / profit calculations.
    Π::Array{T, 1}        # firm profits as a function of detailing
    B::Array{T, 1}        # physician profits as a function of detailing
end

# Full environment: static objects + typed workspaces.
@with_kw mutable struct Environment_Struct{T}

    static::Static_Environment_Struct
    prescription_workspace::Prescription_Workspace_Struct{T}
    detailing_workspace::Detailing_Workspace_Struct{T}
end

# -------------------------------------------------------------------------------------------
# 1. Helpful functions for working with structs.
# -------------------------------------------------------------------------------------------
# Convert a parameter struct into a vector of all the values containted in the struct.
function struct_to_vector(Model_Parameters)

    struct_values = [vec(getfield(Model_Parameters, field)) for field in fieldnames(typeof(Model_Parameters))]
    values_vector = vcat(struct_values...)

    return values_vector
end

# Convert from a vector of values to a parameters struct.
function vector_to_struct(vector::AbstractVector, example_struct)
    
    next_vector_index = 1
    struct_fields = Vector{Any}()

    for field in fieldnames(typeof(example_struct))
        field_values = getfield(example_struct, field)
        field_length = length(field_values)
        field_size = size(field_values)

        vector_values = vector[next_vector_index : next_vector_index + field_length - 1]
        reshaped_vector = reshape(copy(vector_values), field_size)
        push!(struct_fields, reshaped_vector)

        next_vector_index += field_length
    end

    return Model_Parameter_Struct(struct_fields...)
end

# Parameter block lengths.
function parameter_block_lengths(Model_Parameters)
    return (
        λ   = length(vec(Model_Parameters.λ)),
        λᵢ = length(vec(Model_Parameters.λᵢ)),
        σ_λᵢ = length(vec(Model_Parameters.σ_λᵢ)),
        α   = length(vec(Model_Parameters.α)),
        β   = length(vec(Model_Parameters.β)),
        cᶠ  = length(vec(Model_Parameters.cᶠ)),
        cᵖ  = length(vec(Model_Parameters.cᵖ)),
        cᵖᵢ = length(vec(Model_Parameters.cᵖᵢ)),
        σ_cᵖᵢ = length(vec(Model_Parameters.σ_cᵖᵢ)),
        σ   = length(vec(Model_Parameters.σ))
    )
end

# Parameter block indices in the same order as struct_to_vector().
function parameter_block_indices(Model_Parameters)
    L = parameter_block_lengths(Model_Parameters)

    start = 1

    idx_λ = start:(start + L.λ - 1)
    start += L.λ

    idx_λᵢ = start:(start + L.λᵢ - 1)
    start += L.λᵢ

    idx_σ_λᵢ = start:(start + L.σ_λᵢ - 1)
    start += L.σ_λᵢ

    idx_α = start:(start + L.α - 1)
    start += L.α

    idx_β = start:(start + L.β - 1)
    start += L.β

    idx_cᶠ = start:(start + L.cᶠ - 1)
    start += L.cᶠ

    idx_cᵖ = start:(start + L.cᵖ - 1)
    start += L.cᵖ

    idx_cᵖᵢ = start:(start + L.cᵖᵢ - 1)
    start += L.cᵖᵢ

    idx_σ_cᵖᵢ = start:(start + L.σ_cᵖᵢ - 1)
    start += L.σ_cᵖᵢ

    idx_σ = start:(start + L.σ - 1)
    start += L.σ

    return (
        λ   = idx_λ,
        λᵢ = idx_λᵢ,
        σ_λᵢ = idx_σ_λᵢ,
        α   = idx_α,
        β   = idx_β,
        cᶠ  = idx_cᶠ,
        cᵖ  = idx_cᵖ,
        cᵖᵢ = idx_cᵖᵢ,
        σ_cᵖᵢ  = idx_σ_cᵖᵢ,
        σ   = idx_σ,
    )
end

# Get active indices by block name.
# Example: get_active_indices(Model_Parameters, [:α, :λ])
function get_active_indices(Model_Parameters, active_blocks::Vector{Symbol})
    idx = parameter_block_indices(Model_Parameters)

    active_index = Int[]
    for block in active_blocks
        append!(active_index, collect(getproperty(idx, block)))
    end

    sort!(active_index)
    return active_index
end