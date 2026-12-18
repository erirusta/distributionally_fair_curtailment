module P2PConfig

using Printf
include(joinpath(@__DIR__, "..", "Paths.jl"))

const EPSILONS = [0.00, 0.03, 0.05, 0.07, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.90]
const GROUP_COUNTS = [2, 4, 6, 8, 10]

export Config, delta_t, smart_tag, pf_tag, eps_tag, scenario_tag,
       scenario_dir, model_results_dir, evaluation_dir,
       baseline_path, smart_pv_path, old_pv_path,
       smart_tariff_path, old_tariff_path,
       vulnerability_groups, VULN_GROUP_COUNTS

"""
Single source of truth for one simulation scenario.

Change the sensitivity-analysis parameters here (or when constructing Config):
    p_house_smart
    pf_old_surplus
    epsilon
    n_groups

All model files should receive the same Config object rather than redefining
these parameters locally.
"""
Base.@kwdef struct Config

    # Time/data scenario
    season::String = "summer"
    kblock::Int = 5

    # Sensitivity-analysis parameters
    p_house_smart::Float64 = 0.75
    pf_old_surplus::Float64 = 0.90
    epsilon::Float64 = 0.10

    # Wasserstein vulnerability-group definition.
    # Two groups are the baseline used in the manuscript.
    n_groups::Int = 2

    # Smart-inverter limits
    alpha_max::Float64 = 1.0
    # Used only to parameterize the independent reactive-power cap
    # rhobar_h = sbar_h * sin(acos(pf_min)). It is NOT the fixed PF of
    # legacy inverters; legacy operation is set by pf_old_surplus above.
    pf_min::Float64 = 0.85

    # Numerical screening only (not an optimization relaxation)
    pv_generation_tol_kW::Float64 = 1e-3
    active_curtailment_tol_kWh::Float64 = 1e-10

    # Network
    Sbase::Float64 = 10.0
    V0::Float64 = 1.0
    Vmin::Float64 = 0.95
    Vmax::Float64 = 1.04

    # Wasserstein alternating algorithm
    wasserstein_tol::Float64 = 1e-6
    wasserstein_max_iter::Int = 50

    # Fixed input realization (nothing for the main case).
    realization_seed::Union{Nothing,Int} = nothing
end

delta_t(c::Config) = c.kblock / 60.0

smart_tag(c::Config) = @sprintf("%.2f", c.p_house_smart)
pf_tag(c::Config)    = @sprintf("%.2f", c.pf_old_surplus)
eps_tag(c::Config)   = @sprintf("%.3f", c.epsilon)

# Inputs depend on smart-inverter penetration and old-inverter PF.
scenario_tag(c::Config) = "Smart$(smart_tag(c))_PF$(pf_tag(c))"

scenario_dir(c::Config) = isnothing(c.realization_seed) ?
    joinpath(INPUT_ROOT, "Main") :
    joinpath(INPUT_ROOT, "Appendix", "Sensitivity", scenario_tag(c), "seed$(c.realization_seed)", "Inputs")

results_root(c::Config) = isnothing(c.realization_seed) ? joinpath(OUTPUT_ROOT, "Main") :
    joinpath(OUTPUT_ROOT, "Appendix", "Sensitivity", "runs", "seed$(c.realization_seed)")

# epsilon is kept out of the common input scenario tag because it affects only
# the fairness models, not Loads/Tariffs/Utilitarian/Equality inputs.
function model_results_dir(c::Config, model::AbstractString)
    base = joinpath(results_root(c), model, scenario_tag(c))
    if lowercase(model) in ("individual", "wasserstein", "mean")
        return joinpath(base, "Eps$(eps_tag(c))")
    end
    return base
end

evaluation_dir(c::Config) =
    joinpath(results_root(c), "Evaluation",
             scenario_tag(c), "Eps$(eps_tag(c))")

baseline_path(c::Config) = joinpath(
    scenario_dir(c),
    @sprintf("%s_nodal_baseline_%dmin.csv", c.season, c.kblock)
)

smart_pv_path(c::Config) = joinpath(
    scenario_dir(c),
    @sprintf("%s_smart_pv_%dmin.csv", c.season, c.kblock)
)

old_pv_path(c::Config) = joinpath(
    scenario_dir(c),
    @sprintf("%s_old_pv_profiles_%dmin.csv", c.season, c.kblock)
)

smart_tariff_path(c::Config) = joinpath(
    scenario_dir(c),
    @sprintf("%s_smart_tariffs_%dmin.csv", c.season, c.kblock)
)

old_tariff_path(c::Config) = joinpath(
    scenario_dir(c),
    @sprintf("%s_old_tariffs_%dmin.csv", c.season, c.kblock)
)

###############################################################################
# WASSERSTEIN VULNERABILITY GROUPS
###############################################################################


const VULN_GROUP_COUNTS = [2, 3, 4, 5, 6, 8, 10]

function vulnerability_groups(n_groups::Int)

    if n_groups == 2
        return [
            Set([2, 19, 3, 4, 23, 5, 24, 20,
                 6, 26, 21, 27, 7, 25, 8, 22]),

            Set([28, 9, 29, 30, 10, 11, 12, 31,
                 32, 33, 13, 14, 15, 16, 17, 18])
        ]

    elseif n_groups == 3
        return [
            Set([2, 19, 3, 4, 23, 5, 24, 20, 6, 26, 21]),

            Set([27, 7, 25, 8, 22, 28, 9, 29, 30, 10, 11]),

            Set([12, 31, 32, 33, 13, 14, 15, 16, 17, 18])
        ]

    elseif n_groups == 4
        return [
            Set([2, 19, 3, 4, 23, 5, 24, 20]),

            Set([6, 26, 21, 27, 7, 25, 8, 22]),

            Set([28, 9, 29, 30, 10, 11, 12, 31]),

            Set([32, 33, 13, 14, 15, 16, 17, 18])
        ]

    elseif n_groups == 5
        return [
            Set([2, 19, 3, 4, 23, 5, 24]),

            Set([20, 6, 26, 21, 27, 7, 25]),

            Set([8, 22, 28, 9, 29, 30]),

            Set([10, 11, 12, 31, 32, 33]),

            Set([13, 14, 15, 16, 17, 18])
        ]

    elseif n_groups == 6
        return [
            Set([2, 19, 3, 4, 23, 5]),

            Set([24, 20, 6, 26, 21, 27]),

            Set([7, 25, 8, 22, 28]),

            Set([9, 29, 30, 10, 11]),

            Set([12, 31, 32, 33, 13]),

            Set([14, 15, 16, 17, 18])
        ]

    elseif n_groups == 8
        return [
            Set([2, 19, 3, 4]),

            Set([23, 5, 24, 20]),

            Set([6, 26, 21, 27]),

            Set([7, 25, 8, 22]),

            Set([28, 9, 29, 30]),

            Set([10, 11, 12, 31]),

            Set([32, 33, 13, 14]),

            Set([15, 16, 17, 18])
        ]

    elseif n_groups == 10
        return [
            Set([2, 19, 3, 4]),

            Set([23, 5, 24, 20]),

            Set([6, 26, 21]),

            Set([27, 7, 25]),

            Set([8, 22, 28]),

            Set([9, 29, 30]),

            Set([10, 11, 12]),

            Set([31, 32, 33]),

            Set([13, 14, 15]),

            Set([16, 17, 18])
        ]

    else
        error("n_groups must be one of $(VULN_GROUP_COUNTS).")
    end
end

end # module P2PConfig
