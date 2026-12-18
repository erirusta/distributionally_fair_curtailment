
module P2PFairness

# Central entry point for the complete fair-curtailment study.

include("Config.jl")
include("Common.jl")

include("Utilitarian.jl")
include("Equality.jl")
include("Individual.jl")
include("Wasserstein.jl")
include("Mean.jl")

include("Evaluation.jl")

using .P2PConfig
using .P2PCommon

export Config, run_all, P2PConfig, P2PCommon

"""Run all models on the archived inputs. Mean precedes Wasserstein."""
function run_all(
    config::Config=Config();
    sacrifice_levels::AbstractVector{<:Real} = P2PConfig.EPSILONS,
    group_counts::AbstractVector{<:Integer} = P2PConfig.GROUP_COUNTS,
    evaluate::Bool=true
)
    isempty(sacrifice_levels) &&
        error("At least one sacrifice level epsilon must be provided.")

    epsilons = Float64.(sacrifice_levels)
    all(ε -> ε >= 0.0, epsilons) ||
        error("All sacrifice levels epsilon must be nonnegative.")

    isempty(group_counts) && error("At least one group count is required.")
    selected_groups = unique(Int.(group_counts))
    all(in(VULN_GROUP_COUNTS), selected_groups) ||
        error("Unsupported group counts: $(setdiff(selected_groups, VULN_GROUP_COUNTS))")
    allunique(epsilons) || error("Duplicate sacrifice levels are not allowed.")

    config.n_groups in VULN_GROUP_COUNTS ||
        error("Baseline n_groups=$(config.n_groups) is not supported. " *
              "Use one of $(VULN_GROUP_COUNTS).")

    println("\n============================================================")
    println(" FAIR CURTAILMENT PIPELINE")
    println("============================================================")
    println(" Season:              ", config.season)
    println(" Interval:            ", config.kblock, " min")
    println(" Smart share:         ", config.p_house_smart)
    println(" Old-PV PF:           ", config.pf_old_surplus)
    println(" Sacrifice levels:    ", epsilons)
    println(" Baseline groups:     ", config.n_groups)
    println(" Group sensitivity:   ", selected_groups)
    println("============================================================\n")

    # ----------------------------------------------------------------------
    # 1. Scenario inputs
    # ----------------------------------------------------------------------
    for path in (baseline_path(config), smart_pv_path(config), old_pv_path(config),
                 smart_tariff_path(config), old_tariff_path(config))
        isfile(path) || error("Missing archived input: $path")
    end

    # ----------------------------------------------------------------------
    # 2. Efficiency benchmark
    # ----------------------------------------------------------------------
    println("\n[1/5] Running Utilitarian model...")
    Utilitarian.run(config)

    # ----------------------------------------------------------------------
    # 3. Hard-equality benchmark
    # ----------------------------------------------------------------------
    println("\n[2/5] Running Hard Equality model...")
    Equality.run(config)

    # ----------------------------------------------------------------------
    # 4-7. Fairness sensitivity analysis
    # Individual is rerun once per sacrifice level.
    # Mean MUST precede Wasserstein for each epsilon/group configuration.
    # ----------------------------------------------------------------------
    for ε in epsilons
        ce = Config(




            season=config.season,
            kblock=config.kblock,
            p_house_smart=config.p_house_smart,
            pf_old_surplus=config.pf_old_surplus,
            epsilon=ε,
            n_groups=config.n_groups,
            alpha_max=config.alpha_max,
            pf_min=config.pf_min,
            pv_generation_tol_kW=config.pv_generation_tol_kW,
            active_curtailment_tol_kWh=config.active_curtailment_tol_kWh,
            Sbase=config.Sbase,
            V0=config.V0,
            Vmin=config.Vmin,
            Vmax=config.Vmax,
            wasserstein_tol=config.wasserstein_tol,
            wasserstein_max_iter=config.wasserstein_max_iter
        )

        println("\n============================================================")
        println(" SACRIFICE LEVEL epsilon = ", ε)
        println("============================================================")

        # ------------------------------------------------------------------
        # 4. Individual fairness
        # ------------------------------------------------------------------
        println("\n[3/5] Running Individual model for epsilon = ", ε, "...")
        Individual.run(ce)

        # ------------------------------------------------------------------
        # 5. Collective group-number sensitivity
        # ------------------------------------------------------------------
        println("\n[4/5] Running Mean and Wasserstein group sensitivity for epsilon = ", ε, "...")

        for ng in selected_groups
            cg = Config(




                season=ce.season,
                kblock=ce.kblock,
                p_house_smart=ce.p_house_smart,
                pf_old_surplus=ce.pf_old_surplus,
                epsilon=ce.epsilon,
                n_groups=ng,
                alpha_max=ce.alpha_max,
                pf_min=ce.pf_min,
                pv_generation_tol_kW=ce.pv_generation_tol_kW,
                active_curtailment_tol_kWh=ce.active_curtailment_tol_kWh,
                Sbase=ce.Sbase,
                V0=ce.V0,
                Vmin=ce.Vmin,
                Vmax=ce.Vmax,
                wasserstein_tol=ce.wasserstein_tol,
                wasserstein_max_iter=ce.wasserstein_max_iter
            )

            # Mean must finish first: Wasserstein reads its output as alpha^(0).
            println("\n--- Mean: epsilon = ", ε, ", ", ng, " groups ---")
            mres = Mean.run(cg)
            :solver_time_s in propertynames(mres.summary) ||
                error("Mean $(ng)-group summary is missing required column solver_time_s.")
            bad_mean = setdiff(unique(String.(mres.summary.status)),
                               ["OPTIMAL", "COPIED_UTILITARIAN"])
            isempty(bad_mean) || error("Mean failed for epsilon=$ε, groups=$ng: $bad_mean")

            println("\n--- Wasserstein: epsilon = ", ε, ", ", ng, " groups ---")
            wres = Wasserstein.run(cg)
            for col in (:iterations, :solver_time_s)
                col in propertynames(wres.summary) ||
                    error("Wasserstein $(ng)-group summary is missing required column $col.")
            end
            bad_wass = setdiff(unique(String.(wres.summary.status)),
                               ["OPTIMAL_CONVERGED", "OPTIMAL_MAX_ITER", "COPIED_UTILITARIAN"])
            isempty(bad_wass) || error("Wasserstein failed for epsilon=$ε, groups=$ng: $bad_wass")
            n_unconverged = count(==("OPTIMAL_MAX_ITER"), wres.summary.status)
            n_unconverged == 0 || @warn "Wasserstein timesteps reached iteration limit" epsilon=ε groups=ng count=n_unconverged
        end

        # ------------------------------------------------------------------
        # 6. Evaluation
        # ------------------------------------------------------------------
        if evaluate
            println("\n[5/5] Running evaluation for epsilon = ", ε, "...")
            Evaluation.run(ce; group_counts=selected_groups)
        else
            println("\n[5/5] Evaluation skipped for epsilon = ", ε, ".")
        end


    end

    println("\n============================================================")
    println(" PIPELINE COMPLETE")
    println("============================================================\n")

    return nothing
end

end # module P2PFairness
