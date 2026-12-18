module Equality

using CSV, DataFrames, Printf
using JuMP, Gurobi
const MOI = JuMP.MOI

using ..P2PConfig
using ..P2PConfig: Config, delta_t, scenario_tag, model_results_dir,
                   baseline_path, smart_pv_path, old_pv_path,
                   smart_tariff_path, old_tariff_path
using ..P2PCommon
using ..P2PCommon: NETWORK, load_case_data, tariff_column,
                   baseline_injections, smart_timestep_data,
                   precheck_voltage, max_reactive_precheck,
                   add_lindistflow!, add_smart_inverter_constraints!,
                   empty_smart_results, smart_result_row

export run

###############################################################################
# ONE-TIMESTEP HARD-EQUALITY MODEL
###############################################################################

function solve_one_timestep(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_tariffs::DataFrame,
    smart_assets,
    config::Config
)
    H = length(smart_assets)
    nodes = NETWORK.nodes
    Δt = delta_t(config)

    pbar, qbar = baseline_injections(t_idx, baseline_df; network=NETWORK)

    td = smart_timestep_data(
        t_idx, smart_df, smart_tariffs, smart_assets;
        pf_min=config.pf_min
    )
    g_available = td.g_available
    e_available = td.e_available
    sbar = td.sbar
    rhobar = td.rhobar
    lambda = td.lambda

    smart_by_node = [Int[] for _ in 1:nodes]
    for h in 1:H
        push!(smart_by_node[smart_assets[h].node], h)
    end

    model = Model(Gurobi.Optimizer)

    # Hard equality: every smart exporter has the same export-curtailment ratio.
    @variable(model, 0 <= α_common <= config.alpha_max)
    @variable(model, -rhobar[h] <= ρ[h=1:H] <= 0.0)

    # α_common is the fraction of available EXPORT curtailed.
    # Inverter active output remains gross PV minus curtailed export.
    @expression(model, g[h in 1:H],
        g_available[h] - e_available[h] * α_common)

    @expression(model, e_grid[h in 1:H],
        e_available[h] * (1.0 - α_common))

    @expression(model, p_kW[n in 1:nodes],
        pbar[n] + sum(e_grid[h] for h in smart_by_node[n]; init=0.0))

    @expression(model, q_kVAr[n in 1:nodes],
        qbar[n] + sum(ρ[h] for h in smart_by_node[n]; init=0.0))

    @expression(model, p_pu[n in 1:nodes],
        (p_kW[n] / 1000.0) / config.Sbase)
    @expression(model, q_pu[n in 1:nodes],
        (q_kVAr[n] / 1000.0) / config.Sbase)

    v, _, _ = add_lindistflow!(
        model, p_pu, q_pu;
        network=NETWORK,
        V0=config.V0,
        Vmax=config.Vmax
    )

    # Same three-segment P-Q capability approximation as Utilitarian.
    add_smart_inverter_constraints!(model, g, ρ, sbar)

    # Same economic objective as Utilitarian, under hard equality.
    @expression(model, curtailment_cost,
        sum(lambda[h] * e_available[h] * α_common * Δt for h in 1:H))
    @objective(model, Min, curtailment_cost)

    optimize!(model)
    status = termination_status(model)
    solver_time_s = solve_time(model)

    if status != MOI.OPTIMAL
        return (
            status=string(status),
            g_available=g_available,
            e_available=e_available,
            lambda=lambda,
            g=fill(NaN, H),
            export_grid=fill(NaN, H),
            alpha_common=NaN,
            rho=fill(NaN, H),
            primary_cost=NaN,
            op_Vmax_pu=NaN,
            solver_time_s=solver_time_s
        )
    end

    vval = value.(v)
    return (
        status="OPTIMAL",
        g_available=g_available,
        e_available=e_available,
        lambda=lambda,
        g=value.(g),
        export_grid=value.(e_grid),
        alpha_common=value(α_common),
        rho=value.(ρ),
        primary_cost=value(curtailment_cost),
        op_Vmax_pu=maximum(sqrt.(max.(vval[2:end], 0.0))),
        solver_time_s=solver_time_s
    )
end

###############################################################################
# OUTPUT TABLE
###############################################################################

function empty_summary()
    DataFrame(
        t_idx=Int[],
        minute=Int[],
        status=String[],
        total_pv_generation_kW=Float64[],
        Vmax_precheck_pu=Float64[],
        Vmax_maxQ_pu=Float64[],
        op_Vmax_pu=Float64[],
        alpha_common=Float64[],
        equality_cost_EUR=Float64[],
        smart_curtailed_kWh=Float64[],
        old_curtailed_kWh=Float64[],
        total_curtailed_kWh=Float64[],
        solver_time_s=Float64[]
    )
end

###############################################################################
# MAIN
###############################################################################

function run(config::Config=Config())
    outdir = model_results_dir(config, "Equality")
    mkpath(outdir)

    for path in (
        baseline_path(config),
        smart_pv_path(config),
        old_pv_path(config),
        smart_tariff_path(config),
        old_tariff_path(config)
    )
        isfile(path) || error("Required input file not found: $path")
    end

    data = load_case_data(
        baseline_path=baseline_path(config),
        smart_pv_path=smart_pv_path(config),
        old_pv_path=old_pv_path(config),
        smart_tariff_path=smart_tariff_path(config),
        old_tariff_path=old_tariff_path(config)
    )

    baseline_df = data.baseline
    smart_df = data.smart_pv
    old_df = data.old_pv
    smart_tariffs = data.smart_tariff
    old_tariffs = data.old_tariff
    smart_assets = data.smart_assets
    old_assets = data.old_assets

    minutes = Int.(baseline_df.minute)
    H = length(smart_assets)
    Δt = delta_t(config)

    println("Scenario: ", scenario_tag(config))
    println("Season: ", config.season)
    println("Control interval: ", config.kblock, " min")
    println("Smart PV inverters: ", H)
    println("Old PV inverters: ", length(old_assets))
    println(@sprintf(
        "PV-generation skip threshold: %.6f kW total",
        config.pv_generation_tol_kW
    ))
    println(@sprintf(
        "Smart-inverter Q limit: pf-equivalent %.2f -> |Q| <= %.4f*sbar",
        config.pf_min, sin(acos(config.pf_min))
    ))

    summary = empty_summary()
    smart_results = empty_smart_results()

    no_pv_count = 0
    no_overvoltage_count = 0
    reactive_only_count = 0
    optimized_count = 0
    solver_issue_count = 0

    for t_idx in eachindex(minutes)
        minute_t = minutes[t_idx]

        # Gross PV is used only for the "PV-active" screening statistic.
        smart_total_kW = sum(
            max(0.0, Float64(smart_df[t_idx, a.gcol]))
            for a in smart_assets; init=0.0
        )
        old_total_kW = sum(
            max(0.0, Float64(old_df[t_idx, a.afterpfcol]))
            for a in old_assets; init=0.0
        )
        total_pv_generation_kW = smart_total_kW + old_total_kW

        status = ""
        Vmax_precheck = NaN
        Vmax_maxQ = NaN
        op_Vmax_pu = NaN
        alpha_common_t = 0.0
        equality_cost_EUR = 0.0
        solver_time_s = 0.0
        smart_solution_valid = true

        smart_g = zeros(Float64, H)
        smart_export = zeros(Float64, H)

        # Default α = 0 state: preserve gross self-consumption and all export.
        for h in 1:H
            a = smart_assets[h]
            smart_g[h] = max(0.0, Float64(smart_df[t_idx, a.gcol]))
            smart_export[h] = max(0.0, Float64(smart_df[t_idx, a.ecol]))
        end

        if total_pv_generation_kW <= config.pv_generation_tol_kW
            no_pv_count += 1
            status = "NO_PV"
        else
            pre = precheck_voltage(
                t_idx, baseline_df, smart_df, smart_assets;
                network=NETWORK,
                Sbase=config.Sbase,
                V0=config.V0
            )
            Vmax_precheck = pre.Vmax_pu

            if Vmax_precheck <= config.Vmax
                no_overvoltage_count += 1
                status = "NO_OVERVOLTAGE"
            else
                qpre = max_reactive_precheck(
                    t_idx, baseline_df, smart_df, smart_assets;
                    pf_min=config.pf_min,
                    network=NETWORK,
                    Sbase=config.Sbase,
                    V0=config.V0,
                    Vmax=config.Vmax
                )
                Vmax_maxQ = qpre.Vmax_pu

                if qpre.sufficient
                    reactive_only_count += 1
                    status = "REACTIVE_SUFFICIENT"
                    op_Vmax_pu = qpre.Vmax_pu
                else
                    res = solve_one_timestep(
                        t_idx,
                        baseline_df,
                        smart_df,
                        smart_tariffs,
                        smart_assets,
                        config
                    )
                    status = res.status
                    solver_time_s = res.solver_time_s

                    if res.status == "OPTIMAL"
                        optimized_count += 1
                        smart_g .= res.g
                        smart_export .= res.export_grid
                        alpha_common_t = res.alpha_common
                        equality_cost_EUR = res.primary_cost
                        op_Vmax_pu = res.op_Vmax_pu
                    else
                        solver_issue_count += 1
                        smart_solution_valid = false
                        smart_g .= NaN
                        smart_export .= NaN
                        alpha_common_t = NaN
                        equality_cost_EUR = NaN
                    end
                end
            end
        end

        # Smart-PV detailed results: export-based accounting.
        smart_curtailed_total_kWh = 0.0

        for h in 1:H
            a = smart_assets[h]
            gross_available_kW =
                max(0.0, Float64(smart_df[t_idx, a.gcol]))
            export_available_kW =
                max(0.0, Float64(smart_df[t_idx, a.ecol]))
            λ = Float64(
                smart_tariffs[t_idx, tariff_column(a.node, a.id)]
            )

            row = smart_result_row(
                t_idx=t_idx,
                minute=minute_t,
                node=a.node,
                inverter_id=a.id,
                alpha=(export_available_kW > 0.0 ? alpha_common_t : NaN),
                lambda=λ,
                gross_available_kW=gross_available_kW,
                export_available_kW=export_available_kW,
                inverter_output_kW=smart_g[h],
                export_after_curtailment_kW=smart_export[h],
                delta_t=Δt
            )
            push!(smart_results, row)

            if isfinite(row.curtailed_export_kWh)
                smart_curtailed_total_kWh += row.curtailed_export_kWh
            end
        end

        # Legacy-PV curtailment is fixed ex ante and identical across models.
        # We retain it in the summary but do not duplicate the detailed old-PV
        # table already written by Utilitarian.
        old_curtailed_total_kWh = 0.0
        for a in old_assets
            available_kW =
                max(0.0, Float64(old_df[t_idx, a.availablecol]))
            after_pf_kW =
                max(0.0, Float64(old_df[t_idx, a.afterpfcol]))
            old_curtailed_total_kWh +=
                max(available_kW - after_pf_kW, 0.0) * Δt
        end

        if !smart_solution_valid
            smart_curtailed_total_kWh = NaN
            total_curtailed_kWh = NaN
        else
            total_curtailed_kWh =
                smart_curtailed_total_kWh + old_curtailed_total_kWh
        end

        push!(summary, (
            t_idx,
            minute_t,
            status,
            total_pv_generation_kW,
            Vmax_precheck,
            Vmax_maxQ,
            op_Vmax_pu,
            alpha_common_t,
            equality_cost_EUR,
            smart_curtailed_total_kWh,
            old_curtailed_total_kWh,
            total_curtailed_kWh,
            solver_time_s
        ))
    end

    sort!(smart_results, [:t_idx, :node, :inverter_id])
    sort!(summary, :t_idx)

    summary_outpath = joinpath(
        outdir,
        @sprintf("equality_summary_%s_%dmin.csv",
                 config.season, config.kblock)
    )
    smart_outpath = joinpath(
        outdir,
        @sprintf("equality_smart_pv_%s_%dmin.csv",
                 config.season, config.kblock)
    )

    CSV.write(summary_outpath, summary)
    CSV.write(smart_outpath, smart_results)

    println()
    println("Timestep handling:")
    println("  Negligible/no PV:     ", no_pv_count)
    println("  No overvoltage:       ", no_overvoltage_count)
    println("  Reactive sufficient:  ", reactive_only_count)
    println("  LP solved:            ", optimized_count)
    println("  Solver issues:        ", solver_issue_count)

    println()
    println("Saved ONLY:")
    println("  Summary  -> ", summary_outpath)
    println("  Smart PV -> ", smart_outpath)
    println("  Old-PV detail is not duplicated; use the Utilitarian old-PV file.")

    return (
        summary=summary,
        smart_results=smart_results,
        summary_path=summary_outpath,
        smart_path=smart_outpath
    )
end

end # module Equality