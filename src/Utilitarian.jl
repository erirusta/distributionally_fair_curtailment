module Utilitarian

using CSV, DataFrames, LinearAlgebra, Printf
using JuMP, Gurobi
const MOI = JuMP.MOI

using ..P2PConfig
using ..P2PConfig: Config, delta_t, scenario_tag, model_results_dir,
                   baseline_path, smart_pv_path, old_pv_path,
                   smart_tariff_path, old_tariff_path
using ..P2PCommon
using ..P2PCommon: NETWORK, tariff_column, load_case_data,
                   precheck_voltage, max_reactive_precheck,
                   add_lindistflow!, add_smart_inverter_constraints!,
                   empty_smart_results

export run

function solve_one_timestep(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_tariffs::DataFrame,
    smart_assets,
    config::Config
)
    H = length(smart_assets)
    Δt = delta_t(config)
    pf_min = config.pf_min
    Sbase = config.Sbase
    nodes = NETWORK.nodes

    pbar = zeros(Float64, nodes)
    qbar = zeros(Float64, nodes)

    for n in 2:nodes
        pbar[n] = Float64(baseline_df[t_idx, Symbol("node_$(n)_pbar_kW")])
        qbar[n] = Float64(baseline_df[t_idx, Symbol("node_$(n)_qbar_kVAr")])
    end

    g_available = zeros(Float64, H)
    e_available = zeros(Float64, H)
    sbar = zeros(Float64, H)
    rhobar = zeros(Float64, H)
    lambda = zeros(Float64, H)
    smart_by_node = [Int[] for _ in 1:nodes]

    q_fraction = sin(acos(pf_min))

    for h in 1:H
        a = smart_assets[h]

        g_available[h] = max(0.0, Float64(smart_df[t_idx, a.gcol]))
        e_available[h] = max(0.0, Float64(smart_df[t_idx, a.ecol]))
        sbar[h] = Float64(smart_df[t_idx, a.sbarcol])
        rhobar[h] = sbar[h] * q_fraction

        lcol = tariff_column(a.node, a.id)
        lcol in propertynames(smart_tariffs) ||
            error("Missing smart tariff column $lcol")
        lambda[h] = Float64(smart_tariffs[t_idx, lcol])

        push!(smart_by_node[a.node], h)
    end

    model = Model(Gurobi.Optimizer)

    # ----------------------------------------------------------------------
    # Smart-inverter controls.
    # Active curtailment is defined ONLY for smart PV households that would
    # export at the available-PV operating point, i.e. E_t = {h: e_h,t > 0}.
    # Reactive-power absorption remains available to every smart inverter.
    # ----------------------------------------------------------------------
    exporters = findall(>(0.0), e_available)
    NE = length(exporters)
    exporter_pos = zeros(Int, H)
    for (j, h) in enumerate(exporters)
        exporter_pos[h] = j
    end

    @variable(model, 0 <= αE[1:NE] <= 1.0)
    @variable(model, -rhobar[h] <= ρ[h=1:H] <= 0.0)

    # alpha_h is the fraction of AVAILABLE EXPORT curtailed. Thus active
    # curtailment never reduces self-consumption. Non-exporters operate at
    # full available PV generation.
    @expression(model, g[h in 1:H],
        exporter_pos[h] == 0 ? g_available[h] :
        g_available[h] - e_available[h] * αE[exporter_pos[h]])

    @expression(model, e_grid[h in 1:H],
        exporter_pos[h] == 0 ? 0.0 :
        e_available[h] * (1.0 - αE[exporter_pos[h]]))

    @expression(model, p_kW[n in 1:nodes],
        pbar[n] +
        sum(e_grid[h] for h in smart_by_node[n]; init=0.0))

    @expression(model, q_kVAr[n in 1:nodes],
        qbar[n] +
        sum(ρ[h] for h in smart_by_node[n]; init=0.0))

    @expression(model, p_pu[n in 1:nodes],
        (p_kW[n] / 1000.0) / Sbase)

    @expression(model, q_pu[n in 1:nodes],
        (q_kVAr[n] / 1000.0) / Sbase)

    # ----------------------------------------------------------------------
    # LinDistFlow network.
    # ----------------------------------------------------------------------
    v, Pline, Qline = add_lindistflow!(
        model,
        p_pu,
        q_pu;
        network=NETWORK,
        V0=config.V0,
        Vmax=config.Vmax
    )

    # ----------------------------------------------------------------------
    # Conservative three-chord inner approximation of each inverter's
    # apparent-power circle over the reactive-absorption quadrant.
    #
    # rho_h <= 0, so the three constraints form a conservative inner
    # approximation of the inverter P-Q capability circle.
    # ----------------------------------------------------------------------
    add_smart_inverter_constraints!(model, g, ρ, sbar)

    # ----------------------------------------------------------------------
    # PRIMARY objective: minimum foregone export remuneration.
    # Reactive power has no weight here; it is a supporting control resource.
    # ----------------------------------------------------------------------
    @expression(model, curtailment_cost,
        sum(
            lambda[h] *
            e_available[h] *
            αE[exporter_pos[h]] *
            Δt
            for h in exporters
        )
    )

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
            alpha=fill(NaN, H),
            rho=fill(NaN, H),
            primary_cost=NaN,
            op_Vmax_pu=NaN,
            solver_time_s=solver_time_s
        )
    end

    vval = value.(v)
    alpha_full = zeros(Float64, H)
    for (j, h) in enumerate(exporters)
        alpha_full[h] = value(αE[j])
    end

    return (
        status="OPTIMAL",
        g_available=g_available,
        e_available=e_available,
        lambda=lambda,
        g=value.(g),
        export_grid=value.(e_grid),
        alpha=alpha_full,
        rho=value.(ρ),
        primary_cost=value(curtailment_cost),
        op_Vmax_pu=maximum(sqrt.(max.(vval[2:end], 0.0))),
        solver_time_s=solver_time_s
    )
end


###############################################################################
# OUTPUT TABLES
###############################################################################

function empty_summary()
    DataFrame(
        t_idx = Int[],
        minute = Int[],
        status = String[],
        total_pv_generation_kW = Float64[],
        Vmax_precheck_pu = Float64[],
        Vmax_maxQ_pu = Float64[],
        op_Vmax_pu = Float64[],
        gamma_star_EUR = Float64[],
        smart_curtailed_kWh = Float64[],
        old_curtailed_kWh = Float64[],
        total_curtailed_kWh = Float64[],
        solver_time_s = Float64[]
    )
end





function empty_old_results()
    DataFrame(
        t_idx = Int[],
        minute = Int[],
        node = Int[],
        inverter_id = Int[],
        lambda_EUR_per_kWh = Float64[],
        available_kW = Float64[],
        output_after_fixed_pf_kW = Float64[],
        curtailed_kWh = Float64[],
        profit_before_curtailment_EUR = Float64[],
        profit_after_curtailment_EUR = Float64[],
        profit_loss_curtailment_EUR = Float64[]
    )
end

###############################################################################
# MAIN
###############################################################################

function run(config::Config=Config())
    outdir = model_results_dir(config, "Utilitarian")
    mkpath(outdir)

    paths = (
        baseline_path(config),
        smart_pv_path(config),
        old_pv_path(config),
        smart_tariff_path(config),
        old_tariff_path(config)
    )
    for path in paths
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

    Int.(smart_df.minute) == minutes ||
        error("Smart-PV time grid does not match baseline.")
    Int.(old_df.minute) == minutes ||
        error("Old-PV time grid does not match baseline.")
    Int.(smart_tariffs.minute) == minutes ||
        error("Smart-tariff time grid does not match baseline.")
    Int.(old_tariffs.minute) == minutes ||
        error("Old-tariff time grid does not match baseline.")

    println("Scenario: ", scenario_tag(config))
    println("Season: ", config.season)
    println("Control interval: ", config.kblock, " min")
    println("Smart PV inverters: ", length(smart_assets))
    println("Old PV inverters: ", length(old_assets))
    println(@sprintf(
        "PV-generation skip threshold: %.6f kW total", config.pv_generation_tol_kW
    ))
    println(@sprintf(
        "Smart-inverter Q limit: pf-equivalent %.2f -> |Q| <= %.4f*sbar",
        config.pf_min, sin(acos(config.pf_min))
    ))

    summary = empty_summary()
    smart_results = empty_smart_results()
    old_results = empty_old_results()

    no_pv_count = 0
    no_overvoltage_count = 0
    reactive_only_count = 0
    optimized_count = 0
    solver_issue_count = 0

    for t_idx in eachindex(minutes)
        minute_t = minutes[t_idx]

        # ------------------------------------------------------------------
        # Aggregate actual PV generation used only to decide whether this
        # timestep is materially PV-active.
        #
        # Smart: full available output g.
        # Old: actual fixed-PF output after_pf.
        # ------------------------------------------------------------------
        smart_total_kW = sum(
            max(0.0, Float64(smart_df[t_idx, a.gcol]))
            for a in smart_assets;
            init=0.0
        )

        old_total_kW = sum(
            max(0.0, Float64(old_df[t_idx, a.afterpfcol]))
            for a in old_assets;
            init=0.0
        )

        total_pv_generation_kW = smart_total_kW + old_total_kW

        status = ""
        Vmax_precheck = NaN
        Vmax_maxQ = NaN
        smart_actual_kW = zeros(Float64, length(smart_assets))
        smart_export_kW = zeros(Float64, length(smart_assets))
        smart_alpha = zeros(Float64, length(smart_assets))
        smart_solution_valid = true

        op_Vmax_pu = NaN
        gamma_star_EUR = 0.0
        solver_time_s = 0.0

        # ------------------------------------------------------------------
        # 1) Negligible PV -> no network calculation and alpha = 0.
        # ------------------------------------------------------------------
        if total_pv_generation_kW <= config.pv_generation_tol_kW
            no_pv_count += 1
            status = "NO_PV"

            for h in eachindex(smart_assets)
                smart_actual_kW[h] =
                    max(0.0, Float64(smart_df[t_idx, smart_assets[h].gcol]))
                smart_export_kW[h] =
                    max(0.0, Float64(smart_df[t_idx, smart_assets[h].ecol]))
            end

        else
            # --------------------------------------------------------------
            # 2) Full available smart export, smart Q = 0.
            #    If there is no overvoltage, active curtailment is unnecessary.
            # --------------------------------------------------------------
            pre = precheck_voltage(
                t_idx,
                baseline_df,
                smart_df,
                smart_assets;
                network=NETWORK,
                Sbase=config.Sbase,
                V0=config.V0
            )

            Vmax_precheck = pre.Vmax_pu

            if Vmax_precheck <= config.Vmax
                no_overvoltage_count += 1
                status = "NO_OVERVOLTAGE"

                for h in eachindex(smart_assets)
                    smart_actual_kW[h] =
                        max(0.0, Float64(smart_df[t_idx, smart_assets[h].gcol]))
                    smart_export_kW[h] =
                        max(0.0, Float64(smart_df[t_idx, smart_assets[h].ecol]))
                end

            else
                # ----------------------------------------------------------
                # 3) Overvoltage with Q = 0.
                #
                #    Screen alpha = 0 using the maximum independent reactive
                #    absorption available from each smart inverter under its
                #    polygonal P-Q capability.
                # ----------------------------------------------------------
                qpre = max_reactive_precheck(
                    t_idx,
                    baseline_df,
                    smart_df,
                    smart_assets;
                    pf_min=config.pf_min,
                    network=NETWORK,
                    Sbase=config.Sbase,
                    V0=config.V0,
                    Vmax=config.Vmax
                )

                Vmax_maxQ = qpre.Vmax_pu

                if qpre.sufficient
                    # ------------------------------------------------------
                    # Maximum feasible reactive absorption proves that a
                    # zero-active-curtailment operating point exists.
                    # Since this study only evaluates active curtailment,
                    # skip the OP and save alpha = 0.
                    # ------------------------------------------------------
                    reactive_only_count += 1
                    status = "REACTIVE_SUFFICIENT"
                    op_Vmax_pu = qpre.Vmax_pu

                    for h in eachindex(smart_assets)
                        smart_actual_kW[h] =
                            max(0.0, Float64(smart_df[t_idx, smart_assets[h].gcol]))
                        smart_export_kW[h] =
                            max(0.0, Float64(smart_df[t_idx, smart_assets[h].ecol]))
                    end

                else
                    # ------------------------------------------------------
                    # 4) The screening test cannot establish alpha = 0.
                    #
                    #    Solve the individual-inverter continuous LP. If maximum Q
                    #    still leaves overvoltage, active curtailment is
                    #    definitely required. If maximum Q caused an
                    #    undervoltage, the LP may still find alpha = 0 with a
                    #    smaller reactive-power absorption.
                    # ------------------------------------------------------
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
                        smart_actual_kW .= res.g
                        smart_export_kW .= res.export_grid
                        smart_alpha .= res.alpha

                        op_Vmax_pu = res.op_Vmax_pu
                        gamma_star_EUR = res.primary_cost
                    else
                        solver_issue_count += 1
                        smart_solution_valid = false
                        gamma_star_EUR = NaN
                        smart_actual_kW .= NaN
                        smart_export_kW .= NaN
                        smart_alpha .= NaN
                    end
                end

            end
        end

        # ------------------------------------------------------------------
        # SMART-PV DETAIL TABLE: every inverter, every timestep.
        # ------------------------------------------------------------------
        smart_curtailed_total_kWh = 0.0

        for h in eachindex(smart_assets)
            a = smart_assets[h]

            gross_available_kW = max(0.0, Float64(smart_df[t_idx, a.gcol]))
            export_available_kW = max(0.0, Float64(smart_df[t_idx, a.ecol]))

            lcol = tariff_column(a.node, a.id)
            lcol in propertynames(smart_tariffs) ||
                error("Missing smart tariff column $lcol")
            λ = Float64(smart_tariffs[t_idx, lcol])

            actual_kW = smart_actual_kW[h]
            export_after_kW = smart_export_kW[h]

            if isfinite(actual_kW) && isfinite(export_after_kW)
                curtailed_kWh = max(export_available_kW - export_after_kW, 0.0) * delta_t(config)
                profit_before = λ * export_available_kW * delta_t(config)
                profit_after = λ * export_after_kW * delta_t(config)
                profit_loss = profit_before - profit_after
            else
                curtailed_kWh = NaN
                profit_before = λ * export_available_kW * delta_t(config)
                profit_after = NaN
                profit_loss = NaN
            end

            push!(smart_results, (
                t_idx,
                minute_t,
                a.node,
                a.id,
                export_available_kW > 0.0 ? smart_alpha[h] : NaN,
                λ,
                gross_available_kW,
                export_available_kW,
                actual_kW,
                export_after_kW,
                curtailed_kWh,
                profit_before,
                profit_after,
                profit_loss
            ))

            if isfinite(curtailed_kWh)
                smart_curtailed_total_kWh += curtailed_kWh
            end
        end

        # ------------------------------------------------------------------
        # OLD-PV DETAIL TABLE: every inverter, every timestep.
        #
        # Old PV is fixed ex ante:
        #   available -> after_pf
        #
        # The difference is the legacy fixed-PF active-power reduction used in
        # the curtailment/economic-loss accounting.
        # ------------------------------------------------------------------
        old_curtailed_total_kWh = 0.0

        for a in old_assets
            available_kW =
                max(0.0, Float64(old_df[t_idx, a.availablecol]))

            after_pf_kW =
                max(0.0, Float64(old_df[t_idx, a.afterpfcol]))

            lcol = tariff_column(a.node, a.id)
            lcol in propertynames(old_tariffs) ||
                error("Missing old-PV tariff column $lcol")
            λ = Float64(old_tariffs[t_idx, lcol])

            curtailed_kWh =
                max(available_kW - after_pf_kW, 0.0) * delta_t(config)

            profit_before = λ * available_kW * delta_t(config)
            profit_after = λ * after_pf_kW * delta_t(config)
            profit_loss = profit_before - profit_after

            push!(old_results, (
                t_idx,
                minute_t,
                a.node,
                a.id,
                λ,
                available_kW,
                after_pf_kW,
                curtailed_kWh,
                profit_before,
                profit_after,
                profit_loss
            ))

            old_curtailed_total_kWh += curtailed_kWh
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
            gamma_star_EUR,
            smart_curtailed_total_kWh,
            old_curtailed_total_kWh,
            total_curtailed_kWh,
            solver_time_s
        ))
    end

    # ----------------------------------------------------------------------
    # Save ONLY the three requested output files.
    # ----------------------------------------------------------------------
    summary_outpath = joinpath(
        outdir,
        @sprintf("utilitarian_summary_%s_%dmin.csv",
                 config.season, config.kblock)
    )
    old_outpath = joinpath(
        outdir,
        @sprintf("utilitarian_old_pv_%s_%dmin.csv",
                 config.season, config.kblock)
    )
    smart_outpath = joinpath(
        outdir,
        @sprintf("utilitarian_smart_pv_%s_%dmin.csv",
                 config.season, config.kblock)
    )

    CSV.write(summary_outpath, summary)
    CSV.write(old_outpath, old_results)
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
    println("  Summary   -> ", summary_outpath)
    println("  Old PV    -> ", old_outpath)
    println("  Smart PV  -> ", smart_outpath)
    return (
        summary=summary,
        smart_results=smart_results,
        old_results=old_results,
        summary_path=summary_outpath,
        smart_path=smart_outpath,
        old_path=old_outpath
    )

end



end # module Utilitarian