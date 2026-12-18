module Individual

using CSV, DataFrames, Printf, Statistics
using JuMP, Gurobi
const MOI = JuMP.MOI

using ..P2PConfig
using ..P2PConfig: Config, delta_t, scenario_tag, model_results_dir,
                   baseline_path, smart_pv_path, old_pv_path,
                   smart_tariff_path, old_tariff_path
using ..P2PCommon
using ..P2PCommon: NETWORK, load_case_data, tariff_column,
                   baseline_injections, smart_timestep_data,
                   add_lindistflow!, add_smart_inverter_constraints!,
                   empty_smart_results, smart_result_row

export run

###############################################################################
# ONE-TIMESTEP INDIVIDUALLY FAIR MODEL
###############################################################################

function solve_one_timestep(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_tariffs::DataFrame,
    smart_assets,
    gamma_star::Float64,
    epsilon::Float64,
    config::Config
)
    H = length(smart_assets)
    H > 0 || error("Individual model requires at least one smart inverter.")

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

    # Active curtailment is defined only for current smart exporters E_t.
    exporters = findall(>(0.0), e_available)
    NE = length(exporters)
    NE > 0 || error("Individual model called with no smart exporters at t_idx=$t_idx")
    exporter_pos = Dict(h => j for (j, h) in enumerate(exporters))

    @variable(model, 0 <= αE[1:NE] <= config.alpha_max)
    @variable(model, -rhobar[h] <= ρ[h=1:H] <= 0.0)
    @variable(model, abar >= 0.0)

    # α_h is the fraction of available EXPORT curtailed.
    # The inverter P-Q capability sees actual gross inverter active output.
    @expression(model, g[h in 1:H],
        h in exporters ?
            g_available[h] - e_available[h] * αE[exporter_pos[h]] :
            g_available[h])

    # The network and remuneration see remaining export. Non-exporters have
    # zero export by construction and are not assigned a curtailment ratio.
    @expression(model, e_grid[h in 1:H],
        h in exporters ?
            e_available[h] * (1.0 - αE[exporter_pos[h]]) :
            0.0)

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

    # Same three-segment P-Q capability approximation as Utilitarian/Equality.
    add_smart_inverter_constraints!(model, g, ρ, sbar)

    # Maximum absolute deviation from the mean curtailment ratio over E_t.
    @expression(model, mean_alpha, sum(αE[j] for j in 1:NE) / NE)
    for j in 1:NE
        @constraint(model, αE[j] - mean_alpha <= abar)
        @constraint(model, mean_alpha - αE[j] <= abar)
    end

    # Paper Eq. (10e), retained EXACTLY as written in the paper.
    @expression(model, curtailment_cost,
        sum(lambda[h] * e_available[h] * αE[exporter_pos[h]] * Δt
            for h in exporters))
    @constraint(model,
        curtailment_cost <= gamma_star * (1.0 + epsilon)
    )

    # Paper Eq. (10a): minimize maximum individual deviation.
    # One optimization only; no secondary objective or tie-breaking.
    @objective(model, Min, abar)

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
            abar=NaN,
            mean_alpha=NaN,
            curtailment_cost=NaN,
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
        abar=value(abar),
        mean_alpha=value(mean_alpha),
        curtailment_cost=value(curtailment_cost),
        op_Vmax_pu=maximum(sqrt.(max.(vval[2:end], 0.0))),
        solver_time_s=solver_time_s
    )
end

###############################################################################
# SUMMARY
###############################################################################

function empty_summary()
    DataFrame(
        t_idx=Int[],
        minute=Int[],
        status=String[],
        gamma_star_EUR=Float64[],
        epsilon=Float64[],
        abar=Float64[],
        mean_alpha=Float64[],
        individual_cost_EUR=Float64[],
        op_Vmax_pu=Float64[],
        smart_curtailed_kWh=Float64[],
        solver_time_s=Float64[]
    )
end

###############################################################################
# MAIN
###############################################################################

function run(config::Config=Config())
    season = config.season
    kblock = config.kblock
    epsilon = config.epsilon
    Δt = delta_t(config)

    util_dir = model_results_dir(config, "Utilitarian")
    outdir = model_results_dir(config, "Individual")
    mkpath(outdir)

    util_summary_path = joinpath(
        util_dir,
        @sprintf("utilitarian_summary_%s_%dmin.csv", season, kblock)
    )
    util_smart_path = joinpath(
        util_dir,
        @sprintf("utilitarian_smart_pv_%s_%dmin.csv", season, kblock)
    )

    for path in (
        baseline_path(config),
        smart_pv_path(config),
        old_pv_path(config),
        smart_tariff_path(config),
        old_tariff_path(config),
        util_summary_path,
        util_smart_path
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
    smart_tariffs = data.smart_tariff
    smart_assets = data.smart_assets

    util_summary = CSV.read(util_summary_path, DataFrame)
    util_smart = CSV.read(util_smart_path, DataFrame)

    minutes = Int.(baseline_df.minute)
    H = length(smart_assets)

    required_summary = [
        :t_idx, :minute, :status, :gamma_star_EUR, :smart_curtailed_kWh
    ]
    all(c -> c in propertynames(util_summary), required_summary) ||
        error("Utilitarian summary is missing required columns: $(required_summary)")

    required_smart = [
        :t_idx, :minute, :node, :inverter_id, :alpha,
        :lambda_EUR_per_kWh,
        :gross_available_kW,
        :export_available_kW,
        :inverter_output_after_curtailment_kW,
        :export_after_curtailment_kW,
        :curtailed_export_kWh,
        :profit_before_curtailment_EUR,
        :profit_after_curtailment_EUR,
        :profit_loss_curtailment_EUR
    ]
    all(c -> c in propertynames(util_smart), required_smart) ||
        error("Utilitarian smart-PV results are missing required columns.")

    nrow(util_summary) == length(minutes) ||
        error("Utilitarian summary does not contain one row per timestep.")
    Int.(util_summary.t_idx) == collect(eachindex(minutes)) ||
        error("Utilitarian summary t_idx does not match the input time grid.")
    Int.(util_summary.minute) == minutes ||
        error("Utilitarian summary minute column does not match the input time grid.")

    nrow(util_smart) == H * length(minutes) ||
        error("Utilitarian smart-PV file does not contain every inverter at every timestep.")

    # Re-optimize only timesteps where Utilitarian actually curtailed smart export.
    solve_mask =
        (util_summary.status .== "OPTIMAL") .&
        (util_summary.smart_curtailed_kWh .> config.active_curtailment_tol_kWh)

    solve_tidx = Int.(util_summary.t_idx[solve_mask])
    solve_set = Set(solve_tidx)

    gamma_star_by_t = Dict{Int,Float64}()
    for t_idx in solve_tidx
        gamma_star_by_t[t_idx] =
            Float64(util_summary.gamma_star_EUR[t_idx])
    end

    println("Scenario: ", scenario_tag(config))
    println("Season: ", season)
    println("Control interval: ", kblock, " min")
    println("Smart PV inverters: ", H)
    println("Utilitarian timesteps with actual smart active curtailment: ",
            length(solve_tidx))
    println(@sprintf("Sacrifice level epsilon: %.4f", epsilon))

    fair_results = empty_smart_results()
    summary = empty_summary()

    solved_count = 0
    copied_count = 0
    solver_issue_count = 0

    # Build direct lookup for the already-computed Utilitarian rows.
    util_rows_by_t = Dict{Int,DataFrame}()
    for t_idx in eachindex(minutes)
        rows = util_smart[util_smart.t_idx .== t_idx, :]
        nrow(rows) == H ||
            error("Incomplete Utilitarian smart results at t_idx=$t_idx")
        sort!(rows, [:node, :inverter_id])
        util_rows_by_t[t_idx] = rows
    end

    for t_idx in eachindex(minutes)
        minute_t = minutes[t_idx]
        util_rows = util_rows_by_t[t_idx]

        if !(t_idx in solve_set)
            copied_count += 1

            for row in eachrow(util_rows)
                push!(fair_results, (
                    Int(row.t_idx),
                    Int(row.minute),
                    Int(row.node),
                    Int(row.inverter_id),
                    Float64(row.alpha),
                    Float64(row.lambda_EUR_per_kWh),
                    Float64(row.gross_available_kW),
                    Float64(row.export_available_kW),
                    Float64(row.inverter_output_after_curtailment_kW),
                    Float64(row.export_after_curtailment_kW),
                    Float64(row.curtailed_export_kWh),
                    Float64(row.profit_before_curtailment_EUR),
                    Float64(row.profit_after_curtailment_EUR),
                    Float64(row.profit_loss_curtailment_EUR)
                ))
            end

            smart_curtailed =
                sum(Float64.(util_rows.curtailed_export_kWh))

            push!(summary, (
                t_idx,
                minute_t,
                "COPIED_UTILITARIAN",
                Float64(util_summary.gamma_star_EUR[t_idx]),
                epsilon,
                NaN,
                begin
                    exporter_rows = util_rows[util_rows.export_available_kW .> 0.0, :]
                    isempty(exporter_rows.alpha) ? 0.0 : mean(Float64.(exporter_rows.alpha))
                end,
                Float64(util_summary.gamma_star_EUR[t_idx]),
                NaN,
                smart_curtailed,
                0.0
            ))
            continue
        end

        gamma_star = gamma_star_by_t[t_idx]

        res = solve_one_timestep(
            t_idx,
            baseline_df,
            smart_df,
            smart_tariffs,
            smart_assets,
            gamma_star,
            Float64(epsilon),
            config
        )

        if res.status == "OPTIMAL"
            solved_count += 1
            smart_curtailed_total_kWh = 0.0

            for h in 1:H
                a = smart_assets[h]
                row = smart_result_row(
                    t_idx=t_idx,
                    minute=minute_t,
                    node=a.node,
                    inverter_id=a.id,
                    alpha=res.alpha[h],
                    lambda=res.lambda[h],
                    gross_available_kW=res.g_available[h],
                    export_available_kW=res.e_available[h],
                    inverter_output_kW=res.g[h],
                    export_after_curtailment_kW=res.export_grid[h],
                    delta_t=Δt
                )
                push!(fair_results, row)
                smart_curtailed_total_kWh += row.curtailed_export_kWh
            end

            push!(summary, (
                t_idx,
                minute_t,
                "OPTIMAL",
                gamma_star,
                epsilon,
                res.abar,
                res.mean_alpha,
                res.curtailment_cost,
                res.op_Vmax_pu,
                smart_curtailed_total_kWh,
                res.solver_time_s
            ))
        else
            solver_issue_count += 1
            @warn "Individual-fair solve failed" t_idx minute_t epsilon status=res.status

            for h in 1:H
                a = smart_assets[h]
                gross_available_kW =
                    max(0.0, Float64(smart_df[t_idx, a.gcol]))
                export_available_kW =
                    max(0.0, Float64(smart_df[t_idx, a.ecol]))
                λ = Float64(
                    smart_tariffs[t_idx, tariff_column(a.node, a.id)]
                )

                push!(fair_results, (
                    t_idx,
                    minute_t,
                    a.node,
                    a.id,
                    NaN,
                    λ,
                    gross_available_kW,
                    export_available_kW,
                    NaN,
                    NaN,
                    NaN,
                    λ * export_available_kW * Δt,
                    NaN,
                    NaN
                ))
            end

            push!(summary, (
                t_idx,
                minute_t,
                res.status,
                gamma_star,
                epsilon,
                NaN,
                NaN,
                NaN,
                NaN,
                NaN,
                res.solver_time_s
            ))
        end
    end

    sort!(fair_results, [:t_idx, :node, :inverter_id])
    sort!(summary, :t_idx)

    fair_smart_outpath = joinpath(
        outdir,
        @sprintf("individual_smart_pv_%s_%dmin.csv", season, kblock)
    )
    summary_outpath = joinpath(
        outdir,
        @sprintf("individual_summary_%s_%dmin.csv", season, kblock)
    )

    CSV.write(fair_smart_outpath, fair_results)
    CSV.write(summary_outpath, summary)

    println()
    println("Individual-fair processing:")
    println(@sprintf("  epsilon:               %.4f", epsilon))
    println("  fair LPs solved:       ", solved_count)
    println("  copied timesteps:      ", copied_count)
    println("  solver issues:         ", solver_issue_count)
    println()
    println("Saved:")
    println("  Summary  -> ", summary_outpath)
    println("  Smart PV -> ", fair_smart_outpath)

    return (
        summary=summary,
        smart_results=fair_results,
        summary_path=summary_outpath,
        smart_path=fair_smart_outpath
    )
end

end # module Individual