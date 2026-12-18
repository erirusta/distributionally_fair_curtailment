module Wasserstein

using CSV, DataFrames, Printf
using JuMP, Gurobi
const MOI = JuMP.MOI

using ..P2PConfig
using ..P2PConfig: Config, delta_t, scenario_tag, model_results_dir,
                   baseline_path, smart_pv_path, old_pv_path,
                   smart_tariff_path, old_tariff_path, vulnerability_groups
using ..P2PCommon
using ..P2PCommon: NETWORK, load_case_data, tariff_column,
                   baseline_injections, smart_timestep_data,
                   add_lindistflow!, add_smart_inverter_constraints!,
                   empty_smart_results, smart_result_row

export run

###############################################################################
# VULNERABILITY GROUPS
###############################################################################

function build_vulnerability_groups(smart_assets, n_groups::Int)
    node_groups = vulnerability_groups(n_groups)
    groups = Vector{Vector{Int}}(undef, length(node_groups))

    for g in eachindex(node_groups)
        groups[g] = [
            h for h in eachindex(smart_assets)
            if smart_assets[h].node in node_groups[g]
        ]
    end

    assigned = sort(vcat(groups...))
    expected = collect(eachindex(smart_assets))
    assigned == expected || error(
        "Vulnerability groups must be mutually exclusive and collectively " *
        "exhaustive over all smart peers."
    )

    return groups
end

group_pairs(G::Int) = [(g, gp) for g in 1:G for gp in (g + 1):G]

###############################################################################
# TRANSPORTATION SUBPROBLEM — EXACT MONOTONE COUPLING (NO OPTIMIZER)
#
# With alpha fixed, the 1-Wasserstein transport problem between two empirical
# distributions on R with uniform masses has an optimal monotone coupling.
# We sort within each group, then match cumulative probability intervals.
# This constructs BOTH the exact distance and a valid optimal transport pi.
# Store only positive-mass pairs, indexed by ORIGINAL positions within each group.
# The second LP creates distance variables only for these pairs.
###############################################################################

const TransportEntry = Tuple{Int,Int,Float64}  # (local i, local j, mass)
const SparseTransportPlans = Dict{Tuple{Int,Int},Vector{TransportEntry}}

###############################################################################

function solve_transportation(alpha_k::Vector{Float64}, exporter_groups)
    t_start = time_ns()
    active_groups = findall(g -> !isempty(exporter_groups[g]), eachindex(exporter_groups))
    pairs = [(g, gp) for g in active_groups for gp in active_groups if g < gp]
    plans = SparseTransportPlans()
    Wmax = 0.0

    # Each group is sorted only once, even if it participates in several pairs.
    # The permutation refers to local positions in exporter_groups[g].
    orders = Dict(g => sortperm(exporter_groups[g]; by=h -> alpha_k[h])
                  for g in active_groups)

    for (g, gp) in pairs
        Sg = exporter_groups[g]
        Sgp = exporter_groups[gp]
        ng, ngp = length(Sg), length(Sgp)
        order_g = orders[g]
        order_gp = orders[gp]
        entries = TransportEntry[]
        sizehint!(entries, ng + ngp - 1)

        # Exact one-dimensional monotone coupling of the uniform empirical masses.
        # Only overlapping quantile intervals have positive transport mass.
        i, j = 1, 1
        left = 0.0
        cost = 0.0
        while i <= ng && j <= ngp
            right = min(i / ng, j / ngp)
            mass = max(0.0, right - left)
            if mass > 0.0
                ii, jj = order_g[i], order_gp[j]
                push!(entries, (ii, jj, mass))
                cost += mass * abs(alpha_k[Sg[ii]] - alpha_k[Sgp[jj]])
            end
            left = right
            if i / ng <= right + 1e-14
                i += 1
            end
            if j / ngp <= right + 1e-14
                j += 1
            end
        end
        plans[(g, gp)] = entries
        Wmax = max(Wmax, cost)
    end

    return (
        status="OPTIMAL",
        pi=plans,
        Wmax=Wmax,
        solver_time_s=(time_ns() - t_start) / 1e9
    )
end

###############################################################################
# COLLECTIVELY FAIR SUBPROBLEM
#
# pi is fixed. alpha, rho and d are optimized.
###############################################################################

function solve_collective_one_timestep(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_tariffs::DataFrame,
    smart_assets,
    exporter_groups,
    pi_fixed::SparseTransportPlans,
    gamma_star::Float64,
    epsilon::Float64,
    config::Config
)
    H = length(smart_assets)
    H > 0 || error("Wasserstein model requires at least one smart inverter.")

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

    exporters = findall(>(0.0), e_available)
    NE = length(exporters)
    NE > 0 || error("Wasserstein model called at a timestep with no smart exporters.")
    exporter_pos = Dict(h => k for (k, h) in enumerate(exporters))

    active_groups = findall(g -> !isempty(exporter_groups[g]), eachindex(exporter_groups))
    pairs = [(g, gp) for g in active_groups for gp in active_groups if g < gp]

    smart_by_node = [Int[] for _ in 1:nodes]
    for h in 1:H
        push!(smart_by_node[smart_assets[h].node], h)
    end

    model = Model(Gurobi.Optimizer)

    # Active curtailment only for current exporters E_t.
    @variable(model, 0 <= αE[1:NE] <= config.alpha_max)

    # Reactive control remains available to all smart inverters S.
    @variable(model, -rhobar[h] <= ρ[h=1:H] <= 0.0)
    @variable(model, Wmax >= 0.0)

    @expression(model, g[h in 1:H],
        g_available[h] -
        (haskey(exporter_pos, h) ? e_available[h] * αE[exporter_pos[h]] : 0.0)
    )
    @expression(model, e_grid[h in 1:H],
        e_available[h] *
        (haskey(exporter_pos, h) ? (1.0 - αE[exporter_pos[h]]) : 1.0)
    )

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

    add_smart_inverter_constraints!(model, g, ρ, sbar)

    @expression(model, curtailment_cost,
        sum(
            lambda[h] * e_available[h] * αE[exporter_pos[h]] * Δt
            for h in exporters
        )
    )
    @constraint(model,
        curtailment_cost <= gamma_star * (1.0 + epsilon)
    )

    # Sparse Wasserstein constraints: pi is fixed, and only positive-mass
    # transport pairs affect the objective. All current exporters, including
    # those with alpha == 0, remain eligible for curtailment in the LP.
    for (g, gp) in pairs
        Sg = exporter_groups[g]
        Sgp = exporter_groups[gp]
        entries = pi_fixed[(g, gp)]

        # Each transport entry is (local position in Sg, local position in Sgp, mass).
        # Unmatched (zero-pi) household pairs need no d variable or constraints.
        d = @variable(model, [1:length(entries)], lower_bound=0.0)
        for p in eachindex(entries)
            i, j, _ = entries[p]
            h = Sg[i]
            hp = Sgp[j]
            @constraint(model,
                d[p] >= αE[exporter_pos[h]] - αE[exporter_pos[hp]])
            @constraint(model,
                d[p] >= αE[exporter_pos[hp]] - αE[exporter_pos[h]])
        end

        @constraint(model,
            sum(entries[p][3] * d[p] for p in eachindex(entries)) <= Wmax)
    end

    if length(active_groups) <= 1
        @constraint(model, Wmax == 0.0)
    end

    @objective(model, Min, Wmax)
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
            Wmax=NaN,
            curtailment_cost=NaN,
            op_Vmax_pu=NaN,
            solver_time_s=solver_time_s
        )
    end

    alpha_full = zeros(Float64, H)
    for h in exporters
        alpha_full[h] = value(αE[exporter_pos[h]])
    end

    vval = value.(v)
    return (
        status="OPTIMAL",
        g_available=g_available,
        e_available=e_available,
        lambda=lambda,
        g=value.(g),
        export_grid=value.(e_grid),
        alpha=alpha_full,
        rho=value.(ρ),
        Wmax=value(Wmax),
        curtailment_cost=value(curtailment_cost),
        op_Vmax_pu=maximum(sqrt.(max.(vval[2:end], 0.0))),
        solver_time_s=solver_time_s
    )
end

###############################################################################
# ALTERNATING ALGORITHM
###############################################################################

function solve_alternating(
    t_idx::Int,
    alpha0::Vector{Float64},
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_tariffs::DataFrame,
    smart_assets,
    groups,
    gamma_star::Float64,
    epsilon::Float64,
    config::Config
)
    # Build E_{g,t} once for this timestep from positive available export.
    exporters = Set(
        h for h in eachindex(smart_assets)
        if max(0.0, Float64(smart_df[t_idx, smart_assets[h].ecol])) > 0.0
    )
    exporter_groups = [
        [h for h in grp if h in exporters]
        for grp in groups
    ]

    alpha_k = copy(alpha0)
    # Non-exporters do not carry an active-curtailment ratio.
    for h in eachindex(alpha_k)
        if !(h in exporters)
            alpha_k[h] = 0.0
        end
    end
    solver_time_s = 0.0

    W_transport = 0.0
    W_collective = Inf
    iteration = 0
    last_res = nothing

    while abs(W_transport - W_collective) > config.wasserstein_tol &&
          iteration < config.wasserstein_max_iter

        # Step 1: alpha^(k) fixed -> optimize transport plan pi^(k+1).
        transport = solve_transportation(alpha_k, exporter_groups)
        solver_time_s += transport.solver_time_s

        if transport.status != "OPTIMAL"
            H = length(alpha0)
            return (
                status="TRANSPORT_$(transport.status)",
                alpha=fill(NaN, H),
                rho=fill(NaN, H),
                g=fill(NaN, H),
                export_grid=fill(NaN, H),
                g_available=fill(NaN, H),
                e_available=fill(NaN, H),
                lambda=fill(NaN, H),
                W_transport=NaN,
                W_collective=NaN,
                iterations=iteration,
                converged=false,
                curtailment_cost=NaN,
                op_Vmax_pu=NaN,
                solver_time_s=solver_time_s
            )
        end

        W_transport = transport.Wmax

        # Step 2: pi^(k+1) fixed -> optimize alpha, rho and distances.
        res = solve_collective_one_timestep(
            t_idx,
            baseline_df,
            smart_df,
            smart_tariffs,
            smart_assets,
            exporter_groups,
            transport.pi,
            gamma_star,
            epsilon,
            config
        )
        solver_time_s += res.solver_time_s

        if res.status != "OPTIMAL"
            return (
                status="COLLECTIVE_$(res.status)",
                alpha=res.alpha,
                rho=res.rho,
                g=res.g,
                export_grid=res.export_grid,
                g_available=res.g_available,
                e_available=res.e_available,
                lambda=res.lambda,
                W_transport=W_transport,
                W_collective=NaN,
                iterations=iteration,
                converged=false,
                curtailment_cost=NaN,
                op_Vmax_pu=NaN,
                solver_time_s=solver_time_s
            )
        end

        W_collective = res.Wmax
        alpha_k = copy(res.alpha)
        last_res = res
        iteration += 1
    end

    last_res === nothing &&
        error("Alternating algorithm terminated before its first iteration.")

    converged =
        abs(W_transport - W_collective) <= config.wasserstein_tol

    # The fixed-pi LP objective is an upper bound for the Wasserstein
    # distance at the NEW alpha. Re-evaluate the exact distance for output.
    final_transport = solve_transportation(last_res.alpha, exporter_groups)
    solver_time_s += final_transport.solver_time_s

    return (
        status="OPTIMAL",
        alpha=last_res.alpha,
        rho=last_res.rho,
        g=last_res.g,
        export_grid=last_res.export_grid,
        g_available=last_res.g_available,
        e_available=last_res.e_available,
        lambda=last_res.lambda,
        W_transport=W_transport,
        W_collective=final_transport.Wmax,
        iterations=iteration,
        converged=converged,
        curtailment_cost=last_res.curtailment_cost,
        op_Vmax_pu=last_res.op_Vmax_pu,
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
        n_groups=Int[],
        iterations=Int[],
        converged=Bool[],
        W_transport=Float64[],
        W_wasserstein=Float64[],
        wasserstein_cost_EUR=Float64[],
        op_Vmax_pu=Float64[],
        smart_curtailed_kWh=Float64[],
        solver_time_s=Float64[]
    )
end

###############################################################################
# MAIN
###############################################################################

function run(
    config::Config=Config();
    previous_smart_results::Union{Nothing,DataFrame}=nothing
)
    season = config.season
    kblock = config.kblock
    epsilon = config.epsilon
    n_groups = config.n_groups
    Δt = delta_t(config)

    util_dir = model_results_dir(config, "Utilitarian")
    outdir = model_results_dir(config, "Wasserstein")
    mkpath(outdir)

    util_summary_path = joinpath(
        util_dir,
        @sprintf("utilitarian_summary_%s_%dmin.csv", season, kblock)
    )
    util_smart_path = joinpath(
        util_dir,
        @sprintf("utilitarian_smart_pv_%s_%dmin.csv", season, kblock)
    )

    # Mean and Wasserstein results use the same scenario/epsilon configuration.
    mean_dir = model_results_dir(config, "Mean")
    mean_smart_path = joinpath(
        mean_dir,
        @sprintf("mean_smart_pv_%s_%dmin_%dg.csv", season, kblock, n_groups)
    )

    for path in (
        baseline_path(config),
        smart_pv_path(config),
        old_pv_path(config),
        smart_tariff_path(config),
        old_tariff_path(config),
        util_summary_path,
        util_smart_path,
        mean_smart_path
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
    mean_smart = CSV.read(mean_smart_path, DataFrame)

    minutes = Int.(baseline_df.minute)
    H = length(smart_assets)
    groups = build_vulnerability_groups(smart_assets, n_groups)

    required_summary = [
        :t_idx, :minute, :status, :gamma_star_EUR, :smart_curtailed_kWh
    ]
    all(c -> c in propertynames(util_summary), required_summary) ||
        error("Utilitarian summary is missing required columns.")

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

    required_mean = [:t_idx, :node, :inverter_id, :alpha]
    all(c -> c in propertynames(mean_smart), required_mean) ||
        error("Mean smart-PV results are missing required columns.")
    nrow(mean_smart) == H * length(minutes) ||
        error("Mean smart-PV file does not contain every inverter at every timestep.")
    if :epsilon in propertynames(mean_smart)
        all(abs.(Float64.(mean_smart.epsilon) .- epsilon) .<= 1e-10) ||
            error("Mean results have a different sacrifice epsilon.")
    end

    # Only timesteps with actual smart active curtailment are re-optimized.
    solve_mask =
        (util_summary.status .== "OPTIMAL") .&
        (util_summary.smart_curtailed_kWh .>
            config.active_curtailment_tol_kWh)

    solve_tidx = Int.(util_summary.t_idx[solve_mask])
    solve_set = Set(solve_tidx)

    # gamma* still comes from Utilitarian; alpha^(0) comes EXCLUSIVELY from
    # the Mean formulation, at the same epsilon and for the same timestep.
    gamma_star_by_t = Dict{Int,Float64}()
    alpha0_by_t = Dict{Int,Vector{Float64}}()

    util_rows_by_t = Dict{Int,DataFrame}()

    for t_idx in eachindex(minutes)
        rows = util_smart[util_smart.t_idx .== t_idx, :]
        nrow(rows) == H ||
            error("Incomplete Utilitarian smart results at t_idx=$t_idx")
        sort!(rows, [:node, :inverter_id])
        util_rows_by_t[t_idx] = rows
    end

    # Key Mean rows by timestep and unique inverter identity; never rely on
    # row order, and never combine different sources into one alpha vector.
    mean_alpha = Dict{Tuple{Int,Int,Int},Float64}()
    for row in eachrow(mean_smart)
        key = (Int(row.t_idx), Int(row.node), Int(row.inverter_id))
        haskey(mean_alpha, key) && error("Duplicate Mean result for $key")
        a = ismissing(row.alpha) ? NaN : Float64(row.alpha)
        mean_alpha[key] = a
    end

    for t_idx in solve_tidx
        gamma_star_by_t[t_idx] = Float64(util_summary.gamma_star_EUR[t_idx])
        alpha0 = zeros(Float64, H)
        for (h, asset) in enumerate(smart_assets)
            key = (t_idx, asset.node, asset.id)
            haskey(mean_alpha, key) || error("Missing Mean initialization for $key")
            a = mean_alpha[key]
            e_available = Float64(smart_df[t_idx, asset.ecol])

            if e_available > 0.0
                isfinite(a) && -1e-7 <= a <= config.alpha_max + 1e-7 ||
                    error("Invalid Mean alpha=$a for exporting household $key")
            
                alpha0[h] = clamp(a, 0.0, config.alpha_max)
            else
                isnan(a) ||
                    error("Expected NaN alpha for non-exporting household $key")
            
                alpha0[h] = 0.0  # Internal placeholder; excluded from optimization
            end
        end
        alpha0_by_t[t_idx] = alpha0
    end

    # The previous-epsilon solution is NEVER used for initialization.
    if previous_smart_results !== nothing
        @warn "previous_smart_results is ignored: initialization uses Mean results at the current epsilon."
    end

    println("Scenario: ", scenario_tag(config))
    println("Season: ", season)
    println("Control interval: ", kblock, " min")
    println("Smart PV inverters: ", H)
    println("Number of vulnerability groups: ", n_groups)
    println("Initialization: Mean at current epsilon (", mean_smart_path, ")")
    println("Static vulnerability-group sizes: ", join(length.(groups), ", "))
    println("Timesteps with actual smart active curtailment: ",
            length(solve_tidx))
    println(@sprintf("Sacrifice level epsilon: %.4f", epsilon))
    println(@sprintf(
        "Alternating convergence tolerance: %.3e",
        config.wasserstein_tol
    ))
    println("Maximum alternating iterations: ",
            config.wasserstein_max_iter)

    fair_results = empty_smart_results()
    summary = empty_summary()

    solved_count = 0
    copied_count = 0
    solver_issue_count = 0
    max_iter_count = 0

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

            push!(summary, (
                t_idx,
                minute_t,
                "COPIED_UTILITARIAN",
                Float64(util_summary.gamma_star_EUR[t_idx]),
                epsilon,
                n_groups,
                0,
                true,
                NaN,
                NaN,
                Float64(util_summary.gamma_star_EUR[t_idx]),
                NaN,
                sum(Float64.(util_rows.curtailed_export_kWh)),
                0.0
            ))
            continue
        end

        res = solve_alternating(
            t_idx,
            alpha0_by_t[t_idx],
            baseline_df,
            smart_df,
            smart_tariffs,
            smart_assets,
            groups,
            gamma_star_by_t[t_idx],
            Float64(epsilon),
            config
        )

        if res.status == "OPTIMAL"
            solved_count += 1
            !res.converged && (max_iter_count += 1)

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
                res.converged ? "OPTIMAL_CONVERGED" : "OPTIMAL_MAX_ITER",
                gamma_star_by_t[t_idx],
                epsilon,
                n_groups,
                res.iterations,
                res.converged,
                res.W_transport,
                res.W_collective,
                res.curtailment_cost,
                res.op_Vmax_pu,
                smart_curtailed_total_kWh,
                res.solver_time_s
            ))
        else
            solver_issue_count += 1
            @warn "Wasserstein-fair solve failed" t_idx minute_t epsilon status=res.status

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
                gamma_star_by_t[t_idx],
                epsilon,
                n_groups,
                res.iterations,
                false,
                res.W_transport,
                res.W_collective,
                NaN,
                NaN,
                NaN,
                res.solver_time_s
            ))
        end
    end

    sort!(fair_results, [:t_idx, :node, :inverter_id])
    sort!(summary, :t_idx)

    smart_outpath = joinpath(
        outdir,
        @sprintf("wasserstein_smart_pv_%s_%dmin_%dg.csv",
                 season, kblock, n_groups)
    )
    summary_outpath = joinpath(
        outdir,
        @sprintf("wasserstein_summary_%s_%dmin_%dg.csv",
                 season, kblock, n_groups)
    )

    # Iteration count and cumulative transport-computation + LP solve time are stored in the existing
    # Wasserstein summary; no separate timing file is needed.
    solved_summary = summary[summary.status .!= "COPIED_UTILITARIAN", :]

    CSV.write(smart_outpath, fair_results)
    CSV.write(summary_outpath, summary)

    solved_times = solved_summary.solver_time_s[
        isfinite.(solved_summary.solver_time_s) .&
        (solved_summary.solver_time_s .> 0.0)
    ]
    total_solver_time_s = isempty(solved_times) ? 0.0 : sum(solved_times)
    average_solver_time_s = isempty(solved_times) ? 0.0 : sum(solved_times) / length(solved_times)
    maximum_solver_time_s = isempty(solved_times) ? 0.0 : maximum(solved_times)

    println()
    println("Wasserstein-fair processing:")
    println(@sprintf("  epsilon:                    %.4f", epsilon))
    println("  curtailed timesteps solved: ", solved_count)
    println("  copied timesteps:           ", copied_count)
    println("  max-iteration timesteps:    ", max_iter_count)
    println("  solver issues:              ", solver_issue_count)
    println(@sprintf("  total alternating time:     %.6f s", total_solver_time_s))
    println(@sprintf("  average time / timestep:    %.6f s", average_solver_time_s))
    println(@sprintf("  maximum time / timestep:    %.6f s", maximum_solver_time_s))
    println()
    println("Saved:")
    println("  Summary  -> ", summary_outpath)
    println("  Smart PV -> ", smart_outpath)

    return (
        summary=summary,
        smart_results=fair_results,
        summary_path=summary_outpath,
        smart_path=smart_outpath,
        total_solver_time_s=total_solver_time_s,
        average_solver_time_s=average_solver_time_s,
        maximum_solver_time_s=maximum_solver_time_s
    )
end

end # module Wasserstein