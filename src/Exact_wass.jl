# Independent batch experiment. Do not include in Main.jl.
# Needs Config.jl, Common.jl, and Wasserstein.jl beside this file.
# julia --project=. Run_exact.jl
# Each of 12 independent Gurobi runs has a 3600-s optimization limit.
# Results are checkpointed after EACH case and completed cases are skipped on rerun.
module ExactWassersteinBatch

using CSV, DataFrames, Printf, JuMP, Gurobi, Dates, Statistics
const MOI = JuMP.MOI
include(joinpath(@__DIR__, "Config.jl"))
include(joinpath(@__DIR__, "Common.jl"))
include(joinpath(@__DIR__, "Wasserstein.jl"))
using .P2PConfig
using .P2PCommon

const EPSILONS = [0.10, 0.30, 0.50, 0.70]
const N_GROUPS = 2
const TIME_LIMIT_S = 3600.0
const FIXED_INTERVALS = [("early", 11 * 60 + 20),
                         ("midday", 12 * 60),
                         ("late", 14 * 60 + 20)]

function read_csv(path)
    isfile(path) || error("Missing required file: $path")
    CSV.read(path, DataFrame)
end

function inputs(c)
    return (baseline_path(c), smart_pv_path(c), old_pv_path(c),
            smart_tariff_path(c), old_tariff_path(c))
end

function existing_paths(c)
    udir = model_results_dir(c, "Utilitarian")
    adir = model_results_dir(c, "Wasserstein")
    return (
        util=joinpath(udir, @sprintf("utilitarian_summary_%s_%dmin.csv", c.season, c.kblock)),
        summary=joinpath(adir, @sprintf("wasserstein_summary_%s_%dmin_%dg.csv", c.season, c.kblock, N_GROUPS)),
        smart=joinpath(adir, @sprintf("wasserstein_smart_pv_%s_%dmin_%dg.csv", c.season, c.kblock, N_GROUPS))
    )
end

function load_alternating(c)
    p = existing_paths(c)
    u = read_csv(p.util)
    a = read_csv(p.summary)
    s = read_csv(p.smart)
    nrow(a) == nrow(u) || error("Utilitarian and alternating time grid sizes mismatch")
    all(abs.(Float64.(a.epsilon) .- c.epsilon) .<= 1e-9) || error("Wrong epsilon in $(p.summary)")
    all(Int.(a.n_groups) .== N_GROUPS) || error("Wrong group count in $(p.summary)")
    return (util=u, summary=a, smart=s)
end

# The CSV minute column is 1-based: 00:00 -> minute 1, 11:20 -> minute 681.
# FIXED_INTERVALS uses ordinary clock minutes measured from midnight.
# Reject any interval that is missing or unsuitable for any epsilon level.
function choose_intervals(c, alt_by_epsilon, assets, smart_df)
    u = alt_by_epsilon[first(EPSILONS)].util
    for res in values(alt_by_epsilon)
        isequal(select(res.util, [:t_idx, :minute, :gamma_star_EUR]),
                select(u, [:t_idx, :minute, :gamma_star_EUR])) ||
            error("Utilitarian summaries differ across epsilon; refuse to compare")
    end
    groups = Wasserstein.build_vulnerability_groups(assets, N_GROUPS)
    selected = Tuple{String,Int}[]
    for (period, target_minute) in FIXED_INTERVALS
        rows = findall(==(target_minute + 1), Int.(u.minute))
        length(rows) == 1 || error("Expected one row for $period at clock minute $target_minute (CSV minute $(target_minute + 1)); found $(length(rows))")
        row_idx = only(rows)
        t = Int(u.t_idx[row_idx])
        t == row_idx || error("t_idx $t does not match data row $row_idx at minute $target_minute")
        r = u[row_idx, :]
        r.status == "OPTIMAL" || error("Utilitarian result not optimal at minute $target_minute")
        r.smart_curtailed_kWh > c.active_curtailment_tol_kWh ||
            error("No active smart curtailment at minute $target_minute")
        for epsilon in EPSILONS
            alt = alt_by_epsilon[epsilon]
            matches = alt.summary[alt.summary.t_idx .== t, :]
            nrow(matches) == 1 || error("Missing/duplicate alternating result for epsilon=$epsilon at minute=$target_minute")
            rr = matches[1, :]
            startswith(String(rr.status), "OPTIMAL") ||
                error("Alternating result not optimal at epsilon=$epsilon, minute=$target_minute")
            !ismissing(rr.W_wasserstein) && isfinite(Float64(rr.W_wasserstein)) ||
                error("Invalid Wasserstein metric at epsilon=$epsilon, minute=$target_minute")
        end
        all(grp -> any(h -> Float64(smart_df[t, assets[h].ecol]) > 0.0, grp), groups) ||
            error("At least one group has no exporting households at minute $target_minute")
        push!(selected, (period, t))
    end
    return selected
end

function direct_solve(c, epsilon, t_idx, gamma_star, data, log_path)
    baseline_df, smart_df, smart_tariffs, assets =
        data.baseline, data.smart_pv, data.smart_tariff, data.smart_assets
    H = length(assets)
    td = smart_timestep_data(t_idx, smart_df, smart_tariffs, assets; pf_min=c.pf_min)
    g_avail, e_avail, sbar, rhobar, lambda =
        td.g_available, td.e_available, td.sbar, td.rhobar, td.lambda
    exporters = findall(>(0.0), e_avail)
    NE = length(exporters)
    NE > 0 || error("No exporting households for interval $t_idx")
    exporter_pos = Dict(h => k for (k,h) in enumerate(exporters))
    groups = Wasserstein.build_vulnerability_groups(assets, N_GROUPS)
    exp_groups = [[h for h in grp if haskey(exporter_pos, h)] for grp in groups]
    all(g -> !isempty(g), exp_groups) || error("An exporter group is empty at t=$t_idx")
    S1, S2 = exp_groups
    n1, n2 = length(S1), length(S2)
    pbar, qbar = baseline_injections(t_idx, baseline_df; network=NETWORK)
    smart_by_node = [Int[] for _ in 1:NETWORK.nodes]
    for h in 1:H
        push!(smart_by_node[assets[h].node], h)
    end

    model = Model(Gurobi.Optimizer)
    set_optimizer_attribute(model, "NonConvex", 2)
    set_optimizer_attribute(model, "TimeLimit", TIME_LIMIT_S)
    set_optimizer_attribute(model, "MIPGap", 1e-4)
    set_optimizer_attribute(model, "Threads", 8)
    set_optimizer_attribute(model, "NumericFocus", 1)
    set_optimizer_attribute(model, "LogFile", log_path)

    @variable(model, 0 <= alphaE[1:NE] <= c.alpha_max)
    @variable(model, -rhobar[h] <= rho[h=1:H] <= 0.0)
    @variable(model, 0 <= barW <= c.alpha_max)

    @expression(model, generation[h in 1:H],
        g_avail[h] - (haskey(exporter_pos,h) ? e_avail[h]*alphaE[exporter_pos[h]] : 0.0))
    @expression(model, export_grid[h in 1:H],
        e_avail[h]*(haskey(exporter_pos,h) ? 1.0-alphaE[exporter_pos[h]] : 1.0))
    @expression(model, active_p[n in 1:NETWORK.nodes],
        pbar[n] + sum(export_grid[h] for h in smart_by_node[n]; init=0.0))
    @expression(model, reactive_q[n in 1:NETWORK.nodes],
        qbar[n] + sum(rho[h] for h in smart_by_node[n]; init=0.0))
    @expression(model, p_pu[n in 1:NETWORK.nodes], (active_p[n]/1000.0)/c.Sbase)
    @expression(model, q_pu[n in 1:NETWORK.nodes], (reactive_q[n]/1000.0)/c.Sbase)
    add_lindistflow!(model, p_pu, q_pu; network=NETWORK, V0=c.V0, Vmax=c.Vmax)
    add_smart_inverter_constraints!(model, generation, rho, sbar)
    @expression(model, cost,
        sum(lambda[h]*e_avail[h]*alphaE[exporter_pos[h]]*delta_t(c) for h in exporters))
    @constraint(model, cost <= gamma_star*(1.0+epsilon))

    # Fully variable transport plan: exact 1-Wasserstein minimization, not fixed-pi LP.
    @variable(model, 0 <= pi[1:n1, 1:n2] <= 1.0)
    @variable(model, 0 <= d[1:n1, 1:n2] <= c.alpha_max)
    @constraint(model, [i in 1:n1], sum(pi[i,j] for j in 1:n2) == 1.0/n1)
    @constraint(model, [j in 1:n2], sum(pi[i,j] for i in 1:n1) == 1.0/n2)
    for i in 1:n1, j in 1:n2
        h, hp = S1[i], S2[j]
        @constraint(model, d[i,j] >= alphaE[exporter_pos[h]] - alphaE[exporter_pos[hp]])
        @constraint(model, d[i,j] >= alphaE[exporter_pos[hp]] - alphaE[exporter_pos[h]])
    end
    # Nonconvex bilinear inequality: sum(pi_ij * d_ij) <= barW.
    @constraint(model, sum(pi[i,j]*d[i,j] for i in 1:n1, j in 1:n2) <= barW)
    @objective(model, Min, barW)


    # Independent cold-start solve (NO alternating warm start).
    optimize!(model)
    status = termination_status(model)
    primal = primal_status(model)
    elapsed = solve_time(model)
    incumbent = has_values(model) ? objective_value(model) : missing
    bound = try objective_bound(model) catch; missing end
    gap = try relative_gap(model) catch; missing end
    directW = missing
    actualcost = missing
    if has_values(model)
        alpha_full = zeros(Float64, H)
        for h in exporters
            alpha_full[h] = value(alphaE[exporter_pos[h]])
        end
        # Diagnostics only. The principal comparison uses Gurobi's reported barW.
        directW = Wasserstein.solve_transportation(alpha_full, exp_groups).Wmax
        actualcost = value(cost)
    end
    return (status=string(status), primal=string(primal), elapsed=elapsed,
        incumbent=incumbent, bound=bound, gap=gap, recomputedW=directW,
        actualcost=actualcost, NE=NE, n1=n1, n2=n2)
end

function alternating_metrics(res, t_idx, assets, smart_df)
    ar = res.summary[res.summary.t_idx .== t_idx, :]
    nrow(ar) == 1 || error("Missing/duplicate alternating summary at $t_idx")
    r = first(eachrow(ar))
    startswith(String(r.status), "OPTIMAL") || error("Alternating did not succeed at $t_idx")
    s = res.smart[res.smart.t_idx .== t_idx, :]
    length(assets) == nrow(s) || error("Incomplete alternating smart results at $t_idx")
    lookup = Dict((Int(x.node), Int(x.inverter_id)) => x.alpha for x in eachrow(s))
    alpha = zeros(Float64, length(assets))
    for (h,asset) in enumerate(assets)
        val = lookup[(asset.node, asset.id)]
        if Float64(smart_df[t_idx, asset.ecol]) > 0.0
            (ismissing(val) || !isfinite(Float64(val))) && error("Missing active alpha at $t_idx, asset=$h")
            alpha[h] = Float64(val)
        end
    end
    groups = Wasserstein.build_vulnerability_groups(assets, N_GROUPS)
    exp_groups = [[h for h in grp if Float64(smart_df[t_idx, assets[h].ecol]) > 0.0]
                  for grp in groups]
    recalculated = Wasserstein.solve_transportation(alpha, exp_groups).Wmax
    reported = Float64(r.W_wasserstein)
    abs(recalculated - reported) <= 1e-5 ||
        error("Alternating CSV distance differs from recomputed value: $reported vs $recalculated")
    return (w=reported, recalc=recalculated, time=Float64(r.solver_time_s),
        iterations=Int(r.iterations), converged=Bool(r.converged), status=String(r.status))
end

function save_summary(outdir)
    detail_dir = joinpath(outdir, "cases")
    paths = filter(f -> endswith(f, ".csv"), readdir(detail_dir; join=true))
    isempty(paths) && return
    frames = [CSV.read(path, DataFrame) for path in paths]
    df = reduce(vcat, frames)
    sort!(df, [:epsilon, :minute])
    CSV.write(joinpath(outdir, "batch_results.csv"), df)
    valid = filter(r -> !ismissing(r.gurobi_obj_barW) &&
        isfinite(Float64(r.gurobi_obj_barW)), df)
    if !isempty(valid)
        using_stats = combine(groupby(valid, :epsilon),
            nrow => :n_with_incumbent,
            :gurobi_obj_barW => mean => :mean_gurobi_barW,
            :alternating_W => mean => :mean_alternating_barW,
            :gurobi_time_s => mean => :mean_gurobi_time_s,
            :alternating_time_s => mean => :mean_alternating_time_s,
            :absolute_difference => mean => :mean_abs_difference,
            :alternating_better => sum => :n_alternating_better)
        CSV.write(joinpath(outdir, "summary_by_epsilon.csv"), using_stats)
    end
end

function run()
    base = Config(epsilon=first(EPSILONS), n_groups=N_GROUPS,
        p_house_smart=0.75, pf_old_surplus=0.90)
    outdir = joinpath(P2PConfig.OUTPUT_ROOT, "Appendix", "Exact")
    case_dir = joinpath(outdir, "cases")
    log_dir = joinpath(outdir, "logs")
    mkpath(case_dir); mkpath(log_dir)
    for path in inputs(base)
        isfile(path) || error("Missing baseline input $path. Restore original scenario files first.")
    end
    # Preserve the exact five optimization inputs used for this benchmark.
    archived_inputs = joinpath(outdir, "Inputs")
    mkpath(archived_inputs)
    for path in inputs(base)
        cp(path, joinpath(archived_inputs, basename(path)); force=true)
    end
    alt_by_epsilon = Dict{Float64,Any}()
    for epsilon in EPSILONS
        c = Config(epsilon=epsilon, n_groups=N_GROUPS,
            p_house_smart=base.p_house_smart, pf_old_surplus=base.pf_old_surplus)
        # Config(epsilon,n_groups) uses SAME other defaults. Ensure scenario paths match.
        inputs(c) == inputs(base) || error("Inconsistent scenario inputs")
        alt_by_epsilon[epsilon] = load_alternating(c)
        # Preserve alternating results for direct verification of each comparison.
        archived_alt = joinpath(outdir, "Alternating", @sprintf("eps%02d", round(Int,100epsilon)))
        mkpath(archived_alt)
        for path in values(existing_paths(c))
            cp(path, joinpath(archived_alt, basename(path)); force=true)
        end
    end
    data = load_case_data(
        baseline_path=baseline_path(base), smart_pv_path=smart_pv_path(base),
        old_pv_path=old_pv_path(base), smart_tariff_path=smart_tariff_path(base),
        old_tariff_path=old_tariff_path(base))
    selections = choose_intervals(base, alt_by_epsilon, data.smart_assets, data.smart_pv)
    util = alt_by_epsilon[first(EPSILONS)].util
    manifest = DataFrame(period=String[], t_idx=Int[], minute=Int[])
    println("\nSELECTED FIXED INTERVALS (same 3 across all 4 epsilon levels):")
    for (label,t_idx) in selections
        minute = Int(util.minute[t_idx])
        push!(manifest, (label, t_idx, minute))
        @printf("  %-6s : t_idx=%d, CSV minute=%d (clock %02d:%02d)\n",
                label, t_idx, minute, div(minute-1,60), mod(minute-1,60))
    end
    manifest_path = joinpath(outdir, "selected_intervals.csv")
    if isfile(manifest_path)
        old = CSV.read(manifest_path, DataFrame)
        isequal(old, manifest) || error("Selected intervals differ from earlier run. Remove or move old batch output before changing inputs.")
    else
        CSV.write(manifest_path, manifest)
    end
    println("\nTotal: 4 epsilon levels x 3 periods = 12 Gurobi solves; <= 12 hours solver time.\n")

    for epsilon in EPSILONS
        c = Config(epsilon=epsilon, n_groups=N_GROUPS,
            p_house_smart=base.p_house_smart, pf_old_surplus=base.pf_old_surplus)
        alt = alt_by_epsilon[epsilon]
        for (period,t_idx) in selections
            minute = Int(util.minute[t_idx])
            case_name = @sprintf("eps%02d_%s_minute%d", round(Int, 100epsilon), period, minute)
            path = joinpath(case_dir, case_name * ".csv")
            if isfile(path)
                println("SKIP completed case: ", case_name)
                continue
            end
            gamma_star = Float64(util.gamma_star_EUR[t_idx])
            alt_values = alternating_metrics(alt, t_idx, data.smart_assets, data.smart_pv)
            log_path = joinpath(log_dir, case_name * ".log")
            println("\n", "="^85)
            @printf("CASE: %s | epsilon=%.0f%% | %02d:%02d | budget=%.8f EUR\n",
                case_name, 100epsilon, div(minute-1,60), mod(minute-1,60), gamma_star*(1+epsilon))
            flush(stdout)
            # Failure of one run should not erase previous CSV checkpoints.
            try
                direct = direct_solve(c, epsilon, t_idx, gamma_star, data, log_path)
                absdiff = ismissing(direct.incumbent) ? missing :
                    Float64(direct.incumbent) - alt_values.w
                ratio = ismissing(direct.incumbent) || alt_values.w <= 1e-12 ? missing :
                    Float64(direct.incumbent) / alt_values.w
                faster = direct.elapsed / alt_values.time
                result = DataFrame(
                    period=[period], t_idx=[t_idx], minute=[minute],
                    epsilon=[epsilon], n_groups=[N_GROUPS],
                    group_1_exporters=[direct.n1], group_2_exporters=[direct.n2],
                    n_exporters=[direct.NE], gamma_star_EUR=[gamma_star],
                    sacrifice_budget_EUR=[gamma_star*(1+epsilon)],
                    gurobi_status=[direct.status], gurobi_primal_status=[direct.primal],
                    gurobi_time_s=[direct.elapsed], gurobi_obj_barW=[direct.incumbent],
                    gurobi_best_bound=[direct.bound], gurobi_gap=[direct.gap],
                    gurobi_recomputed_W=[direct.recomputedW],
                    gurobi_profit_loss_EUR=[direct.actualcost],
                    alternating_status=[alt_values.status],
                    alternating_converged=[alt_values.converged],
                    alternating_iterations=[alt_values.iterations],
                    alternating_time_s=[alt_values.time],
                    alternating_W=[alt_values.w],
                    alternating_W_recomputed=[alt_values.recalc],
                    absolute_difference=[absdiff],
                    gurobi_over_alternating_ratio=[ratio],
                    gurobi_over_alternating_time_ratio=[faster],
                    alternating_better=[!ismissing(absdiff) && absdiff > 0.0])
                CSV.write(path, result)
                save_summary(outdir)  # checkpoint the combined CSV each case
                println("Saved ", path)
                @printf("Alternating: W=%.9g, time=%.4f s, iterations=%d\n",
                    alt_values.w, alt_values.time, alt_values.iterations)
                println("Gurobi: status=", direct.status, ", W=", direct.incumbent,
                        ", time=", round(direct.elapsed; digits=2), " s, gap=", direct.gap)
                println("Gurobi/alternating objective ratio: ", ratio)
            catch err
                println(stderr, "ERROR for ", case_name, ": ", sprint(showerror, err))
                open(joinpath(log_dir, case_name * "_error.txt"), "w") do io
                    showerror(io, err, catch_backtrace())
                end
                # Continue to the next case. Inspect error file before citing results.
            end
            GC.gc()
        end
    end
    println("\nBatch finished. CSV outputs: ", outdir)
    return nothing
end
end # module

