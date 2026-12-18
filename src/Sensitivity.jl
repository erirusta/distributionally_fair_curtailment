module Sensitivity

using CSV, DataFrames, Statistics, Printf

# Technical sensitivity only:
# Archived CSV inputs -> Utilitarian -> Equality -> compact daily evaluation.
# Does NOT execute Individual, Mean, Wasserstein, or full Evaluation.
include(joinpath(@__DIR__, "Config.jl"))
include(joinpath(@__DIR__, "Common.jl"))
include(joinpath(@__DIR__, "Utilitarian.jl"))
include(joinpath(@__DIR__, "Equality.jl"))

using .P2PConfig: Config, model_results_dir, scenario_tag, vulnerability_groups, baseline_path, smart_pv_path, old_pv_path, smart_tariff_path, old_tariff_path
using .P2PCommon

export run_sensitivity

# -----------------------------------------------------------------------------
# Sensitivity configurations.
# -----------------------------------------------------------------------------
const SMART_SHARES = collect(0.20:0.20:1.00)
const OLD_PFS = [0.80, 0.85, 0.90, 0.95, 1.00]

const METRIC_TOL   = 1e-12

function require_columns(df::DataFrame, cols, label)
    missing_cols = setdiff(collect(cols), propertynames(df))
    isempty(missing_cols) || error("Missing columns in $label: $missing_cols")
end

function finite_values(x)
    vals = Float64.(collect(skipmissing(x)))
    return vals[isfinite.(vals)]
end


function checked_sum(df::DataFrame, column::Symbol, label::String)
    require_columns(df, [column], label)

    # No assets: zero contribution to total profit losses.
    nrow(df) == 0 && return 0.0

    vals = df[!, column]

    any(ismissing, vals) &&
        error("Missing $column values in $label")

    numbers = Float64.(vals)

    all(isfinite, numbers) ||
        error("Non-finite $column values in $label; check solver statuses")

    return sum(numbers; init=0.0)
end


# Same Gini definition as Evaluation.jl.
function gini(x::AbstractVector{<:Real}; tol::Float64=METRIC_TOL)
    vals = max.(Float64.(x), 0.0)
    n = length(vals)
    (n <= 1 || sum(vals) <= tol) && return 0.0
    sort!(vals)
    return 2.0 * sum(i * vals[i] for i in eachindex(vals)) / (n * sum(vals)) - (n + 1.0) / n
end

# Exact 1D Wasserstein-1 distance for empirical distributions with unequal sizes.
# Matches Evaluation.jl's quantile-integration method.
function empirical_w1(x::Vector{Float64}, y::Vector{Float64})
    isempty(x) && error("First group is empty")
    isempty(y) && error("Second group is empty")
    a, b = sort(x), sort(y)
    na, nb = length(a), length(b)
    i, j = 1, 1
    left, distance = 0.0, 0.0
    while i <= na && j <= nb
        local right = min(i / na, j / nb)
        distance += (right - left) * abs(a[i] - b[j])
        left = right
        if i / na <= left + 1e-14
            i += 1
        end
        if j / nb <= left + 1e-14
            j += 1
        end
    end
    return distance
end

function max_group_wasserstein(df::DataFrame, groups; tol::Float64=METRIC_TOL)
    require_columns(df, [:node, :alpha, :export_available_kW], "smart results")
    exporters = df.export_available_kW .> 0.0
    group_alpha = Vector{Float64}[]
    for group in groups
        local mask = exporters .& in.(Int.(df.node), Ref(group))
        local vals = finite_values(df[mask, :alpha])
        isempty(vals) || push!(group_alpha, vals)
    end
    length(group_alpha) <= 1 && return 0.0
    all(v -> maximum(abs.(v)) <= tol, group_alpha) && return 0.0
    return maximum(empirical_w1(group_alpha[g], group_alpha[h])
                   for g in 1:(length(group_alpha)-1)
                   for h in (g+1):length(group_alpha))
end

# Status classification: infeasible intervals are scientific results, not zero losses.
const SUCCESS_STATUSES = Set(["OPTIMAL", "NO_PV", "NO_OVERVOLTAGE", "REACTIVE_SUFFICIENT"])
const INFEASIBLE_STATUSES = Set(["INFEASIBLE", "LOCALLY_INFEASIBLE", "INFEASIBLE_OR_UNBOUNDED", "INF_OR_UNBD"])

function inspect_summary(summary::DataFrame, label::String)
    require_columns(summary, [:t_idx, :status], label)
    length(unique(summary.t_idx)) == nrow(summary) ||
        error("Repeated timestep indices in $label")
    statuses = String.(summary.status)
    failed = [i for i in eachindex(statuses) if !(statuses[i] in SUCCESS_STATUSES)]
    infeasible = [i for i in failed if statuses[i] in INFEASIBLE_STATUSES]
    other = [i for i in failed if !(statuses[i] in INFEASIBLE_STATUSES)]
    label_status = isempty(failed) ? "FEASIBLE" :
                   isempty(other) ? "INFEASIBLE" : "SOLVER_ISSUE"
    return (
        status=label_status,
        n_failed=length(failed),
        n_infeasible=length(infeasible),
        failed_minutes=join(string.(Int.(summary.minute[failed])), ";"),
        failed_statuses=join(sort(unique(statuses[failed])), ";")
    )
end

# Total daily loss includes BOTH legacy fixed-PF clipping and controlled smart-PV curtailment.
# Daily Gini and Wmax are averages over that model's active smart-curtailment intervals only.
function daily_metrics(smart::DataFrame, old_loss_EUR::Float64, summary::DataFrame,
                       groups; curt_tol::Float64)
    require_columns(smart,
        [:t_idx, :minute, :node, :alpha, :export_available_kW,
         :curtailed_export_kWh, :profit_loss_curtailment_EUR],
        "smart-PV results")
    inspect_summary(summary, "model summary").n_failed == 0 ||
        error("daily_metrics called with failed optimization timesteps")
    Set(Int.(smart.t_idx)) == Set(Int.(summary.t_idx)) ||
        error("Smart-result and summary time grids do not match")

    gs, ws = Float64[], Float64[]
    for t in sort(unique(Int.(smart.t_idx)))
        local d = smart[smart.t_idx .== t, :]
        local curtailed = checked_sum(d, :curtailed_export_kWh, "smart timestep $t")
        if curtailed > curt_tol
            local exporters = d.export_available_kW .> 0.0
            local alpha = finite_values(d[exporters, :alpha])
            isempty(alpha) && error("Active curtailment with no exporting smart households at t=$t")
            push!(gs, gini(alpha))
            push!(ws, max_group_wasserstein(d, groups))
        end
    end

    smart_loss = checked_sum(smart, :profit_loss_curtailment_EUR, "smart daily results")
    return (
        total_profit_loss_EUR = old_loss_EUR + smart_loss,
        smart_profit_loss_EUR = smart_loss,
        old_profit_loss_EUR = old_loss_EUR,
        average_gini = isempty(gs) ? 0.0 : mean(gs),
        average_Wmax = isempty(ws) ? 0.0 : mean(ws),
        n_active = length(gs)
    )
end

function result_paths(c::Config)
    u = model_results_dir(c, "Utilitarian")
    e = model_results_dir(c, "Equality")
    s, k = c.season, c.kblock
    return (
        util_smart = joinpath(u, @sprintf("utilitarian_smart_pv_%s_%dmin.csv", s, k)),
        util_old = joinpath(u, @sprintf("utilitarian_old_pv_%s_%dmin.csv", s, k)),
        util_summary = joinpath(u, @sprintf("utilitarian_summary_%s_%dmin.csv", s, k)),
        equality_smart = joinpath(e, @sprintf("equality_smart_pv_%s_%dmin.csv", s, k)),
        equality_summary = joinpath(e, @sprintf("equality_summary_%s_%dmin.csv", s, k))
    )
end

function read_required(path::String)
    isfile(path) || error("Missing required results: $path")
    return CSV.read(path, DataFrame)
end

function scenario_config(b::Config, share::Real, pf::Real, seed::Int)
    return Config(
        season=b.season,
        kblock=b.kblock,
        p_house_smart=Float64(share),
        pf_old_surplus=Float64(pf),

        epsilon=b.epsilon,
        n_groups=b.n_groups,
        alpha_max=b.alpha_max,
        pf_min=b.pf_min,
        pv_generation_tol_kW=b.pv_generation_tol_kW,
        active_curtailment_tol_kWh=b.active_curtailment_tol_kWh,
        Sbase=b.Sbase,
        V0=b.V0,
        Vmin=b.Vmin,
        Vmax=b.Vmax,
        wasserstein_tol=b.wasserstein_tol,
        wasserstein_max_iter=b.wasserstein_max_iter,
        realization_seed=seed
    )
end


function display_number(x; digits=2)
    ismissing(x) ? "—" : @sprintf("%.*f", digits, x)
end

function print_tables(df::DataFrame, groups::Int)
    println("\n", "="^104)
    println("FEASIBILITY — failed 5-min intervals (U = utilitarian; E = equality)")
    println("="^104)
    @printf("%7s %7s %-13s %6s %-13s %6s %8s\n",
            "Smart%", "Old PF", "Utilitarian", "Fail U", "Equality", "Fail E", "Infeas.")
    println("-"^104)
    for r in eachrow(df)
        @printf("%7.0f %7.2f %-13s %6d %-13s %6d %8s\n",
                100*r.smart_share, r.old_pf, r.util_status, r.failed_util,
                r.eq_status, r.failed_eq,
                (r.infeasible_util > 0 || r.infeasible_eq > 0) ? "YES" : "NO")
    end
    println("\n", "="^104)
    println("TOTAL DAILY PROFIT LOSS [EUR] — includes legacy fixed-PF clipping")
    println("="^104)
    @printf("%7s %7s %17s %17s %14s %11s\n",
            "Smart%", "Old PF", "Utilitarian", "Egalitarian", "Extra EUR", "Extra %")
    println("-"^104)
    for r in eachrow(df)
        @printf("%7.0f %7.2f %17s %17s %14s %11s\n",
                100*r.smart_share, r.old_pf,
                display_number(r.util_loss_EUR), display_number(r.eq_loss_EUR),
                display_number(r.extra_loss_EUR), display_number(r.extra_loss_pct; digits=1))
    end
    println("\n", "="^104)
    @printf("FAIRNESS — mean across active smart-curtailment intervals (%d groups)\n", groups)
    println("="^104)
    @printf("%7s %7s %11s %11s %11s %11s %9s %9s\n",
            "Smart%", "Old PF", "Gini U", "Gini E", "Wmax U", "Wmax E", "Active U", "Active E")
    println("-"^104)
    for r in eachrow(df)
        @printf("%7.0f %7.2f %11s %11s %11s %11s %9s %9s\n",
                100*r.smart_share, r.old_pf,
                display_number(r.gini_util; digits=3), display_number(r.gini_eq; digits=3),
                display_number(r.Wmax_util; digits=3), display_number(r.Wmax_eq; digits=3),
                ismissing(r.active_util) ? "—" : string(r.active_util),
                ismissing(r.active_eq) ? "—" : string(r.active_eq))
    end
    println("\n— = not defined because that model had at least one failed timestep.")
    println("CSV also contains failed timestep indices (minutes) and solver statuses.")
end


# Archived realizations of smart-inverter placement and tariff allocation.
const MC_SEEDS = collect(1234:1253)  # 20 realizations

function seed_summary(df::DataFrame, nseeds::Int)
    out = DataFrame()
    metrics = [:util_loss_EUR, :eq_loss_EUR, :extra_loss_EUR,
               :extra_loss_pct, :gini_util, :gini_eq,
               :Wmax_util, :Wmax_eq,
               :legacy_loss_EUR, :smart_loss_util_EUR,
               :smart_loss_eq_EUR]
    for d in groupby(df, [:smart_share, :old_pf])
        r = Dict{Symbol,Any}(
            :smart_share => first(d.smart_share),
            :old_pf => first(d.old_pf),
            :n_seeds => nrow(d),
            :n_feasible_util => count(==("FEASIBLE"), d.util_status),
            :n_feasible_eq => count(==("FEASIBLE"), d.eq_status),
            :n_feasible_both => count(i -> d.util_status[i] == "FEASIBLE" &&
                                           d.eq_status[i] == "FEASIBLE", 1:nrow(d)),
            :infeasible_util_mean => mean(Float64.(d.infeasible_util)),
            :infeasible_eq_mean => mean(Float64.(d.infeasible_eq)),
            :infeasible_intervals_mean => mean(max.(Float64.(d.infeasible_util),
                                                     Float64.(d.infeasible_eq)))
        )
        r[:feasibility_rate] = r[:n_feasible_both] / nrow(d)
        for metric in metrics
            vals = finite_values(d[!, metric])
            r[Symbol(metric, "_mean")] = isempty(vals) ? missing : mean(vals)
            r[Symbol(metric, "_std")] = isempty(vals) ? missing :
                (length(vals) == 1 ? 0.0 : std(vals))
            r[Symbol(metric, "_n")] = length(vals)
        end
        push!(out, r; cols=:union)
    end
    sort!(out, [:smart_share, :old_pf])
    return out
end

function print_mc_table(out::DataFrame)
    println("\nJOINT MONTE CARLO: DAILY MEANS ± SD")
    @printf("%7s %6s %8s %17s %16s %16s\n",
            "Smart%", "OldPF", "Feas.", "Extra loss EUR", "Gini util", "Wmax util")
    for r in eachrow(out)
        format_pair(m, sd; digits=2) =
            ismissing(m) ? "—" :
            string(round(m; digits=digits), " ± ", round(sd; digits=digits))
        @printf("%7.0f %6.2f %5d/%-2d %17s %16s %16s\n",
                100 * r.smart_share, r.old_pf, r.n_feasible_both, r.n_seeds,
                format_pair(r.extra_loss_EUR_mean, r.extra_loss_EUR_std),
                format_pair(r.gini_util_mean, r.gini_util_std; digits=3),
                format_pair(r.Wmax_util_mean, r.Wmax_util_std; digits=3))
    end
end

function run_sensitivity(base::Config=Config();
                         smart_shares=SMART_SHARES,
                         old_pfs=OLD_PFS,
                         mc_seeds=MC_SEEDS)
    shares, pfs = Float64.(smart_shares), Float64.(old_pfs)
    seeds = Int.(collect(mc_seeds))
    isempty(shares) && error("smart_shares cannot be empty")
    isempty(pfs) && error("old_pfs cannot be empty")
    isempty(seeds) && error("mc_seeds cannot be empty")
    length(unique(seeds)) == length(seeds) || error("Repeated Monte Carlo seeds")
    all(s -> 0.0 <= s <= 1.0, shares) || error("Invalid smart share")
    all(p -> 0.0 < p <= 1.0, pfs) || error("Invalid old power factor")
    groups = vulnerability_groups(base.n_groups)

    MFloat = Union{Missing,Float64}
    MInt = Union{Missing,Int}
    output = DataFrame(
        smart_share=Float64[], old_pf=Float64[], mc_seed=Int[],
        util_status=String[], eq_status=String[],
        failed_util=Int[], failed_eq=Int[],
        infeasible_util=Int[], infeasible_eq=Int[],
        failed_minutes_util=String[], failed_minutes_eq=String[],
        failed_statuses_util=String[], failed_statuses_eq=String[],
        util_loss_EUR=MFloat[], eq_loss_EUR=MFloat[],
        extra_loss_EUR=MFloat[], extra_loss_pct=MFloat[],
        gini_util=MFloat[], gini_eq=MFloat[],
        Wmax_util=MFloat[], Wmax_eq=MFloat[],
        active_util=MInt[], active_eq=MInt[],
        legacy_loss_EUR=MFloat[], smart_loss_util_EUR=MFloat[],
        smart_loss_eq_EUR=MFloat[]
    )

    outdir = joinpath(P2PConfig.OUTPUT_ROOT, "Appendix", "Sensitivity")
    mkpath(outdir)
    prefix = @sprintf("technical_sensitivity_jointMC_%s_%dmin_%dg",
                      base.season, base.kblock, base.n_groups)
    detail_path = joinpath(outdir, prefix * "_by_seed.csv")
    mean_path = joinpath(outdir, prefix * "_summary.csv")

    # Check every required input before launching the batch.
    missing_paths = String[]
    for seed in seeds, share in shares, pf in pfs
        c = scenario_config(base, share, pf, seed)
        for path in (baseline_path(c), smart_pv_path(c), old_pv_path(c), smart_tariff_path(c), old_tariff_path(c))
            isfile(path) || push!(missing_paths, path)
        end
    end
    isempty(missing_paths) || error("Missing $(length(missing_paths)) archived inputs; first: $(first(missing_paths))")

    for (iteration, seed) in enumerate(seeds)
        for share in shares, pf in pfs
            
            local c = scenario_config(base, share, pf, seed)
                    
            @printf("\n=== MC %d/%d seed %d | smart %.0f%% | PF %.2f ===\n",
                    iteration, length(seeds), seed, 100 * share, pf)
                    
            Utilitarian.run(c)
            Equality.run(c)
            local p = result_paths(c)
            local us = read_required(p.util_smart)
            local uo = read_required(p.util_old)
            local es = read_required(p.equality_smart)
            local su = read_required(p.util_summary)
            local se = read_required(p.equality_summary)
            local ucheck = inspect_summary(su, "Utilitarian summary")
            local echeck = inspect_summary(se, "Equality summary")
            Set(Int.(su.t_idx)) == Set(Int.(se.t_idx)) ||
                error("Utilitarian and Equality time grids differ")
            local old_loss = checked_sum(uo, :profit_loss_curtailment_EUR, "old-PV results")
            local u = ucheck.n_failed == 0 ?
                daily_metrics(us, old_loss, su, groups;
                    curt_tol=c.active_curtailment_tol_kWh) : nothing
            local e = echeck.n_failed == 0 ?
                daily_metrics(es, old_loss, se, groups;
                    curt_tol=c.active_curtailment_tol_kWh) : nothing
            local uloss = isnothing(u) ? missing : u.total_profit_loss_EUR
            local eloss = isnothing(e) ? missing : e.total_profit_loss_EUR
            local difference = (ismissing(uloss) || ismissing(eloss)) ?
                missing : eloss - uloss
            local percentage = (ismissing(difference) || ismissing(uloss) ||
                abs(uloss) <= METRIC_TOL) ? missing : 100.0 * difference / uloss
            push!(output, (
                share, pf, seed,
                ucheck.status, echeck.status,
                ucheck.n_failed, echeck.n_failed,
                ucheck.n_infeasible, echeck.n_infeasible,
                ucheck.failed_minutes, echeck.failed_minutes,
                ucheck.failed_statuses, echeck.failed_statuses,
                uloss, eloss, difference, percentage,
                isnothing(u) ? missing : u.average_gini,
                isnothing(e) ? missing : e.average_gini,
                isnothing(u) ? missing : u.average_Wmax,
                isnothing(e) ? missing : e.average_Wmax,
                isnothing(u) ? missing : u.n_active,
                isnothing(e) ? missing : e.n_active,
                old_loss,
                isnothing(u) ? missing : u.smart_profit_loss_EUR,
                isnothing(e) ? missing : e.smart_profit_loss_EUR
            ))
            # Checkpoint after each seed, so interruption does not lose results.
            CSV.write(detail_path, output)

        end
    end

    sort!(output, [:smart_share, :old_pf, :mc_seed])
    CSV.write(detail_path, output)
    summary = seed_summary(output, length(seeds))
    CSV.write(mean_path, summary)
    print_mc_table(summary)
    println("\nSeed-level results: ", detail_path)
    println("Mean/SD results:    ", mean_path)
    println("Note: missing economic/fairness values are excluded, not treated as zero.")
    return (by_seed=output, summary=summary)
end

end # module Sensitivity
