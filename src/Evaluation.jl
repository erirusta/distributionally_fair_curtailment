
module Evaluation

using CSV, DataFrames, Statistics, Printf

using ..P2PConfig
using ..P2PConfig: Config, delta_t, model_results_dir, evaluation_dir,
                   vulnerability_groups, VULN_GROUP_COUNTS

export run

###############################################################################
# HELPERS
###############################################################################

function require_columns(df::DataFrame, cols::Vector{Symbol}, name::String)
    for c in cols
        c in propertynames(df) ||
            error("Missing column $c in $name. Found: $(names(df))")
    end
end

function gini(x::AbstractVector{<:Real}; tol::Float64=1e-12)
    vals = max.(Float64.(x), 0.0)
    n = length(vals)
    n <= 1 && return 0.0
    sum(vals) <= tol && return 0.0

    sort!(vals)
    weighted_sum = sum(i * vals[i] for i in eachindex(vals))
    return (2.0 * weighted_sum) / (n * sum(vals)) - (n + 1.0) / n
end

function finite_values(x)
    vals = Float64.(collect(skipmissing(x)))
    return vals[isfinite.(vals)]
end

# A curtailment ratio is defined only for households with positive available
# export. A genuine alpha = 0.0 for an exporter must be retained. Undefined
# alpha for a non-exporter (NaN/missing) must not enter fairness statistics.
# Conversely, an invalid alpha for an exporter is an error, not a value to skip.
function exporter_alphas(df::DataFrame; context::AbstractString="smart-PV results")
    require_columns(df, [:export_available_kW, :alpha], String(context))
    exporters = df[df.export_available_kW .> 0.0, :]
    raw = exporters[!, :alpha]
    any(ismissing, raw) &&
        error("Missing alpha for an active exporter in $context")
    alpha = Float64.(raw)
    all(isfinite, alpha) ||
        error("Non-finite alpha for an active exporter in $context")
    return alpha
end

function stats_active(df::DataFrame, col::Symbol, active_col::Symbol)
    d = df[Bool.(df[!, active_col]), :]
    vals = finite_values(d[!, col])
    isempty(vals) && return (0.0, 0.0, 0.0)
    return (mean(vals), minimum(vals), maximum(vals))
end

function read_required(path::String, name::String)
    isfile(path) || error("Required $name file not found: $path")
    return CSV.read(path, DataFrame)
end

###############################################################################
# PATHS
###############################################################################

function result_paths(config::Config)
    season = config.season
    k = config.kblock

    util_dir = model_results_dir(config, "Utilitarian")
    ind_dir  = model_results_dir(config, "Individual")
    eq_dir   = model_results_dir(config, "Equality")

    return (
        util_smart = joinpath(util_dir,
            @sprintf("utilitarian_smart_pv_%s_%dmin.csv", season, k)),
        util_old = joinpath(util_dir,
            @sprintf("utilitarian_old_pv_%s_%dmin.csv", season, k)),
        util_summary = joinpath(util_dir,
            @sprintf("utilitarian_summary_%s_%dmin.csv", season, k)),
        individual_smart = joinpath(ind_dir,
            @sprintf("individual_smart_pv_%s_%dmin.csv", season, k)),
        individual_summary = joinpath(ind_dir,
            @sprintf("individual_summary_%s_%dmin.csv", season, k)),
        equality_smart = joinpath(eq_dir,
            @sprintf("equality_smart_pv_%s_%dmin.csv", season, k)),
        equality_summary = joinpath(eq_dir,
            @sprintf("equality_summary_%s_%dmin.csv", season, k))
    )
end

function wasserstein_result_paths(config::Config, n_groups::Int)
    season = config.season
    k = config.kblock
    wass_dir = model_results_dir(config, "Wasserstein")

    return (
        smart = joinpath(wass_dir,
            @sprintf("wasserstein_smart_pv_%s_%dmin_%dg.csv",
                     season, k, n_groups)),
        summary = joinpath(wass_dir,
            @sprintf("wasserstein_summary_%s_%dmin_%dg.csv",
                     season, k, n_groups))
    )
end

function mean_result_paths(config::Config, n_groups::Int)
    season = config.season
    k = config.kblock
    mean_dir = model_results_dir(config, "Mean")
    return (
        smart = joinpath(mean_dir, @sprintf("mean_smart_pv_%s_%dmin_%dg.csv", season, k, n_groups)),
        summary = joinpath(mean_dir, @sprintf("mean_summary_%s_%dmin_%dg.csv", season, k, n_groups))
    )
end


###############################################################################
# COMMON RESULTS
###############################################################################

function common_results(util_smart::DataFrame, util_old::DataFrame, Δt::Float64)
    require_columns(
        util_smart,
        [:t_idx, :minute, :gross_available_kW],
        "utilitarian smart-PV results"
    )
    require_columns(
        util_old,
        [:t_idx, :minute, :available_kW, :curtailed_kWh],
        "utilitarian old-PV results"
    )

    # Physical PV production potential and legacy fixed-PF curtailment are
    # common to every smart-inverter allocation model.
    smart_by_t = combine(
        groupby(util_smart, [:t_idx, :minute]),
        :gross_available_kW => (x -> sum(Float64.(x))) => :smart_PV_production_potential_kW
    )

    old_by_t = combine(
        groupby(util_old, [:t_idx, :minute]),
        :available_kW => (x -> sum(Float64.(x))) => :old_PV_production_potential_kW,
        :curtailed_kWh => (x -> sum(Float64.(x))) => :old_curtailment_kWh
    )

    d = innerjoin(smart_by_t, old_by_t, on=[:t_idx, :minute])
    sort!(d, :t_idx)

    d.total_PV_production_potential_kW =
        d.smart_PV_production_potential_kW .+ d.old_PV_production_potential_kW
    # Keep only the common paper quantities requested.
    common_5min = select(
        d,
        :t_idx, :minute,
        :total_PV_production_potential_kW,
        :old_curtailment_kWh
    )

    common_daily = DataFrame(
        total_PV_production_potential_kWh =
            [sum(common_5min.total_PV_production_potential_kW) * Δt],
        average_PV_production_potential_kW =
            [mean(common_5min.total_PV_production_potential_kW)],
        old_curtailment_kWh =
            [sum(common_5min.old_curtailment_kWh)]
    )

    return common_5min, common_daily
end

###############################################################################
# MODEL COMPARISON
###############################################################################

# Exact 1-Wasserstein distance between equally weighted empirical samples.
# Works for groups with different numbers of current exporters.
# In one dimension, W1 is the integral of the absolute difference of quantiles.
function empirical_w1(x::Vector{Float64}, y::Vector{Float64})
    isempty(x) && error("W1 requires a nonempty first group.")
    isempty(y) && error("W1 requires a nonempty second group.")

    a = sort(x)
    b = sort(y)
    na, nb = length(a), length(b)
    i, j = 1, 1
    left = 0.0
    distance = 0.0

    while i <= na && j <= nb
        right = min(i / na, j / nb)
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

# Maximum pairwise W1 between the empirical curtailment-ratio distributions
# of the currently exporting households in the defined vulnerability groups.
function max_group_wasserstein(df::DataFrame, groups; metric_tol::Float64)
    require_columns(df, [:node, :alpha, :export_available_kW], "smart-PV results")

    exporters = df.export_available_kW .> 0.0
    group_alpha = Vector{Float64}[]
    for group in groups
        mask = exporters .& in.(Int.(df.node), Ref(group))
        vals = exporter_alphas(df[mask, :]; context="Wasserstein group")
        isempty(vals) || push!(group_alpha, vals)
    end

    length(group_alpha) <= 1 && return 0.0
    all(v -> maximum(abs.(v)) <= metric_tol, group_alpha) && return 0.0

    wmax = 0.0
    for g in 1:(length(group_alpha) - 1)
        for gp in (g + 1):length(group_alpha)
            wmax = max(wmax, empirical_w1(group_alpha[g], group_alpha[gp]))
        end
    end
    return wmax
end

function model_totals_by_time(df::DataFrame, summary::DataFrame, model::String;
                              groups, metric_tol::Float64)
    require_columns(
        df,
        [:t_idx, :minute, :node, :alpha, :export_available_kW,
         :curtailed_export_kWh, :profit_loss_curtailment_EUR],
        "$model smart-PV results"
    )
    require_columns(
        summary,
        [:t_idx, :minute, :solver_time_s],
        "$model summary"
    )

    solver_time_by_t = Dict(
        Int(row.t_idx) => Float64(row.solver_time_s)
        for row in eachrow(summary)
    )

    # Alternating iterations are defined only for Wasserstein models.
    is_wasserstein = startswith(model, "Wass_")
    if is_wasserstein
        require_columns(summary, [:iterations], "$model summary")
    end
    iterations_by_t = is_wasserstein ?
        Dict(Int(row.t_idx) => Float64(row.iterations) for row in eachrow(summary)) :
        Dict{Int,Float64}()

    out = DataFrame(
        t_idx = Int[],
        minute = Int[],
        model = String[],
        smart_curtailment_kWh = Float64[],
        smart_profit_loss_EUR = Float64[],
        gini = Float64[],
        Wmax = Float64[],
        solver_time_s = Float64[],
        iterations = Union{Missing,Float64}[]
    )

    for t in sort(unique(Int.(df.t_idx)))
        d = df[df.t_idx .== t, :]
        isempty(d) && continue

        alpha = exporter_alphas(d; context="$model, timestep $t")
        curtailed = sum(finite_values(d.curtailed_export_kWh))
        profit_loss = sum(finite_values(d.profit_loss_curtailment_EUR))

        ga = isempty(alpha) ? NaN : gini(alpha; tol=metric_tol)
        wmax = max_group_wasserstein(d, groups; metric_tol=metric_tol)

        push!(out, (
            t,
            Int(first(d.minute)),
            model,
            curtailed,
            profit_loss,
            ga,
            wmax,
            get(solver_time_by_t, t, NaN),
            is_wasserstein ? get(iterations_by_t, t, NaN) : missing
        ))
    end

    return out
end

function model_comparison(model_dfs, common_5min;
                          curt_tol::Float64, metric_tol::Float64)
    detail = vcat(
        [model_totals_by_time(df, summary, model;
                              groups=groups, metric_tol=metric_tol)
         for (model, df, summary, groups) in model_dfs]...;
        cols=:union
    )
    old_by_t = select(common_5min, :t_idx, :old_curtailment_kWh)
    detail = leftjoin(detail, old_by_t, on=:t_idx)
    detail.community_curtailment_kWh =
        detail.smart_curtailment_kWh .+ detail.old_curtailment_kWh
    sort!(detail, [:t_idx, :model])

    daily = DataFrame(
        model = String[],
        smart_curtailment_kWh = Float64[],
        old_curtailment_kWh = Float64[],
        community_curtailment_kWh = Float64[],
        smart_profit_loss_EUR = Float64[],
        average_gini = Float64[],
        maximum_gini = Float64[],
        average_Wmax = Float64[],
        maximum_Wmax = Float64[],
        average_solver_time_s = Float64[],
        maximum_solver_time_s = Float64[],
        average_iterations = Union{Missing,Float64}[],
        maximum_iterations = Union{Missing,Float64}[]
    )

    for model in sort(unique(detail.model))
        d = detail[detail.model .== model, :]
        active = d.smart_curtailment_kWh .> curt_tol

        gvals = finite_values(d[active, :gini])
        wvals = finite_values(d[active, :Wmax])

        # Solver-time statistics are calculated only over intervals in which
        # this model actually solved an optimization problem. Copied/skipped
        # intervals are stored as 0.0 in the model summaries.
        tvals = finite_values(d.solver_time_s)
        tvals = tvals[tvals .> 0.0]

        # Iteration statistics apply only to Wasserstein and only to intervals
        # actually solved by the alternating algorithm. Copied intervals have 0.
        is_wasserstein = startswith(model, "Wass_")
        ivals = is_wasserstein ? finite_values(d.iterations) : Float64[]
        ivals = ivals[ivals .> 0.0]

        push!(daily, (
            model,
            sum(d.smart_curtailment_kWh),
            sum(d.old_curtailment_kWh),
            sum(d.community_curtailment_kWh),
            sum(d.smart_profit_loss_EUR),
            isempty(gvals) ? 0.0 : mean(gvals),
            isempty(gvals) ? 0.0 : maximum(gvals),
            isempty(wvals) ? 0.0 : mean(wvals),
            isempty(wvals) ? 0.0 : maximum(wvals),
            isempty(tvals) ? 0.0 : mean(tvals),
            isempty(tvals) ? 0.0 : maximum(tvals),
            is_wasserstein ? (isempty(ivals) ? 0.0 : mean(ivals)) : missing,
            is_wasserstein ? (isempty(ivals) ? 0.0 : maximum(ivals)) : missing
        ))
    end

    sort!(daily, :model)
    return detail, daily
end

###############################################################################
# INDIVIDUAL FAIRNESS
###############################################################################

function individual_fairness(individual::DataFrame; curt_tol::Float64, metric_tol::Float64)
    require_columns(
        individual,
        [:t_idx, :minute, :alpha, :export_available_kW,
         :curtailed_export_kWh, :profit_loss_curtailment_EUR],
        "individual smart-PV results"
    )

    out = DataFrame(
        t_idx = Int[],
        minute = Int[],
        total_smart_curtailment_kWh = Float64[],
        total_smart_profit_loss_EUR = Float64[],
        gini_alpha = Float64[],
        gini_profit_loss = Float64[],
        maximum_alpha_difference = Float64[],
        maximum_profit_loss_difference_EUR = Float64[],
        active_smart_curtailment = Bool[]
    )

    for t in sort(unique(Int.(individual.t_idx)))
        d = individual[individual.t_idx .== t, :]
        isempty(d) && continue

        exporter_mask = d.export_available_kW .> 0.0
        alpha = exporter_alphas(d; context="Individual, timestep $t")
        loss = finite_values(d[exporter_mask, :profit_loss_curtailment_EUR])
        curtailed = sum(finite_values(d.curtailed_export_kWh))
        total_loss = sum(finite_values(d.profit_loss_curtailment_EUR))

        if isempty(alpha) || isempty(loss)
            ga = NaN
            gl = NaN
            da = NaN
            dl = NaN
        else
            ga = gini(alpha; tol=metric_tol)
            gl = gini(loss; tol=metric_tol)
            da = maximum(alpha) - minimum(alpha)
            dl = maximum(loss) - minimum(loss)
        end

        push!(out, (
            t,
            Int(first(d.minute)),
            curtailed,
            total_loss,
            ga,
            gl,
            da,
            dl,
            curtailed > curt_tol
        ))
    end

    g_alpha = stats_active(out, :gini_alpha, :active_smart_curtailment)
    g_loss  = stats_active(out, :gini_profit_loss, :active_smart_curtailment)
    d_alpha = stats_active(out, :maximum_alpha_difference, :active_smart_curtailment)
    d_loss  = stats_active(out, :maximum_profit_loss_difference_EUR, :active_smart_curtailment)

    daily = DataFrame(
        statistic = ["average", "minimum", "maximum"],
        gini_alpha = collect(g_alpha),
        gini_profit_loss = collect(g_loss),
        maximum_alpha_difference = collect(d_alpha),
        maximum_profit_loss_difference_EUR = collect(d_loss)
    )
    daily.n_active_curtailment_timesteps .= count(out.active_smart_curtailment)

    return out, daily
end

###############################################################################
# COLLECTIVE / WASSERSTEIN FAIRNESS
###############################################################################

function group_definitions(group_counts::AbstractVector{<:Integer})
    rows = DataFrame(n_groups=Int[], group=String[], node=Int[])

    for ng in group_counts
        groups = vulnerability_groups(ng)
        for (i, group) in enumerate(groups)
            for node in sort(collect(group))
                push!(rows, (ng, "G$(i)", node))
            end
        end
    end

    sort!(rows, [:n_groups, :group, :node])
    return rows
end

function wasserstein_fairness(summary::DataFrame; curt_by_time::DataFrame,
                              curt_tol::Float64)
    require_columns(
        summary,
        [:t_idx, :minute, :W_wasserstein, :iterations, :solver_time_s],
        "Wasserstein summary"
    )

    d = leftjoin(
        select(summary, :t_idx, :minute, :W_wasserstein, :iterations, :solver_time_s),
        select(curt_by_time, :t_idx, :smart_curtailment_kWh),
        on=:t_idx
    )
    rename!(d, :W_wasserstein => :Wmax)

    d.active_smart_curtailment =
        coalesce.(d.smart_curtailment_kWh .> curt_tol, false)

    # Wmax is meaningful for intervals actually solved for collective fairness.
    vals = finite_values(d[d.active_smart_curtailment, :Wmax])
    avg = isempty(vals) ? 0.0 : mean(vals)
    mn  = isempty(vals) ? 0.0 : minimum(vals)
    mx  = isempty(vals) ? 0.0 : maximum(vals)

    active_rows = d[d.active_smart_curtailment, :]
    iter_vals = finite_values(active_rows.iterations)
    iter_vals = iter_vals[iter_vals .> 0.0]
    time_vals = finite_values(active_rows.solver_time_s)
    time_vals = time_vals[time_vals .> 0.0]

    daily = DataFrame(
        statistic = ["average", "minimum", "maximum"],
        Wmax = [avg, mn, mx],
        iterations = [
            isempty(iter_vals) ? 0.0 : mean(iter_vals),
            isempty(iter_vals) ? 0.0 : minimum(iter_vals),
            isempty(iter_vals) ? 0.0 : maximum(iter_vals)
        ],
        solver_time_s = [
            isempty(time_vals) ? 0.0 : mean(time_vals),
            isempty(time_vals) ? 0.0 : minimum(time_vals),
            isempty(time_vals) ? 0.0 : maximum(time_vals)
        ]
    )
    daily.n_active_curtailment_timesteps .= count(d.active_smart_curtailment)

    return d, daily
end

###############################################################################
# MAIN
###############################################################################

function run(config::Config=Config();
             group_counts::AbstractVector{<:Integer}=VULN_GROUP_COUNTS)
    isempty(group_counts) && error("At least one group count is required.")
    selected_groups = unique(Int.(group_counts))
    all(in(VULN_GROUP_COUNTS), selected_groups) ||
        error("Unsupported group counts: $(setdiff(selected_groups, VULN_GROUP_COUNTS))")
    Δt = delta_t(config)
    metric_tol = 1e-12
    curt_tol = config.active_curtailment_tol_kWh

    paths = result_paths(config)
    outdir = evaluation_dir(config)
    mkpath(outdir)

    util_smart = read_required(paths.util_smart, "utilitarian smart-PV")
    util_old = read_required(paths.util_old, "utilitarian old-PV")
    util_summary = read_required(paths.util_summary, "utilitarian summary")
    individual = read_required(paths.individual_smart, "individual smart-PV")
    individual_summary = read_required(paths.individual_summary, "individual summary")
    equality = read_required(paths.equality_smart, "equality smart-PV")
    equality_summary = read_required(paths.equality_summary, "equality summary")

    # Read all Wasserstein group-sensitivity cases.
    wasserstein = Dict{Int,DataFrame}()
    wasserstein_summary = Dict{Int,DataFrame}()
    mean_model = Dict{Int,DataFrame}()
    mean_summary = Dict{Int,DataFrame}()

    for ng in selected_groups
        wp = wasserstein_result_paths(config, ng)
        wasserstein[ng] = read_required(
            wp.smart, "Wasserstein $(ng)-group smart-PV"
        )
        wasserstein_summary[ng] = read_required(
            wp.summary, "Wasserstein $(ng)-group summary"
        )
        mp = mean_result_paths(config, ng)
        mean_model[ng] = read_required(mp.smart, "Mean $(ng)-group smart-PV")
        mean_summary[ng] = read_required(mp.summary, "Mean $(ng)-group summary")
    end

    # 1. Values common to every allocation model.
    common_5min, common_daily = common_results(util_smart, util_old, Δt)

    # 2. Smart-inverter outcomes.
    #
    # The non-collective models use the baseline partition selected in Config
    # for the common cross-model Wasserstein disparity metric. Each collective
    # sensitivity case uses its own group partition.
    baseline_groups = vulnerability_groups(config.n_groups)

    model_inputs = Any[
        ("Utilitarian", util_smart, util_summary, baseline_groups),
        ("Individual", individual, individual_summary, baseline_groups),
        ("Equality", equality, equality_summary, baseline_groups)
    ]

    for ng in selected_groups
        groups_ng = vulnerability_groups(ng)
        push!(model_inputs,
              ("Wass_$(ng)g", wasserstein[ng], wasserstein_summary[ng], groups_ng))
        push!(model_inputs,
              ("Mean_$(ng)g", mean_model[ng], mean_summary[ng], groups_ng))
    end

    model_5min, model_daily = model_comparison(
        model_inputs, common_5min; curt_tol=curt_tol, metric_tol=metric_tol
    )

    # 3. Individual-fairness indicators.
    individual_5min, individual_daily = individual_fairness(
        individual; curt_tol=curt_tol, metric_tol=metric_tol
    )

    # 4. Collective-fairness indicators for every Wasserstein group count,
    #    plus the explicit definitions of all group partitions.
    groups = group_definitions(selected_groups)

    wasserstein_5min = Dict{Int,DataFrame}()
    wasserstein_daily = Dict{Int,DataFrame}()

    for ng in selected_groups
        model_name = "Wass_$(ng)g"
        wass_curt = model_5min[model_5min.model .== model_name, :]

        w5, wd = wasserstein_fairness(
            wasserstein_summary[ng];
            curt_by_time=wass_curt,
            curt_tol=curt_tol
        )

        w5.n_groups .= ng
        wd.n_groups .= ng

        wasserstein_5min[ng] = w5
        wasserstein_daily[ng] = wd
    end

    wasserstein_5min_all = vcat(
        [wasserstein_5min[ng] for ng in selected_groups]...;
        cols=:union
    )
    wasserstein_daily_all = vcat(
        [wasserstein_daily[ng] for ng in selected_groups]...;
        cols=:union
    )

    # Save exactly the evaluation tables used for paper reporting.
    #
    # Individual and Wasserstein depend on epsilon. Include epsilon explicitly
    # in the evaluation filenames. The Wasserstein sensitivity cases are
    # distinguished inside the comparison tables by their group count.
    eps_tag = @sprintf("eps%.3f", config.epsilon)

    common_5min_path = joinpath(outdir,
        @sprintf("common_5min_%s_%s.csv", config.season, eps_tag))
    common_daily_path = joinpath(outdir,
        @sprintf("common_daily_%s_%s.csv", config.season, eps_tag))
    model_5min_path = joinpath(outdir,
        @sprintf("model_comparison_5min_%s_%s.csv", config.season, eps_tag))
    model_daily_path = joinpath(outdir,
        @sprintf("model_comparison_daily_%s_%s.csv", config.season, eps_tag))
    individual_5min_path = joinpath(outdir,
        @sprintf("individual_fairness_5min_%s_%s.csv", config.season, eps_tag))
    individual_daily_path = joinpath(outdir,
        @sprintf("individual_fairness_daily_%s_%s.csv", config.season, eps_tag))
    groups_path = joinpath(outdir,
        @sprintf("wasserstein_group_definitions_%s.csv", eps_tag))
    wasserstein_5min_path = joinpath(outdir,
        @sprintf("wasserstein_fairness_5min_%s_%s.csv", config.season, eps_tag))
    wasserstein_daily_path = joinpath(outdir,
        @sprintf("wasserstein_fairness_daily_%s_%s.csv", config.season, eps_tag))

    CSV.write(common_5min_path, common_5min)
    CSV.write(common_daily_path, common_daily)
    CSV.write(model_5min_path, model_5min)
    CSV.write(model_daily_path, model_daily)
    CSV.write(individual_5min_path, individual_5min)
    CSV.write(individual_daily_path, individual_daily)
    CSV.write(groups_path, groups)
    CSV.write(wasserstein_5min_path, wasserstein_5min_all)
    CSV.write(wasserstein_daily_path, wasserstein_daily_all)

    println("\nEvaluation saved:")
    println("  Common 5-min               -> ", common_5min_path)
    println("  Common daily               -> ", common_daily_path)
    println("  Model comparison 5-min     -> ", model_5min_path)
    println("  Model comparison daily     -> ", model_daily_path)
    println("  Individual fairness 5-min  -> ", individual_5min_path)
    println("  Individual fairness daily  -> ", individual_daily_path)
    println("  Wasserstein groups         -> ", groups_path)
    println("  Wasserstein fairness 5-min -> ", wasserstein_5min_path)
    println("  Wasserstein fairness daily -> ", wasserstein_daily_path)

    return (
        common_5min=common_5min,
        common_daily=common_daily,
        model_5min=model_5min,
        model_daily=model_daily,
        individual_5min=individual_5min,
        individual_daily=individual_daily,
        wasserstein_groups=groups,
        wasserstein_5min=wasserstein_5min_all,
        wasserstein_daily=wasserstein_daily_all
    )
end

end # module Evaluation
