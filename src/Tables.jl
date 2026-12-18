
using CSV, DataFrames, Statistics, Printf

include(joinpath(@__DIR__, "Config.jl"))
using .P2PConfig: Config, evaluation_dir, model_results_dir,
                  vulnerability_groups, VULN_GROUP_COUNTS, EPSILONS, GROUP_COUNTS

const BASE = Config()

all(in(VULN_GROUP_COUNTS), GROUP_COUNTS) ||
    error("Config.jl must define vulnerability_groups for the requested group counts.")

function cfg(ε)
    b = BASE
    return Config(
        season=b.season, kblock=b.kblock,
        p_house_smart=b.p_house_smart, pf_old_surplus=b.pf_old_surplus,
        epsilon=Float64(ε), n_groups=b.n_groups,
        alpha_max=b.alpha_max, pf_min=b.pf_min,
        pv_generation_tol_kW=b.pv_generation_tol_kW,
        active_curtailment_tol_kWh=b.active_curtailment_tol_kWh,
        Sbase=b.Sbase, V0=b.V0, Vmin=b.Vmin, Vmax=b.Vmax,
        wasserstein_tol=b.wasserstein_tol,
        wasserstein_max_iter=b.wasserstein_max_iter)
end

function comparison(c::Config)
    tag = @sprintf("eps%.3f", c.epsilon)
    path = joinpath(evaluation_dir(c),
        @sprintf("model_comparison_5min_%s_%s.csv", c.season, tag))
    isfile(path) || error("Missing comparison file: $path")
    return CSV.read(path, DataFrame)
end

function smart_results(c::Config, model::String; n_groups::Union{Nothing,Int}=nothing)
    folder = model_results_dir(c, model)
    filename = if model == "Utilitarian"
        @sprintf("utilitarian_smart_pv_%s_%dmin.csv", c.season, c.kblock)
    elseif model == "Individual"
        @sprintf("individual_smart_pv_%s_%dmin.csv", c.season, c.kblock)
    elseif model == "Mean"
        @sprintf("mean_smart_pv_%s_%dmin_%dg.csv", c.season, c.kblock, n_groups)
    elseif model == "Wasserstein"
        @sprintf("wasserstein_smart_pv_%s_%dmin_%dg.csv", c.season, c.kblock, n_groups)
    else
        error("Unsupported model: $model")
    end
    path = joinpath(folder, filename)
    isfile(path) || error("Missing smart-PV results: $path")
    return CSV.read(path, DataFrame)
end

function printtable(title::String, df::DataFrame)
    println("\n", repeat("=", 100))
    println(title)
    println(repeat("=", 100))
    show(stdout, MIME("text/plain"), df; allrows=true, allcols=true)
    println()
end

# Exact empirical W1 in one dimension, with equal weight per household.
# Handles different group sizes without interpolation or histogram binning.
function empirical_w1(a::Vector{Float64}, b::Vector{Float64})
    isempty(a) && error("Empty group in Wasserstein calculation")
    isempty(b) && error("Empty group in Wasserstein calculation")
    sort!(a)
    sort!(b)
    na, nb = length(a), length(b)
    i, j = 1, 1
    prev = 0.0
    result = 0.0
    while i <= na && j <= nb
        next = min(i / na, j / nb)
        result += (next - prev) * abs(a[i] - b[j])
        prev = next
        if i <= na && i / na <= next + 1e-12
            i += 1
        end
        if j <= nb && j / nb <= next + 1e-12
            j += 1
        end
    end
    return result
end

# Evaluate Gini and maximum inter-group W1 on ACTIVE EXPORTERS ONLY.
# An exporting household with alpha=0.0 is included; a non-exporter's alpha
# is undefined and must not enter the calculation (whether saved as NaN or missing).
# Daily averages are calculated only over timesteps with active smart curtailment.
function fairness_stats(smart::DataFrame, groups)
    required = [:t_idx, :node, :alpha, :export_available_kW,
                :curtailed_export_kWh]
    all(in(propertynames(smart)), required) ||
        error("Smart-PV CSV missing one of: $(required)")

    group_of_node = Dict{Int,Int}()
    for (g, nodes) in enumerate(groups), node in nodes
        n = Int(node)
        haskey(group_of_node, n) && error("Node $n appears in multiple groups")
        group_of_node[n] = g
    end

    ginivals = Float64[]
    wmaxvals = Float64[]
    for block in groupby(smart, :t_idx)
        t = first(block.t_idx)
        curtailed_values = block.curtailed_export_kWh
        any(ismissing, curtailed_values) &&
            error("Missing curtailed_export_kWh at t_idx=$t")
        curtailed = sum(Float64.(curtailed_values))
        isfinite(curtailed) || error("Invalid curtailment at t_idx=$t")
        curtailed > BASE.active_curtailment_tol_kWh || continue

        # Do NOT filter on alpha>0: exporters with zero curtailment are valid.
        any(ismissing, block.export_available_kW) &&
            error("Missing export_available_kW at t_idx=$t")
        exporters = block[block.export_available_kW .> 0.0, :]
        isempty(exporters) &&
            error("Positive smart curtailment but no exporters at t_idx=$t")

        # Strict validation: an exporter must have a finite, defined alpha.
        any(ismissing, exporters.alpha) &&
            error("Undefined alpha for an exporter at t_idx=$t")
        alpha = Float64.(exporters.alpha)
        all(isfinite, alpha) ||
            error("Nonfinite alpha for an exporter at t_idx=$t")
        
        
        tol = 1e-6

        all(a -> -tol <= a <= BASE.alpha_max + tol, alpha) ||
            error("Out-of-bounds alpha for an exporter at t_idx=$t")

        alpha = clamp.(alpha, 0.0, BASE.alpha_max)


        n = length(alpha)
        total = sum(alpha)
        sorted_alpha = sort(alpha)
        gini = total <= 1e-12 ? 0.0 :
            sum((2*i - n - 1) * x for (i, x) in enumerate(sorted_alpha)) / (n * total)
        push!(ginivals, gini)

        vals = [Float64[] for _ in groups]
        for row in eachrow(exporters)
            g = get(group_of_node, Int(row.node), 0)
            g == 0 && error("Exporting node $(row.node) not in group partition")
            push!(vals[g], Float64(row.alpha))
        end

        # Empty groups have no distribution at this timestep: exclude them.
        # With fewer than two active groups, there is no inter-group disparity.
        active = findall(x -> !isempty(x), vals)
        maxdist = 0.0
        for i in 1:(length(active)-1)
            for j in (i+1):length(active)
                maxdist = max(maxdist,
                    empirical_w1(copy(vals[active[i]]), copy(vals[active[j]])))
            end
        end
        push!(wmaxvals, maxdist)
    end
    isempty(ginivals) && error("No active smart-curtailment intervals")
    return mean(ginivals), mean(wmaxvals)
end

# Solved intervals only; zero-duration copied/skipped intervals are excluded.
function stats_positive(values)
    x = Float64[v for v in skipmissing(values) if isfinite(v) && v > 0]
    isempty(x) && error("No positive values available for statistics")
    return (minimum(x), maximum(x), mean(x))
end

# -----------------------------------------------------------------------------
# TABLE 1 — DAILY PROFIT LOSS
# -----------------------------------------------------------------------------
d0 = comparison(cfg(first(EPSILONS)))
table1 = DataFrame(
    model = ["Utilitarian", "Equality"],
    daily_profit_loss_EUR = [
        sum(d0[d0.model .== m, :smart_profit_loss_EUR])
        for m in ["Utilitarian", "Equality"]
    ]
)
printtable("TABLE 1 — DAILY PROFIT LOSS: UTILITARIAN VS EQUALITY", table1)

# -----------------------------------------------------------------------------
# TABLE 2 — GINI AND WMAX, ALL MODELS, EPSILONS, AND GROUP COUNTS
# Individual is evaluated under each of the four group partitions.
# -----------------------------------------------------------------------------
table2 = DataFrame(metric=String[], model=String[], n_groups=Int[])
for ε in EPSILONS
    table2[!, Symbol(@sprintf("eps_%.3f", ε))] = Float64[]
end

model_specs = [("Individual", 0)]
append!(model_specs, [("Mean", ng) for ng in GROUP_COUNTS])
append!(model_specs, [("Wasserstein", ng) for ng in GROUP_COUNTS])

# Utilitarian is epsilon-independent. Its Gini is common to all partitions,
# whereas Wmax is evaluated separately for each group count.
util_smart = smart_results(cfg(first(EPSILONS)), "Utilitarian")
util_gini, _ = fairness_stats(util_smart, vulnerability_groups(first(GROUP_COUNTS)))
push!(table2, ("Gini", "Utilitarian", 0, fill(util_gini, length(EPSILONS))...))
for ng in GROUP_COUNTS
    _, util_wmax = fairness_stats(util_smart, vulnerability_groups(ng))
    push!(table2, ("Wmax", "Utilitarian", ng, fill(util_wmax, length(EPSILONS))...))
end

# For Individual, Gini does not depend on the group partition, but Wmax does.
for metric in ("Gini", "Wmax")
    for (model, ng) in model_specs
        partitions = model == "Individual" && metric == "Wmax" ? GROUP_COUNTS : [ng]
        for group_count in partitions
            values = Float64[]
            for ε in EPSILONS
                c = cfg(ε)
                smart = smart_results(c, model;
                    n_groups=model == "Individual" ? nothing : ng)
                groups = vulnerability_groups(group_count == 0 ? 2 : group_count)
                println("Checking model=$model, epsilon=$ε, groups=$group_count")
                gini, wmax = fairness_stats(smart, groups)
                push!(values, metric == "Gini" ? gini : wmax)
            end
            push!(table2, (metric, model, group_count, values...))
        end
    end
end
printtable("TABLE 2 — GINI AND WMAX BY EPSILON AND GROUP COUNT", table2)

# -----------------------------------------------------------------------------
# TABLE 3 — COMPUTATION TIME (SECONDS)
# One row per epsilon for each epsilon-dependent model.
# -----------------------------------------------------------------------------
table3 = DataFrame(model=String[], n_groups=Union{Missing,Int}[],
    epsilon=Union{Missing,Float64}[], minimum_s=Float64[],
    maximum_s=Float64[], average_s=Float64[])

for model in ("Utilitarian", "Equality")
    local mn, mx, av = stats_positive(d0[d0.model .== model, :solver_time_s])
    push!(table3, (model, missing, missing, mn, mx, av))
end

for ε in EPSILONS
    d = comparison(cfg(ε))
    for (model, ng) in model_specs
        name = model == "Individual" ? "Individual" :
            model == "Mean" ? "Mean_$(ng)g" : "Wass_$(ng)g"
        local mn, mx, av = stats_positive(d[d.model .== name, :solver_time_s])
        push!(table3, (model, ng == 0 ? missing : ng, ε, mn, mx, av))
    end
end

println("\nWasserstein alternating heuristic settings:")
@printf("  Maximum iterations: %d\n", BASE.wasserstein_max_iter)
@printf("  Convergence tolerance: %.3e\n", BASE.wasserstein_tol)
printtable("TABLE 3 — SOLVER TIME: MINIMUM, MAXIMUM, AVERAGE (SECONDS)", table3)

# -----------------------------------------------------------------------------
# TABLE 4 — WASSERSTEIN ALTERNATING ITERATIONS
# Read the iteration counts from the model-comparison CSV.
# -----------------------------------------------------------------------------
table4 = DataFrame(n_groups=Int[], epsilon=Float64[],
    minimum_iterations=Float64[], maximum_iterations=Float64[],
    average_iterations=Float64[])

for ng in GROUP_COUNTS, ε in EPSILONS
    d = comparison(cfg(ε))
    :iterations in propertynames(d) ||
        error("Comparison CSV lacks :iterations; regenerate it with the updated Evaluation.jl")
    x = d[d.model .== "Wass_$(ng)g", :]
    local mn, mx, av = stats_positive(x.iterations)
    push!(table4, (ng, ε, mn, mx, av))
end
printtable("TABLE 4 — WASSERSTEIN ITERATIONS: MINIMUM, MAXIMUM, AVERAGE", table4)
# Save the numerical tables.
table_dir = joinpath(P2PConfig.OUTPUT_ROOT, "Main", "Tables")
mkpath(table_dir)
for (i, t) in enumerate((table1, table2, table3, table4))
    CSV.write(joinpath(table_dir, "table_$(i).csv"), t)
end
