
module Appendix

using CSV, DataFrames, Plots, Colors, Measures, Printf, LaTeXStrings

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
include(joinpath(@__DIR__, "..", "Paths.jl"))
const INPUT_CSV = joinpath(OUTPUT_ROOT, "Appendix", "Sensitivity",
    "technical_sensitivity_jointMC_summer_5min_2g_summary.csv")
const OUTPUT_DIR = joinpath(OUTPUT_ROOT, "Appendix", "Sensitivity", "Figures")

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------
const N_EXPECTED_SEEDS = 20

# Light blue = lower values; dark blue = higher values
const BLUE_PALETTE = cgrad([
    colorant"#eaf5fc",
    colorant"#c6e2f3",
    colorant"#85bfdf",
    colorant"#3b88be",
    colorant"#17538c",
    colorant"#082b59"
])

default(
    fontfamily = "Computer Modern",
    guidefontsize = 13,
    tickfontsize = 13,
    legendfontsize = 13
)

# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------
function load_results(path::AbstractString)

    isfile(path) || error("Cannot find sensitivity CSV: $path")

    df = CSV.read(path, DataFrame)

    required = (
        :smart_share,
        :old_pf,
        :n_seeds,
        :n_feasible_both,
        :infeasible_intervals_mean,
        :extra_loss_EUR_mean,
        :gini_util_mean,
        :Wmax_util_mean
    )

    for col in required
        col in propertynames(df) ||
            error("Missing column '$col' in $path")
    end

    any(ismissing, df.smart_share) &&
        error("Missing smart_share values")

    any(ismissing, df.old_pf) &&
        error("Missing old_pf values")

    key = select(df, :smart_share, :old_pf)

    nrow(unique(key)) == nrow(df) ||
        error("Repeated (smart_share, old_pf) scenarios")

    # Check that all configurations contain 20 joint realizations
    all(df.n_seeds .== N_EXPECTED_SEEDS) ||
        error("Some configurations do not contain exactly $N_EXPECTED_SEEDS joint realizations")

    all((0 .<= df.n_feasible_both) .&
        (df.n_feasible_both .<= df.n_seeds)) ||
        error("Invalid number of feasible realizations")

    # Ensure that the expected Monte Carlo metrics are available
    for col in (
        :infeasible_intervals_mean,
        :extra_loss_EUR_mean,
        :gini_util_mean,
        :Wmax_util_mean
    )
        vals = collect(skipmissing(df[!, col]))

        all(x -> x isa Real && isfinite(x), vals) ||
            error("Invalid values in column '$col'")
    end

    println("\nLoaded Monte Carlo sensitivity results")
    println("Configurations: ", nrow(df))
    println("Joint realizations per configuration: ", N_EXPECTED_SEEDS)
    println("Fully feasible configurations: ",
            count(==(N_EXPECTED_SEEDS), df.n_feasible_both))
    println("Configurations with at least one feasible realization: ",
            count(>(0), df.n_feasible_both))

    return df
end

# ---------------------------------------------------------------------
# Matrix builders
# ---------------------------------------------------------------------

# A valid economic comparison requires that both models were feasible
# for at least one tariff realization.
function scenario_feasible(row)
    return !ismissing(row.n_feasible_both) &&
           row.n_feasible_both > 0
end

# Build a matrix from a Monte Carlo mean column.
# Results already represent averages across joint realizations.
function matrix_for(
    df::DataFrame,
    shares,
    pfs,
    col::Symbol;
    require_feasible::Bool=true
)

    matrix = fill(NaN, length(shares), length(pfs))

    for (i, share) in enumerate(shares), (j, pf) in enumerate(pfs)

        rows = df[
            (df.smart_share .== share) .&
            (df.old_pf .== pf), :
        ]

        isempty(rows) && continue

        row = rows[1, :]

        if require_feasible && !scenario_feasible(row)
            continue
        end

        v = row[col]

        if !ismissing(v) && v isa Real && isfinite(v)
            matrix[i, j] = Float64(v)
        end
    end

    return matrix
end

# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------
function draw_heatmap(
    Z, shares, pfs;
    colorbar_title,
    outfile,
    fmt="%.2f",
    color_limits=nothing,
    color_ticks=nothing,
    colorbar_titlefontsize=13
)

    valid = filter(isfinite, vec(Z))

    isempty(valid) &&
        error("No usable data for $outfile")

    # Color scale based on the observed minimum and maximum
    lo = minimum(valid)
    hi = maximum(valid)

    if isapprox(lo, hi; atol=1e-12, rtol=1e-12)
        delta = max(abs(lo) * 0.01, 0.001)
        lo -= delta
        hi += delta
    end

    # Override automatic limits when specified
    if color_limits !== nothing
        lo, hi = color_limits
    end

    p = heatmap(
        1:length(pfs),
        1:length(shares),
        Z;

        c = BLUE_PALETTE,
        clims = (lo, hi),
        colorbar_ticks = color_ticks === nothing ? :auto : color_ticks,
        colorbar_formatter = :plain,
        nan_color = :white,

        colorbar_titlefontsize = colorbar_titlefontsize,

        xticks = (
            1:length(pfs),
            [@sprintf("%.2f", x) for x in pfs]
        ),

        yticks = (
            1:length(shares),
            [@sprintf("%.0f%%", 100x) for x in shares]
        ),

        xlabel = "Power factor",
        ylabel = "Smart inverters",
        colorbar_title = colorbar_title,

        fontfamily = "Computer Modern",
        framestyle = :box,
        grid = false,

        size = (800, 350),
        dpi = 240,

        left_margin = 7mm,
        bottom_margin = 6mm,
        right_margin = 6mm,
        top_margin = 2mm
    )

    # Numerical annotations: mean across joint realizations
    for i in eachindex(shares), j in eachindex(pfs)

        val = Z[i, j]

        if isfinite(val)

            label = Printf.format(
                Printf.Format(fmt),
                val
            )

            frac = (val - lo) / (hi - lo)

            txtcolor = frac >= 0.58 ? :white : :black

            annotate!(
                p, j, i,
                text(
                    label,
                    13,
                    txtcolor,
                    :center,
                    "Computer Modern"
                )
            )

        else

            annotate!(
                p, j, i,
                text(
                    "—",
                    13,
                    :gray,
                    :center,
                    "Computer Modern"
                )
            )

        end
    end

    mkpath(OUTPUT_DIR)

    # Save PDF only
    savefig(
        p,
        joinpath(OUTPUT_DIR, outfile * ".pdf")
    )

    println("Saved ", outfile, ".pdf")

    return p
end

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
function run(; csv_path=INPUT_CSV)

    df = load_results(csv_path)

    shares = sort(unique(Float64.(df.smart_share)))
    pfs = sort(unique(Float64.(df.old_pf)))

    # ---------------------------------------------------------------
    # 1. Mean number of infeasible intervals
    #    Average across ALL joint realizations
    # ---------------------------------------------------------------
    infeasible_counts = matrix_for(
        df,
        shares,
        pfs,
        :infeasible_intervals_mean;
        require_feasible=false
    )

    p1 = draw_heatmap(
        infeasible_counts,
        shares,
        pfs;
        colorbar_title = "Infeasible intervals",
        outfile = "appendix_infeasible",
        fmt = "%.1f"
    )

    # ---------------------------------------------------------------
    # 2. Mean additional daily loss of Equality vs. Utilitarian
    #    Average across feasible paired realizations
    # ---------------------------------------------------------------
    loss_gap = matrix_for(
        df,
        shares,
        pfs,
        :extra_loss_EUR_mean
    )

    p2 = draw_heatmap(
        loss_gap,
        shares,
        pfs;
        colorbar_title = "Profit loss (euro)",
        colorbar_titlefontsize = 13,
        outfile = "appendix_profit_loss_gap",
        fmt = "%.1f"
    )

    # ---------------------------------------------------------------
    # 3. Mean utilitarian maximum Wasserstein distance
    #    Average across feasible realizations
    # ---------------------------------------------------------------
    wmax = matrix_for(
        df,
        shares,
        pfs,
        :Wmax_util_mean
    )

    p3 = draw_heatmap(
        wmax,
        shares,
        pfs;
        colorbar_title = L"\bar{W}",
        colorbar_titlefontsize = 13,
        outfile = "appendix_Wmax",
        fmt = "%.3f"
    )

    # ---------------------------------------------------------------
    # 4. Mean utilitarian Gini coefficient
    #    Average across feasible realizations
    # ---------------------------------------------------------------
    gini = matrix_for(
        df,
        shares,
        pfs,
        :gini_util_mean
    )

    p4 = draw_heatmap(
        gini,
        shares,
        pfs;
        colorbar_title = L"G_{ini}",
        colorbar_titlefontsize = 13,
        outfile = "appendix_gini",
        fmt = "%.3f",
        color_limits = (0.3, 0.9),
        color_ticks = nothing
    )
    

    println("\nAll figures saved in: ", abspath(OUTPUT_DIR))
    println("All displayed values are Monte Carlo means.")
    println("White cells (—): no valid results for the plotted metric.")

    return (
        infeasible = p1,
        profit_loss_gap = p2,
        Wmax = p3,
        gini = p4
    )
end

end # module Appendix


