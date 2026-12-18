module P2PCommon

using CSV, DataFrames, LinearAlgebra
using JuMP

export NetworkData, NETWORK,
       parse_smart_assets, parse_old_assets, tariff_column,
       validate_time_grid, load_case_data,
       lindistflow_voltage, precheck_voltage, max_reactive_precheck,
       add_lindistflow!, add_smart_inverter_constraints!,
       smart_timestep_data, baseline_injections,
       empty_smart_results, smart_result_row

# IEEE 33-node radial feeder used by the current models.
struct NetworkData
    nodes::Int
    parent::Vector{Int}
    child::Vector{Int}
    r_line::Vector{Float64}
    x_line::Vector{Float64}
    children_of::Vector{Vector{Int}}
    line_index_of_child::Dict{Int,Int}
end

function build_network()
    branches = [
        1 2 0.005753 0.002932;
        2 3 0.030760 0.015667;
        3 4 0.022836 0.011630;
        4 5 0.023778 0.012110;
        5 6 0.051099 0.044112;
        6 7 0.011680 0.038608;
        7 8 0.044386 0.014668;
        8 9 0.064264 0.046170;
        9 10 0.065138 0.046170;
        10 11 0.012266 0.004056;
        11 12 0.023360 0.007724;
        12 13 0.091592 0.072063;
        13 14 0.033792 0.044480;
        14 15 0.036874 0.032818;
        15 16 0.046564 0.034004;
        16 17 0.080424 0.107378;
        17 18 0.045671 0.035813;
        2 19 0.010232 0.009764;
        19 20 0.093851 0.084567;
        20 21 0.025550 0.029849;
        21 22 0.044230 0.058481;
        3 23 0.028152 0.019236;
        23 24 0.056028 0.044243;
        24 25 0.055904 0.043743;
        6 26 0.012666 0.006451;
        26 27 0.017732 0.009028;
        27 28 0.066074 0.058256;
        28 29 0.050176 0.043712;
        29 30 0.031664 0.016128;
        30 31 0.060795 0.060084;
        31 32 0.019373 0.022580;
        32 33 0.021276 0.033081
    ]

    B = Matrix{Float64}(branches)
    parent = Int.(B[:, 1])
    child  = Int.(B[:, 2])
    r_line = Float64.(B[:, 3])
    x_line = Float64.(B[:, 4])
    nodes = 33

    children_of = [Int[] for _ in 1:nodes]
    line_index_of_child = Dict{Int,Int}()
    for ell in eachindex(parent)
        push!(children_of[parent[ell]], child[ell])
        line_index_of_child[child[ell]] = ell
    end

    return NetworkData(
        nodes, parent, child, r_line, x_line,
        children_of, line_index_of_child
    )
end

const NETWORK = build_network()

function parse_smart_assets(df::DataFrame)
    tmp = Dict{Tuple{Int,Int},NamedTuple}()

    for nm in names(df)
        s = String(nm)

        mg = match(r"^node_(\d+)_g(\d+)$", s)
        if mg !== nothing
            key = (parse(Int, mg.captures[1]), parse(Int, mg.captures[2]))
            old = get(tmp, key, (gcol=nothing, ecol=nothing, sbarcol=nothing))
            tmp[key] = (gcol=Symbol(s), ecol=old.ecol, sbarcol=old.sbarcol)
            continue
        end

        me = match(r"^node_(\d+)_e(\d+)$", s)
        if me !== nothing
            key = (parse(Int, me.captures[1]), parse(Int, me.captures[2]))
            old = get(tmp, key, (gcol=nothing, ecol=nothing, sbarcol=nothing))
            tmp[key] = (gcol=old.gcol, ecol=Symbol(s), sbarcol=old.sbarcol)
            continue
        end

        ms = match(r"^node_(\d+)_sbar(\d+)$", s)
        if ms !== nothing
            key = (parse(Int, ms.captures[1]), parse(Int, ms.captures[2]))
            old = get(tmp, key, (gcol=nothing, ecol=nothing, sbarcol=nothing))
            tmp[key] = (gcol=old.gcol, ecol=old.ecol, sbarcol=Symbol(s))
        end
    end

    assets = NamedTuple[]
    for (key, cols) in sort(collect(tmp); by=x -> x[1])
        node, id = key
        cols.gcol === nothing &&
            error("Missing g column for smart inverter node=$node id=$id")
        cols.ecol === nothing &&
            error("Missing e column for smart inverter node=$node id=$id")
        cols.sbarcol === nothing &&
            error("Missing sbar column for smart inverter node=$node id=$id")
        push!(assets, (
            node=node, id=id,
            gcol=cols.gcol::Symbol,
            ecol=cols.ecol::Symbol,
            sbarcol=cols.sbarcol::Symbol
        ))
    end
    return assets
end

function parse_old_assets(df::DataFrame)
    tmp = Dict{Tuple{Int,Int},NamedTuple}()

    for nm in names(df)
        s = String(nm)

        ma = match(r"^node_(\d+)_available(\d+)$", s)
        if ma !== nothing
            key = (parse(Int, ma.captures[1]), parse(Int, ma.captures[2]))
            old = get(tmp, key, (availablecol=nothing, afterpfcol=nothing))
            tmp[key] = (availablecol=Symbol(s), afterpfcol=old.afterpfcol)
            continue
        end

        mp = match(r"^node_(\d+)_after_pf(\d+)$", s)
        if mp !== nothing
            key = (parse(Int, mp.captures[1]), parse(Int, mp.captures[2]))
            old = get(tmp, key, (availablecol=nothing, afterpfcol=nothing))
            tmp[key] = (availablecol=old.availablecol, afterpfcol=Symbol(s))
        end
    end

    assets = NamedTuple[]
    for (key, cols) in sort(collect(tmp); by=x -> x[1])
        node, id = key
        cols.availablecol === nothing &&
            error("Missing available column for old inverter node=$node id=$id")
        cols.afterpfcol === nothing &&
            error("Missing after_pf column for old inverter node=$node id=$id")
        push!(assets, (
            node=node, id=id,
            availablecol=cols.availablecol::Symbol,
            afterpfcol=cols.afterpfcol::Symbol
        ))
    end
    return assets
end

tariff_column(node::Int, id::Int) = Symbol("node_$(node)_lambda$(id)")

function validate_time_grid(dfs::Pair{String,DataFrame}...)
    isempty(dfs) && return nothing
    refname, ref = dfs[1]
    for c in (:t_idx, :minute)
        c in propertynames(ref) || error("$refname is missing column $c")
    end
    for (name, df) in dfs[2:end]
        nrow(df) == nrow(ref) ||
            error("$name has $(nrow(df)) rows; $refname has $(nrow(ref))")
        for c in (:t_idx, :minute)
            c in propertynames(df) || error("$name is missing column $c")
            all(df[!, c] .== ref[!, c]) ||
                error("$name and $refname do not have the same $c grid")
        end
    end
    return nothing
end

"""
Read the common case inputs. Paths are passed explicitly so Common.jl remains
independent of Config.jl.
"""
function load_case_data(;
    baseline_path::AbstractString,
    smart_pv_path::AbstractString,
    old_pv_path::AbstractString,
    smart_tariff_path::AbstractString,
    old_tariff_path::AbstractString
)
    baseline = CSV.read(baseline_path, DataFrame)
    smart_pv = CSV.read(smart_pv_path, DataFrame)
    old_pv = CSV.read(old_pv_path, DataFrame)
    smart_tariff = CSV.read(smart_tariff_path, DataFrame)
    old_tariff = CSV.read(old_tariff_path, DataFrame)

    validate_time_grid(
        "baseline" => baseline,
        "smart_pv" => smart_pv,
        "old_pv" => old_pv,
        "smart_tariff" => smart_tariff,
        "old_tariff" => old_tariff
    )

    return (
        baseline=baseline,
        smart_pv=smart_pv,
        old_pv=old_pv,
        smart_tariff=smart_tariff,
        old_tariff=old_tariff,
        smart_assets=parse_smart_assets(smart_pv),
        old_assets=parse_old_assets(old_pv)
    )
end

function lindistflow_voltage(
    p_kW::Vector{Float64},
    q_kVAr::Vector{Float64};
    network::NetworkData=NETWORK,
    Sbase::Float64,
    V0::Float64
)
    p_inj = (p_kW ./ 1000.0) ./ Sbase
    q_inj = (q_kVAr ./ 1000.0) ./ Sbase

    postorder_nodes = Int[]
    function dfs(n::Int)
        for c in network.children_of[n]
            dfs(c)
        end
        push!(postorder_nodes, n)
    end
    dfs(1)

    Pline = zeros(Float64, length(network.parent))
    Qline = zeros(Float64, length(network.parent))

    for n in postorder_nodes
        n == 1 && continue
        ell = network.line_index_of_child[n]
        Pdown = isempty(network.children_of[n]) ? 0.0 :
            sum(Pline[network.line_index_of_child[k]] for k in network.children_of[n])
        Qdown = isempty(network.children_of[n]) ? 0.0 :
            sum(Qline[network.line_index_of_child[k]] for k in network.children_of[n])
        Pline[ell] = Pdown - p_inj[n]
        Qline[ell] = Qdown - q_inj[n]
    end

    v = fill(V0^2, network.nodes)
    for ell in eachindex(network.parent)
        m = network.parent[ell]
        n = network.child[ell]
        v[n] = v[m] - 2.0 * (
            network.r_line[ell] * Pline[ell] +
            network.x_line[ell] * Qline[ell]
        )
    end

    return (
        voltage_pu=sqrt.(max.(v, 0.0)),
        v_squared=v,
        Pline=Pline,
        Qline=Qline
    )
end

function baseline_injections(t_idx::Int, baseline_df::DataFrame;
                             network::NetworkData=NETWORK)
    p = zeros(Float64, network.nodes)
    q = zeros(Float64, network.nodes)
    for n in 2:network.nodes
        p[n] = Float64(baseline_df[t_idx, Symbol("node_$(n)_pbar_kW")])
        q[n] = Float64(baseline_df[t_idx, Symbol("node_$(n)_qbar_kVAr")])
    end
    return p, q
end

function smart_timestep_data(
    t_idx::Int,
    smart_df::DataFrame,
    smart_tariff_df::DataFrame,
    smart_assets;
    pf_min::Float64
)
    H = length(smart_assets)
    g_available = zeros(Float64, H)
    e_available = zeros(Float64, H)
    sbar = zeros(Float64, H)
    rhobar = zeros(Float64, H)
    lambda = zeros(Float64, H)

    q_fraction = sin(acos(pf_min))
    for h in 1:H
        a = smart_assets[h]
        g_available[h] = max(0.0, Float64(smart_df[t_idx, a.gcol]))
        e_available[h] = max(0.0, Float64(smart_df[t_idx, a.ecol]))
        sbar[h] = Float64(smart_df[t_idx, a.sbarcol])
        rhobar[h] = sbar[h] * q_fraction
        lambda[h] = Float64(
            smart_tariff_df[t_idx, tariff_column(a.node, a.id)]
        )
    end

    return (
        g_available=g_available,
        e_available=e_available,
        sbar=sbar,
        rhobar=rhobar,
        lambda=lambda
    )
end

function precheck_voltage(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_assets;
    network::NetworkData=NETWORK,
    Sbase::Float64,
    V0::Float64
)
    p, q = baseline_injections(t_idx, baseline_df; network=network)
    for a in smart_assets
        p[a.node] += max(0.0, Float64(smart_df[t_idx, a.ecol]))
    end
    pf = lindistflow_voltage(p, q; network=network, Sbase=Sbase, V0=V0)
    return (Vmax_pu=maximum(pf.voltage_pu[2:end]),)
end

function max_reactive_precheck(
    t_idx::Int,
    baseline_df::DataFrame,
    smart_df::DataFrame,
    smart_assets;
    pf_min::Float64,
    network::NetworkData=NETWORK,
    Sbase::Float64,
    V0::Float64,
    Vmax::Float64
)
    p, q = baseline_injections(t_idx, baseline_df; network=network)

    H = length(smart_assets)
    rho_max_abs = zeros(Float64, H)
    q_fraction = sin(acos(pf_min))
    a_poly = 2.0 - sqrt(3.0)
    c_poly = (1.0 + sqrt(3.0)) / 2.0

    for h in 1:H
        a = smart_assets[h]
        g = max(0.0, Float64(smart_df[t_idx, a.gcol]))
        e = max(0.0, Float64(smart_df[t_idx, a.ecol]))
        s = Float64(smart_df[t_idx, a.sbarcol])
        rh = s * q_fraction
        p[a.node] += e

        q1 = (s - g) / a_poly
        q2 = c_poly * s - g
        q3 = s - a_poly * g
        qabs = clamp(min(rh, q1, q2, q3), 0.0, rh)
        rho_max_abs[h] = qabs
        q[a.node] -= qabs
    end

    pf = lindistflow_voltage(p, q; network=network, Sbase=Sbase, V0=V0)
    V = pf.voltage_pu
    Vmax_qmax = maximum(V[2:end])

    return (
        # The study considers PV-induced overvoltage only. Therefore the
        # screening test is successful whenever maximum feasible reactive
        # absorption removes the upper-voltage violation.
        sufficient=Vmax_qmax <= Vmax,
        Vmax_pu=Vmax_qmax,
        rho_max_abs=rho_max_abs
    )
end

function add_lindistflow!(
    model::Model,
    p_pu,
    q_pu;
    network::NetworkData=NETWORK,
    V0::Float64,
    Vmax::Float64
)
    L = length(network.parent)

    @variable(model, v[1:network.nodes] >= 0.0)
    @variable(model, Pline[1:L])
    @variable(model, Qline[1:L])

    @constraint(model, v[1] == V0^2)
    # The optimization addresses PV-induced overvoltage; only the upper
    # voltage bound is imposed in the curtailment-allocation problem.
    @constraint(model, [n in 2:network.nodes], v[n] <= Vmax^2)

    for ell in 1:L
        m = network.parent[ell]
        n = network.child[ell]
        ch = network.children_of[n]

        if isempty(ch)
            @constraint(model, Pline[ell] == -p_pu[n])
            @constraint(model, Qline[ell] == -q_pu[n])
        else
            @constraint(model,
                Pline[ell] ==
                sum(Pline[network.line_index_of_child[k]] for k in ch) - p_pu[n])
            @constraint(model,
                Qline[ell] ==
                sum(Qline[network.line_index_of_child[k]] for k in ch) - q_pu[n])
        end

        @constraint(model,
            v[n] == v[m] - 2.0 * (
                network.r_line[ell] * Pline[ell] +
                network.x_line[ell] * Qline[ell]
            ))
    end

    return v, Pline, Qline
end

"""
Add exactly the three linear P-Q capability constraints used by the current
models. `g` is the smart-inverter active output after curtailment.
"""
function add_smart_inverter_constraints!(
    model::Model, g, rho, sbar::Vector{Float64}
)
    H = length(sbar)
    a_poly = 2.0 - sqrt(3.0)
    c_poly = (1.0 + sqrt(3.0)) / 2.0

    @constraint(model, [h in 1:H],
        g[h] - a_poly * rho[h] <= sbar[h])
    @constraint(model, [h in 1:H],
        g[h] - rho[h] <= c_poly * sbar[h])
    @constraint(model, [h in 1:H],
        a_poly * g[h] - rho[h] <= sbar[h])

    return nothing
end

function empty_smart_results()
    return DataFrame(
        t_idx=Int[],
        minute=Int[],
        node=Int[],
        inverter_id=Int[],
        alpha=Float64[],
        lambda_EUR_per_kWh=Float64[],
        gross_available_kW=Float64[],
        export_available_kW=Float64[],
        inverter_output_after_curtailment_kW=Float64[],
        export_after_curtailment_kW=Float64[],
        curtailed_export_kWh=Float64[],
        profit_before_curtailment_EUR=Float64[],
        profit_after_curtailment_EUR=Float64[],
        profit_loss_curtailment_EUR=Float64[]
    )
end

function smart_result_row(;
    t_idx::Int, minute::Int, node::Int, inverter_id::Int,
    alpha::Real, lambda::Real,
    gross_available_kW::Real, export_available_kW::Real,
    inverter_output_kW::Real, export_after_curtailment_kW::Real,
    delta_t::Real
)
    curtailed_export_kWh =
        max(0.0, Float64(export_available_kW) -
                 Float64(export_after_curtailment_kW)) * delta_t
    profit_before =
        Float64(lambda) * Float64(export_available_kW) * delta_t
    profit_after =
        Float64(lambda) * Float64(export_after_curtailment_kW) * delta_t

    return (
        t_idx=t_idx,
        minute=minute,
        node=node,
        inverter_id=inverter_id,
        alpha=Float64(alpha),
        lambda_EUR_per_kWh=Float64(lambda),
        gross_available_kW=Float64(gross_available_kW),
        export_available_kW=Float64(export_available_kW),
        inverter_output_after_curtailment_kW=Float64(inverter_output_kW),
        export_after_curtailment_kW=Float64(export_after_curtailment_kW),
        curtailed_export_kWh=curtailed_export_kWh,
        profit_before_curtailment_EUR=profit_before,
        profit_after_curtailment_EUR=profit_after,
        profit_loss_curtailment_EUR=profit_before - profit_after
    )
end

end # module