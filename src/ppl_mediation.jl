"""PPL / bootstrap scalar mediation (graph-agnostic)."""

"""
    prepare_ppl_mediation_spec(g, treatment, outcome, data, covar, mediators; node_names) -> NamedTuple
    prepare_ppl_mediation_spec(treatment, outcome, data, covar, mediators; kwargs...) -> NamedTuple

Prepare a NamedTuple for PPL / RxInfer-style mediation workflows. With a graph
and `node_names`, delegates to CausalDynamics `prepare_for_rxinfer` when
available; otherwise returns a generic identifiable spec.
"""
function prepare_ppl_mediation_spec(
    g,
    treatment::Symbol,
    outcome::Symbol,
    data::DataFrame,
    covar::Vector{Symbol},
    mediators::Vector{Symbol};
    node_names::Union{Nothing, Dict{Int, Symbol}} = nothing,
)
    if g !== nothing && node_names !== nothing
        idx = Dict(s => i for (i, s) in node_names)
        (treatment in keys(idx) && outcome in keys(idx)) || return _generic_ppl_spec(
            treatment, outcome, data, covar, mediators,
        )
        return prepare_for_rxinfer(g, idx[treatment], idx[outcome]; node_names = node_names, data = data)
    end
    return _generic_ppl_spec(treatment, outcome, data, covar, mediators)
end

function prepare_ppl_mediation_spec(
    treatment::Symbol,
    outcome::Symbol,
    data::DataFrame,
    covar::Vector{Symbol},
    mediators::Vector{Symbol};
    kwargs...,
)
    return prepare_ppl_mediation_spec(
        nothing, treatment, outcome, data, covar, mediators; kwargs...,
    )
end

function _generic_ppl_spec(treatment, outcome, data, covar, mediators)
    return (
        graph = nothing,
        treatment = treatment,
        outcome = outcome,
        confounders = covar,
        mediators = mediators,
        data = data,
        is_identifiable = true,
    )
end

"""
    conjugate_mediation_bootstrap(df, trt, outcome, covar, mediators; n_boot, rng, handle_missing)
        -> DataFrame

Linear-Gaussian bootstrap NDE / NIE / TE (pedagogical / sensitivity check, not
the main EIF path).

Missing outcomes / covariates follow CausalTargeted `handle_missing`
(`:drop` default). Under `:ipcw` / `:ipcw_impute`, bootstrap draws are weighted
by the returned observation weights (no silent `dropmissing`).
"""
function conjugate_mediation_bootstrap(
    df::DataFrame,
    trt::Symbol,
    outcome::Symbol,
    covar::Vector{Symbol},
    mediators::Vector{Symbol};
    n_boot::Int = 500,
    rng::AbstractRNG = StableRNG(42),
    handle_missing::Symbol = :drop,
)
    all_cols = unique(vcat(covar, mediators, [trt]))
    sub, ipcw_w, extra_cols = handle_missing_data(
        df, outcome, all_cols, handle_missing; rng = rng,
    )
    covar_use = isempty(extra_cols) ? covar : unique(vcat(covar, extra_cols))
    n = nrow(sub)
    n >= 2 || throw(ArgumentError(
        "conjugate_mediation_bootstrap needs at least 2 rows after handle_missing=$handle_missing",
    ))
    w = Float64.(ipcw_w)
    use_weights = !all(x -> isapprox(x, 1.0; atol = 1e-12, rtol = 0.0), w)
    sample_weights = use_weights ? StatsBase.Weights(w ./ sum(w)) : nothing

    a_all = Float64.(sub[!, trt])
    y_all = Float64.(sub[!, outcome])
    n_med = length(mediators)
    n_cov = length(covar_use)
    M_all = Matrix{Float64}(undef, n, n_med)
    for (j, m) in enumerate(mediators)
        M_all[:, j] .= Float64.(sub[!, m])
    end
    X_all = Matrix{Float64}(undef, n, 1 + n_cov)
    X_all[:, 1] .= 1.0
    for (j, c) in enumerate(covar_use)
        X_all[:, 1 + j] .= Float64.(sub[!, c])
    end

    a_b = Vector{Float64}(undef, n)
    y_b = Vector{Float64}(undef, n)
    M_b = Matrix{Float64}(undef, n, n_med)
    X_b = Matrix{Float64}(undef, n, 1 + n_cov)
    Xm = Matrix{Float64}(undef, n, 1 + n_med + 1 + n_cov)
    Xm_j = Matrix{Float64}(undef, n, 1 + 1 + n_cov)

    nde_s = Float64[]
    nie_s = Float64[]
    sizehint!(nde_s, n_boot)
    sizehint!(nie_s, n_boot)

    for _ in 1:n_boot
        idx = if use_weights
            StatsBase.sample(rng, 1:n, sample_weights, n; replace = true)
        else
            rand(rng, 1:n, n)
        end
        @inbounds for i in 1:n
            r = idx[i]
            a_b[i] = a_all[r]
            y_b[i] = y_all[r]
            Xm[i, 1] = a_all[r]
            Xm_j[i, 1] = a_all[r]
            for j in 1:n_med
                v = M_all[r, j]
                M_b[i, j] = v
                Xm[i, 1 + j] = v
            end
            for j in 1:(1 + n_cov)
                v = X_all[r, j]
                X_b[i, j] = v
                Xm[i, 1 + n_med + j] = v
                Xm_j[i, 1 + j] = v
            end
        end

        β = Xm \ y_b
        β_a = β[1]
        β_m = @view β[2:(1 + n_med)]
        β_w = @view β[(2 + n_med):end]

        B_med = Xm_j \ M_b
        x_bar = vec(mean(X_b; dims = 1))
        xw_bar = dot(x_bar, β_w)
        m0_contrib = 0.0
        m1_contrib = 0.0
        for j in 1:n_med
            m0_j = dot(x_bar, @view(B_med[2:end, j]))
            m1_j = m0_j + B_med[1, j]
            m0_contrib += β_m[j] * m0_j
            m1_contrib += β_m[j] * m1_j
        end

        y_a0m0 = m0_contrib + xw_bar
        y_a1m0 = β_a + m0_contrib + xw_bar
        y_a1m1 = β_a + m1_contrib + xw_bar

        push!(nde_s, y_a1m0 - y_a0m0)
        push!(nie_s, y_a1m1 - y_a1m0)
    end

    rows = Dict{String, Any}[]
    for (lab, samples) in (("NDE", nde_s), ("NIE", nie_s), ("TE", nde_s .+ nie_s))
        est = mean(samples)
        se = std(samples)
        lwr, upr = quantile(samples, (0.025, 0.975))
        push!(rows, Dict(
            "effect" => lab, "estimate" => est, "se" => se,
            "lower" => lwr, "upper" => upr, "method" => "conjugate_bootstrap",
        ))
    end
    return DataFrame(rows)
end

"""
    run_mediation_scalar_ppl(data, trt, outcome; mediators, covar, method, kwargs...) -> DataFrame

Scalar mediation via `:eif` (default, [`run_mediation_scalar`](@ref)) or
`:conjugate_bootstrap`. Both accept `handle_missing` (forwarded).
"""
function run_mediation_scalar_ppl(
    data::DataFrame,
    trt::Symbol,
    outcome::Symbol;
    mediators::Vector{Symbol},
    covar::Vector{Symbol},
    method::Symbol = :eif,
    kwargs...,
)
    method == :conjugate_bootstrap &&
        return conjugate_mediation_bootstrap(data, trt, outcome, covar, mediators; kwargs...)
    return run_mediation_scalar(data, trt, outcome; mediators = mediators, covar = covar, kwargs...)
end
