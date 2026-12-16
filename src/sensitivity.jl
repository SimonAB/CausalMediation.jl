# A scalar effect and its sensitivity curve must refer to the same policy.
function _summary_delta(table)
    hasproperty(table, :delta) || return nothing
    ds = table.delta
    all(x -> x isa Real && isnan(x), ds) && return nothing  # discrete recode
    all(x -> x isa Real && isfinite(x), ds) ||
        throw(ArgumentError("expected finite shifts or a discrete contrast"))
    d = minimum((x for x in ds if abs(x) > 1e-12); init = Inf)
    return isinf(d) ? minimum(ds) : d
end

_multiple_strata(table) = hasproperty(table, :stratum) &&
    any(s -> !isequal(s, first(table.stratum)), table.stratum)

"""
    _sensitivity_scales(spec::MediationSpec, data::DataFrame, table) -> Union{Nothing, NamedTuple}

Estimate residual scales (`sd_m`, `sd_y`) and the total treatment-to-mediator
shift (`delta_m`) from `data` via OLS for Imai, Keele & Yamamoto (2010)
sensitivity analysis. Returns `nothing` when required columns are missing or
too few complete rows remain.
"""
function _sensitivity_scales(spec::MediationSpec, data::DataFrame, table)
    (isempty(spec.mediators) || _multiple_strata(table)) && return nothing
    trt = spec.treatment
    out = spec.outcome
    cols = unique(vcat([trt, out], spec.mediators, spec.covariates, spec.moc))
    all(c -> hasproperty(data, c), cols) || return nothing
    any(m -> _is_categorical_mediator(data[!, m]), spec.mediators) && return nothing

    sub = dropmissing(select(data, cols; copycols = false))
    nrow(sub) < 5 && return nothing

    covar = columns_present(sub, spec.covariates)
    mediators = columns_present(sub, spec.mediators)
    moc = columns_present(sub, spec.moc)
    isempty(mediators) && return nothing

    df = sub  # dropmissing already materialised private columns
    is_disc = _discrete_spec(spec)
    if is_disc
        df[!, trt] = string.(CausalTargeted.MediationSPI.factorise_treatment(df[!, trt]))
        a = collect(df[!, trt])
        covar_schema = CausalTargeted.fit_covariate_schema(df, covar)
        W = Matrix{Float64}(CausalTargeted.MediationSPI.covariate_matrix(covar_schema, df))
        a0 = string.(apply_discrete_policy(a, W, spec.policy_d0))
        a1 = string.(apply_discrete_policy(a, W, spec.policy_d1))
        levels = sort!(unique!(vcat(a, a0, a1)))
        schema_df = _schema_frame_with_levels(df, trt, levels)
    else
        kind = _treatment_column_kind(df[!, trt])
        kind in (:continuous, :integer) || return nothing
        a_num = Float64.(df[!, trt])
        df[!, trt] = a_num
        policy = spec.policy_d0
        delta = _summary_delta(table)
        delta === nothing && return nothing
        baseline = policy isa TrialShiftPolicy ? policy.shift : 0.0
        L, U = exposure_bounds(a_num, policy.lower_q, policy.upper_q)
        shift = CausalTargeted.requested_shift(delta, a_num, trues(length(a_num)), policy.scale)
        isfinite(shift) || return nothing
        a0 = apply_shift_policy(a_num, baseline, L, U)
        a1 = apply_shift_policy(a_num, baseline + shift, L, U)
        schema_df = df
    end

    # Outcome residual SD given treatment, baseline covariates, moc, and mediators
    adjust = unique(vcat([trt], covar, moc, mediators))
    adjust_schema = CausalTargeted.fit_covariate_schema(schema_df, adjust)
    X_y = hcat(ones(nrow(df)), Matrix{Float64}(design_matrix(adjust_schema, df)))
    y = Float64.(df[!, out])
    β_y = X_y \ y
    sd_y = max(robust_residual_sd(y .- X_y * β_y), 1e-8)

    # Conditional mediator residual SDs given (A, W, moc), and marginal A -> M
    # shifts given (A, W) so intermediate confounding A -> Z -> M is captured.
    med_parents = unique(vcat([trt], covar, moc))
    med_schema = CausalTargeted.fit_covariate_schema(schema_df, med_parents)
    X_m = hcat(ones(nrow(df)), Matrix{Float64}(design_matrix(med_schema, df)))

    # Fit all mediator columns in one factorisation. Without intermediate
    # confounding the conditional and marginal regressions coincide.
    M = Matrix{Float64}(df[!, mediators])
    β_m = X_m \ M
    residuals = M - X_m * β_m
    if isempty(moc)
        marg_schema, β_marg = med_schema, β_m
    else
        marg_schema = CausalTargeted.fit_covariate_schema(schema_df, unique(vcat([trt], covar)))
        X_marg = hcat(ones(nrow(df)), design_matrix(marg_schema, df))
        β_marg = X_marg \ M
    end
    function mean_design(arm)
        cf = CausalTargeted.MediationSPI.counterfactual_frame(df, trt, arm)
        return vec(mean(design_matrix(marg_schema, cf); dims = 1))
    end
    # The intercept cancels. Average the design before multiplying by the
    # coefficients, avoiding two full matrices of individual fitted outcomes.
    shift = mean_design(a1) - mean_design(a0)
    Δ_ms = transpose(@view β_marg[2:end, :]) * shift
    σ_ms = [max(robust_residual_sd(col), 1e-8) for col in eachcol(residuals)]
    sd_m = first(σ_ms)
    delta_m = sd_m * sum(Δ_ms[j] / σ_ms[j] for j in eachindex(σ_ms))
    if !all(isfinite, (sd_m, sd_y, delta_m))
        return nothing
    end
    return (sd_m = sd_m, sd_y = sd_y, delta_m = delta_m)
end

function _compute_sensitivity_curve(
    nde_0::Float64,
    nie_0::Float64,
    te_0::Float64,
    rho_vec::Vector{Float64},
    sd_m_val::Float64,
    sd_y_val::Float64,
    delta_m_val::Float64,
)
    isempty(rho_vec) && throw(ArgumentError("rhos must not be empty"))
    for r in rho_vec
        (-1.0 < r < 1.0) || throw(ArgumentError("each rho must lie strictly in (-1, 1); got $r"))
    end
    (isfinite(sd_m_val) && sd_m_val > 0) || throw(ArgumentError("sd_m must be finite and positive; got $sd_m_val"))
    (isfinite(sd_y_val) && sd_y_val >= 0) || throw(ArgumentError("sd_y must be finite and non-negative; got $sd_y_val"))
    isfinite(delta_m_val) || throw(ArgumentError("delta_m must be finite; got $delta_m_val"))

    all(isfinite, (nde_0, nie_0, te_0)) || throw(ArgumentError("NDE, NIE and TE must be finite"))
    scale = delta_m_val * (sd_y_val / sd_m_val)
    isfinite(scale) || throw(ArgumentError("sensitivity scale is not representable"))
    nie_adj = similar(rho_vec)
    nde_adj = similar(rho_vec)
    @inbounds for i in eachindex(rho_vec)
        r = rho_vec[i]
        shift = r == 0.0 ? 0.0 : scale * (r / sqrt(1.0 - r * r))
        nie_adj[i] = nie_0 - shift
        nde_adj[i] = nde_0 + shift
    end

    tipping_rho_signed = if nie_0 == 0.0
        0.0
    elseif scale == 0.0
        NaN
    else
        sign(scale) * nie_0 / hypot(nie_0, scale)
    end
    tipping_rho = abs(tipping_rho_signed)

    te_vec = fill(te_0, length(rho_vec))
    return (
        rho = rho_vec,
        nie_adjusted = nie_adj,
        nde_adjusted = nde_adj,
        te = te_vec,
        tipping_rho = tipping_rho,
        tipping_rho_signed = tipping_rho_signed,
        sd_m = sd_m_val,
        sd_y = sd_y_val,
        delta_m = delta_m_val,
        table = DataFrame(
            rho = rho_vec,
            nie_adjusted = nie_adj,
            nde_adjusted = nde_adj,
            te = te_vec,
        ),
    )
end

"""
    mediation_sensitivity(result; rhos=-0.5:0.1:0.5, sd_m=nothing, sd_y=nothing, delta_m=nothing, data=nothing) -> NamedTuple

Correlation-parameter sensitivity analysis for unmeasured mediator–outcome
confounding (`ρ = Corr(ε_M, ε_Y) ∈ (-1, 1)`), following
[Imai, Keele & Yamamoto (2010)](https://doi.org/10.1214/10-STS321) (*Statistical Science*,
Theorem 4, linear structural equations). The package uses residual scales
from fitted regressions to express the sensitivity shift as

```
NIE(ρ) = NIE(0) - Δ_M · (σ̃_Y / σ̃_M) · ρ / √(1 - ρ²)
NDE(ρ) = NDE(0) + Δ_M · (σ̃_Y / σ̃_M) · ρ / √(1 - ρ²)
```

where `σ̃_M` (`sd_m`) and `σ̃_Y` (`sd_y`) are the conditional residual standard
deviations of mediator and outcome and `Δ_M` (`delta_m`) is the treatment-induced
mediator shift. Scales are taken from keyword arguments when supplied, otherwise
extracted from `data` (if provided) or `result.diagnostics`, defaulting to `1.0`
on the standardised scale. Explicit scales bypass the corresponding defaults.
With multiple mediators the implementation sums standardised shifts. With
intermediate confounders or interventional estimates, interpret the curve as
a scenario analysis. The linear natural-effect theorem does not justify these
extensions or identify the residual correlation.

A table must contain a single NDE, NIE and TE for the chosen contrast.
Use `delta` to select a grid point and subset strata before calling. The
default selects the smallest nonzero shift, falling back to zero if needed.

Returns a `NamedTuple` with `rho`, `nie_adjusted`, `nde_adjusted`, `te`,
`tipping_rho` (smallest `|ρ|` at which `NIE(ρ)` crosses zero), `tipping_rho_signed`,
the resolved scales (`sd_m`, `sd_y`, `delta_m`), and a `table::DataFrame`.
"""
function mediation_sensitivity(
    result::MediationResult;
    rhos = -0.5:0.1:0.5,
    sd_m::Union{Nothing, Real} = nothing,
    sd_y::Union{Nothing, Real} = nothing,
    delta_m::Union{Nothing, Real} = nothing,
    data::Union{Nothing, DataFrame} = nothing,
)
    metadata(result.table, "mediator_support", nothing) === :categorical && throw(ArgumentError(
        "mediation_sensitivity requires continuous mediators",
    ))
    _multiple_strata(result.table) && throw(ArgumentError(
        "select one stratum from result.table and supply its sensitivity scales",
    ))
    est = decompose(result)
    haskey(est, :nie) && haskey(est, :nde) || throw(ArgumentError(
        "mediation_sensitivity requires :nde and :nie estimates; got $(keys(est))",
    ))
    nde_0 = Float64(est.nde)
    nie_0 = Float64(est.nie)
    te_0 = Float64(est.te)

    needs_fit = isnothing(sd_m) || isnothing(sd_y) || isnothing(delta_m)
    scales = needs_fit && data !== nothing ? _sensitivity_scales(result.spec, data, result.table) : nothing
    function resolve(value, key)
        value !== nothing && return Float64(value)
        scales !== nothing && return getproperty(scales, key)
        return Float64(something(get(result.diagnostics, key, nothing), 1.0))
    end
    sd_m_val = resolve(sd_m, :sd_m)
    sd_y_val = resolve(sd_y, :sd_y)
    delta_m_val = resolve(delta_m, :delta_m)

    return _compute_sensitivity_curve(
        nde_0, nie_0, te_0, Float64.(collect(rhos)),
        sd_m_val, sd_y_val, delta_m_val,
    )
end

function mediation_sensitivity(
    table::AbstractDataFrame;
    rhos = -0.5:0.1:0.5,
    sd_m::Real = 1.0,
    sd_y::Real = 1.0,
    delta_m::Real = 1.0,
    delta::Union{Nothing, Real} = nothing,
)
    metadata(table, "mediator_support", nothing) === :categorical && throw(ArgumentError(
        "mediation_sensitivity requires continuous mediators",
    ))
    labels, estimates = if hasproperty(table, :effect) && hasproperty(table, :estimate)
        table.effect, table.estimate
    elseif hasproperty(table, :estimand) && hasproperty(table, :est)
        table.estimand, table.est
    else
        throw(ArgumentError("expected (:effect, :estimate) or (:estimand, :est) columns"))
    end
    deltas = hasproperty(table, :delta) ? table.delta : nothing
    if delta !== nothing
        isfinite(delta) || throw(ArgumentError("delta must be finite"))
        isnothing(deltas) && throw(ArgumentError("a delta column is required to select a shift"))
    else
        delta = _summary_delta(table)
    end

    # Select one contrast without repeatedly filtering and copying the table.
    effects = Dict{String, Float64}()
    for i in eachindex(labels, estimates)
        if delta !== nothing && !isapprox(deltas[i], delta; atol = 1e-12)
            continue
        end
        key = uppercase(string(labels[i]))
        key in ("NDE", "NIE", "TE") || continue
        haskey(effects, key) && throw(ArgumentError("duplicate $key rows; select one contrast and stratum"))
        ismissing(estimates[i]) && throw(ArgumentError("missing estimate for $key"))
        effects[key] = Float64(estimates[i])
    end
    length(effects) == 3 || throw(ArgumentError("expected NDE, NIE and TE for the selected contrast"))
    nde_0, nie_0, te_0 = effects["NDE"], effects["NIE"], effects["TE"]
    return _compute_sensitivity_curve(
        nde_0, nie_0, te_0, Float64.(collect(rhos)),
        Float64(sd_m), Float64(sd_y), Float64(delta_m),
    )
end
