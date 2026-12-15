"""Sensitivity analysis for unmeasured mediator–outcome confounding."""

"""
    _sensitivity_scales(spec::MediationSpec, data::DataFrame) -> Union{Nothing, NamedTuple}

Estimate residual scales (`sd_m`, `sd_y`) and the total treatment-to-mediator
shift (`delta_m`) from `data` via OLS for Imai, Keele & Yamamoto (2010)
sensitivity analysis. Returns `nothing` when required columns are missing or
too few complete rows remain.
"""
function _sensitivity_scales(spec::MediationSpec, data::DataFrame)
    isempty(spec.mediators) && return nothing
    trt = spec.treatment
    out = spec.outcome
    cols = unique(vcat([trt, out], spec.mediators, spec.covariates, spec.moc))
    all(c -> hasproperty(data, c), cols) || return nothing

    sub = dropmissing(data[:, cols])
    nrow(sub) < 5 && return nothing

    covar = columns_present(sub, spec.covariates)
    mediators = columns_present(sub, spec.mediators)
    moc = columns_present(sub, spec.moc)
    isempty(mediators) && return nothing

    df = copy(sub)
    is_disc = _discrete_spec(spec)
    if is_disc
        df[!, trt] = string.(CausalTargeted.MediationSPI.factorise_treatment(df[!, trt]))
        a = collect(df[!, trt])
        covar_schema = CausalTargeted.fit_covariate_schema(df, covar)
        W = Matrix{Float64}(CausalTargeted.MediationSPI.covariate_matrix(covar_schema, df))
        a0 = string.(apply_discrete_policy(a, W, spec.policy_d0))
        a1 = string.(apply_discrete_policy(a, W, spec.policy_d1))
        levels = unique(vcat(string.(a), string.(a0), string.(a1)))
        try
            levels = sort(levels)
        catch
        end
        schema_df = _schema_frame_with_levels(df, trt, levels)
    else
        kind = _treatment_column_kind(df[!, trt])
        kind in (:continuous, :integer) || return nothing
        a_num = Float64.(df[!, trt])
        df[!, trt] = a_num
        if spec.policy_d0 isa TrialShiftPolicy
            L, U = exposure_bounds(a_num, spec.policy_d0.lower_q, spec.policy_d0.upper_q)
            a0 = apply_shift_policy(a_num, spec.policy_d0.shift, L, U)
            a1 = apply_shift_policy(a_num, spec.policy_d1.shift, L, U)
        elseif all(x -> x == 0.0 || x == 1.0, a_num)
            a0 = zeros(nrow(df))
            a1 = ones(nrow(df))
        else
            L, U = exposure_bounds(a_num, spec.policy_d0.lower_q, spec.policy_d0.upper_q)
            δ = spec.policy_d0.scale == "z" ? std(a_num) : 1.0
            a0 = copy(a_num)
            a1 = apply_shift_policy(a_num, δ, L, U)
        end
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

    marg_parents = unique(vcat([trt], covar))
    marg_schema = CausalTargeted.fit_covariate_schema(schema_df, marg_parents)
    X_marg = hcat(ones(nrow(df)), Matrix{Float64}(design_matrix(marg_schema, df)))
    df0 = CausalTargeted.MediationSPI.counterfactual_frame(df, trt, collect(a0))
    df1 = CausalTargeted.MediationSPI.counterfactual_frame(df, trt, collect(a1))
    X_m0 = hcat(ones(nrow(df)), Matrix{Float64}(design_matrix(marg_schema, df0)))
    X_m1 = hcat(ones(nrow(df)), Matrix{Float64}(design_matrix(marg_schema, df1)))

    σ_ms = Float64[]
    Δ_ms = Float64[]
    for m_col in mediators
        m_vec = Float64.(df[!, m_col])
        β_m = X_m \ m_vec
        σ_mj = max(robust_residual_sd(m_vec .- X_m * β_m), 1e-8)
        β_marg = X_marg \ m_vec
        Δ_mj = mean(X_m1 * β_marg .- X_m0 * β_marg)
        push!(σ_ms, σ_mj)
        push!(Δ_ms, Δ_mj)
    end

    sd_m = σ_ms[1]
    effective_ratio = sum(Δ_ms[j] / σ_ms[j] for j in eachindex(mediators))
    delta_m = effective_ratio * sd_m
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

    scale = delta_m_val * (sd_y_val / sd_m_val)
    nie_adj = similar(rho_vec)
    nde_adj = similar(rho_vec)
    @inbounds for i in eachindex(rho_vec)
        r = rho_vec[i]
        shift = r == 0.0 ? 0.0 : scale * (r / sqrt(1.0 - r * r))
        nie_adj[i] = nie_0 - shift
        nde_adj[i] = nde_0 + shift
    end

    tipping_rho_signed = if !isfinite(nie_0) || !isfinite(scale)
        NaN
    elseif nie_0 == 0.0
        0.0
    elseif scale == 0.0
        NaN
    else
        k = nie_0 / scale
        k / sqrt(1.0 + k * k)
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
Theorem 2 / Eq. 17):

```
NIE(ρ) = NIE(0) - Δ_M · (σ̃_Y / σ̃_M) · ρ / √(1 - ρ²)
NDE(ρ) = NDE(0) + Δ_M · (σ̃_Y / σ̃_M) · ρ / √(1 - ρ²)
```

where `σ̃_M` (`sd_m`) and `σ̃_Y` (`sd_y`) are the conditional residual standard
deviations of mediator and outcome and `Δ_M` (`delta_m`) is the treatment-induced
mediator shift. Scales are taken from keyword arguments when supplied, otherwise
extracted from `data` (if provided) or `result.diagnostics`, defaulting to `1.0`
on standardised scale.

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
    est = decompose(result)
    haskey(est, :nie) && haskey(est, :nde) || throw(ArgumentError(
        "mediation_sensitivity requires :nde and :nie estimates; got $(keys(est))",
    ))
    nde_0 = Float64(est.nde)
    nie_0 = Float64(est.nie)
    te_0 = Float64(est.te)

    extracted = data === nothing ? nothing : _sensitivity_scales(result.spec, data)
    diag = result.diagnostics

    sd_m_val = if sd_m !== nothing
        Float64(sd_m)
    elseif extracted !== nothing
        extracted.sd_m
    elseif haskey(diag, :sd_m) && diag.sd_m !== nothing
        Float64(diag.sd_m)
    else
        1.0
    end

    sd_y_val = if sd_y !== nothing
        Float64(sd_y)
    elseif extracted !== nothing
        extracted.sd_y
    elseif haskey(diag, :sd_y) && diag.sd_y !== nothing
        Float64(diag.sd_y)
    else
        1.0
    end

    delta_m_val = if delta_m !== nothing
        Float64(delta_m)
    elseif extracted !== nothing
        extracted.delta_m
    elseif haskey(diag, :delta_m) && diag.delta_m !== nothing
        Float64(diag.delta_m)
    else
        1.0
    end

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
    cols = Symbol.(names(table))
    if :effect in cols && :estimate in cols
        get_val(lab) = begin
            r = table[uppercase.(string.(table.effect)) .== lab, :]
            isempty(r) ? NaN : Float64(r.estimate[1])
        end
        nde_0, nie_0, te_0 = get_val("NDE"), get_val("NIE"), get_val("TE")
    elseif :estimand in cols && :est in cols
        sub = if delta !== nothing && :delta in cols
            table[isapprox.(Float64.(table.delta), Float64(delta); atol = 1e-12), :]
        elseif :delta in cols
            deltas = Float64.(table.delta)
            if !isempty(deltas) && all(isnan, deltas)
                table
            else
                nz = table[.!isapprox.(deltas, 0.0; atol = 1e-12), :]
                isempty(nz) && (nz = table)
                d0 = first(sort(unique(Float64.(nz.delta))))
                nz[Float64.(nz.delta) .== d0, :]
            end
        else
            table
        end
        get_est(lab) = begin
            r = sub[uppercase.(string.(sub.estimand)) .== lab, :]
            isempty(r) ? NaN : Float64(r.est[1])
        end
        nde_0, nie_0, te_0 = get_est("NDE"), get_est("NIE"), get_est("TE")
    else
        throw(ArgumentError(
            "DataFrame must contain (:effect, :estimate) or (:estimand, :est) columns",
        ))
    end
    return _compute_sensitivity_curve(
        nde_0, nie_0, te_0, Float64.(collect(rhos)),
        Float64(sd_m), Float64(sd_y), Float64(delta_m),
    )
end
