"""Interventional EIF helpers (moc-aware nested expectations)."""

"""
    _nested_mediator_outcome_means(...) -> (y_a0_m0, y_a1_m0, y_a1_m1)

Average outcome predictions over nested Gaussian draws of mediators (and
optional intermediate confounders) under intervened treatment values.
"""
function _nested_mediator_outcome_means(
    ols_y,
    block::DataFrame,
    adjust::Vector{Symbol},
    mediators::Vector{Symbol},
    med_models,
    σ_m::Vector{Float64},
    med_parents::Vector{Symbol},
    trt::Symbol,
    a0::AbstractVector{<:Real},
    a1::AbstractVector{<:Real},
    n_mc::Int,
    rng::AbstractRNG;
    moc::Vector{Symbol} = Symbol[],
    moc_models = nothing,
    σ_z::Vector{Float64} = Float64[],
    moc_parents::Vector{Symbol} = Symbol[],
    adjust_schema = nothing,
    med_parents_schema = nothing,
    moc_parents_schema = nothing,
)
    n_te = nrow(block)
    n_med = length(mediators)
    y_a0_m0 = zeros(n_te)
    y_a1_m0 = zeros(n_te)
    y_a1_m1 = zeros(n_te)

    has_moc = !isempty(moc) && moc_models !== nothing

    # Mediator means at a0 / a1 (moc columns in block used as-is for conditioning
    # when present; nested draws overwrite moc under each policy when has_moc).
    function _μ_med(a_pol)
        return hcat([
            _predict_sl(
                mm, block, med_parents; treatment = trt, treatment_values = a_pol,
                schema = med_parents_schema,
            )
            for mm in med_models
        ]...)
    end

    if !has_moc
        μ0 = _μ_med(a0)
        μ1 = _μ_med(a1)
        if n_mc <= 1
            block_m0 = copy(block)
            block_m1 = copy(block)
            for j in 1:n_med
                block_m0[!, mediators[j]] = μ0[:, j]
                block_m1[!, mediators[j]] = μ1[:, j]
            end
            y_a0_m0 .= _predict_sl(ols_y, block_m0, adjust; treatment = trt, treatment_values = a0, schema = adjust_schema)
            y_a1_m0 .= _predict_sl(ols_y, block_m0, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema)
            y_a1_m1 .= _predict_sl(ols_y, block_m1, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema)
            return y_a0_m0, y_a1_m0, y_a1_m1
        end
        block_m0 = copy(block)
        block_m1 = copy(block)
        block_m0_anti = copy(block)
        block_m1_anti = copy(block)
        for _ in 1:n_mc
            for j in 1:n_med
                noise0 = σ_m[j] .* randn(rng, n_te)
                noise1 = σ_m[j] .* randn(rng, n_te)
                block_m0[!, mediators[j]] = μ0[:, j] .+ noise0
                block_m1[!, mediators[j]] = μ1[:, j] .+ noise1
                block_m0_anti[!, mediators[j]] = μ0[:, j] .- noise0
                block_m1_anti[!, mediators[j]] = μ1[:, j] .- noise1
            end
            y_a0_m0 .+= _predict_sl(ols_y, block_m0, adjust; treatment = trt, treatment_values = a0, schema = adjust_schema) .+
                         _predict_sl(ols_y, block_m0_anti, adjust; treatment = trt, treatment_values = a0, schema = adjust_schema)
            y_a1_m0 .+= _predict_sl(ols_y, block_m0, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema) .+
                         _predict_sl(ols_y, block_m0_anti, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema)
            y_a1_m1 .+= _predict_sl(ols_y, block_m1, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema) .+
                         _predict_sl(ols_y, block_m1_anti, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema)
        end
        inv_mc = 1 / (2 * n_mc)
        y_a0_m0 .*= inv_mc
        y_a1_m0 .*= inv_mc
        y_a1_m1 .*= inv_mc
        return y_a0_m0, y_a1_m0, y_a1_m1
    end

    # With moc: draw Z_t ~ P(Z|a_t, W) independently of Z_m ~ P(Z|a_m, W) and M ~ P(M|a_m, Z_m, W)
    n_z = length(moc)
    block_t = copy(block)
    block_t_anti = copy(block)
    block_m = copy(block)
    block_m_anti = copy(block)
    n_rep = max(n_mc, 1)
    μ_z0 = hcat([
        _predict_sl(
            zm, block, moc_parents; treatment = trt, treatment_values = a0,
            schema = moc_parents_schema,
        )
        for zm in moc_models
    ]...)
    μ_z1 = hcat([
        _predict_sl(
            zm, block, moc_parents; treatment = trt, treatment_values = a1,
            schema = moc_parents_schema,
        )
        for zm in moc_models
    ]...)
    if n_mc <= 1
        for (μ_zt, μ_zm, a_m, a_t, acc) in (
            (μ_z0, μ_z0, a0, a0, y_a0_m0),
            (μ_z1, μ_z0, a0, a1, y_a1_m0),
            (μ_z1, μ_z1, a1, a1, y_a1_m1),
        )
            for j in 1:n_z
                block_m[!, moc[j]] = μ_zm[:, j]
                block_t[!, moc[j]] = μ_zt[:, j]
            end
            μ_m = hcat([
                _predict_sl(
                    mm, block_m, med_parents; treatment = trt, treatment_values = a_m,
                    schema = med_parents_schema,
                )
                for mm in med_models
            ]...)
            for j in 1:n_med
                block_t[!, mediators[j]] = μ_m[:, j]
            end
            acc .= _predict_sl(ols_y, block_t, adjust; treatment = trt, treatment_values = a_t, schema = adjust_schema)
        end
        return y_a0_m0, y_a1_m0, y_a1_m1
    end
    for _ in 1:n_rep
        for (μ_zt, μ_zm, a_m, a_t, acc) in (
            (μ_z0, μ_z0, a0, a0, y_a0_m0),
            (μ_z1, μ_z0, a0, a1, y_a1_m0),
            (μ_z1, μ_z1, a1, a1, y_a1_m1),
        )
            for j in 1:n_z
                nm_z = σ_z[j] .* randn(rng, n_te)
                nt_z = σ_z[j] .* randn(rng, n_te)
                block_m[!, moc[j]] = μ_zm[:, j] .+ nm_z
                block_m_anti[!, moc[j]] = μ_zm[:, j] .- nm_z
                block_t[!, moc[j]] = μ_zt[:, j] .+ nt_z
                block_t_anti[!, moc[j]] = μ_zt[:, j] .- nt_z
            end
            μ_m = hcat([
                _predict_sl(
                    mm, block_m, med_parents; treatment = trt, treatment_values = a_m,
                    schema = med_parents_schema,
                )
                for mm in med_models
            ]...)
            μ_m_anti = hcat([
                _predict_sl(
                    mm, block_m_anti, med_parents; treatment = trt, treatment_values = a_m,
                    schema = med_parents_schema,
                )
                for mm in med_models
            ]...)
            for j in 1:n_med
                nm = σ_m[j] .* randn(rng, n_te)
                block_t[!, mediators[j]] = μ_m[:, j] .+ nm
                block_t_anti[!, mediators[j]] = μ_m_anti[:, j] .- nm
            end
            acc .+= _predict_sl(ols_y, block_t, adjust; treatment = trt, treatment_values = a_t, schema = adjust_schema) .+
                    _predict_sl(ols_y, block_t_anti, adjust; treatment = trt, treatment_values = a_t, schema = adjust_schema)
        end
    end
    inv_mc = 1 / (2 * n_rep)
    y_a0_m0 .*= inv_mc
    y_a1_m0 .*= inv_mc
    y_a1_m1 .*= inv_mc
    return y_a0_m0, y_a1_m0, y_a1_m1
end

function _cf_block(block::DataFrame, trt::Symbol, a_pol, factor_treatment::Bool)
    if factor_treatment
        return CausalTargeted.MediationSPI.counterfactual_frame(block, trt, collect(a_pol))
    end
    return copy(block)
end

function _pred_on_cf(
    model,
    cf_df::DataFrame,
    cols::Vector{Symbol},
    trt::Symbol,
    a_pol,
    schema::CausalTargeted.CovariateSchema,
    factor_treatment::Bool,
)
    if factor_treatment
        return _predict_sl(model, cf_df, cols; treatment = nothing, schema = schema)
    end
    return _predict_sl(model, cf_df, cols; treatment = trt, treatment_values = a_pol, schema = schema)
end

"""
    _interventional_moc_components(...) -> NamedTuple

Compute nested regressions and marginal mediator density ratios required by the
Díaz, Hejazi, Rudolph & van der Laan (2021, *Biometrika*, Theorem 1) EIF with
intermediate confounders (`moc`) for both numeric and factor treatments.
"""
function _interventional_moc_components(
    ols_y,
    block::DataFrame,
    adjust::Vector{Symbol},
    mediators::Vector{Symbol},
    med_models,
    σ_m::Vector{Float64},
    med_parents::Vector{Symbol},
    moc::Vector{Symbol},
    moc_models,
    σ_z::Vector{Float64},
    moc_parents::Vector{Symbol},
    trt::Symbol,
    a0,
    a1,
    n_mc::Int,
    rng::AbstractRNG;
    adjust_schema::CausalTargeted.CovariateSchema,
    med_parents_schema::CausalTargeted.CovariateSchema,
    moc_parents_schema::CausalTargeted.CovariateSchema,
    m_obs::AbstractMatrix{<:Real},
    μ_obs::AbstractMatrix{<:Real},
    factor_treatment::Bool = false,
    organic::Bool = false,
    compute_ratios::Bool = true,
    trunc::Union{Nothing, Real} = 5.0,
)
    n_te = nrow(block)
    n_med = length(mediators)
    n_z = length(moc)

    μ_z0 = hcat([
        _predict_under_treatment(
            zm, block, moc_parents, trt, a0, moc_parents_schema;
            factor_treatment = factor_treatment,
        )
        for zm in moc_models
    ]...)
    μ_z1 = hcat([
        _predict_under_treatment(
            zm, block, moc_parents, trt, a1, moc_parents_schema;
            factor_treatment = factor_treatment,
        )
        for zm in moc_models
    ]...)

    function _q_z_at_M(a_t, μ_zt)
        cf_p = _cf_block(block, trt, a_t, factor_treatment)
        if n_mc <= 1
            for r in 1:n_z
                cf_p[!, moc[r]] = μ_zt[:, r]
            end
            return _pred_on_cf(ols_y, cf_p, adjust, trt, a_t, adjust_schema, factor_treatment)
        end
        cf_m = _cf_block(block, trt, a_t, factor_treatment)
        acc = zeros(n_te)
        for _ in 1:n_mc
            for r in 1:n_z
                nz = σ_z[r] .* randn(rng, n_te)
                cf_p[!, moc[r]] = μ_zt[:, r] .+ nz
                cf_m[!, moc[r]] = μ_zt[:, r] .- nz
            end
            acc .+= _pred_on_cf(ols_y, cf_p, adjust, trt, a_t, adjust_schema, factor_treatment) .+
                    _pred_on_cf(ols_y, cf_m, adjust, trt, a_t, adjust_schema, factor_treatment)
        end
        return acc ./ (2 * n_mc)
    end

    Q_z_a0_M = _q_z_at_M(a0, μ_z0)
    Q_z_a1_M = _q_z_at_M(a1, μ_z1)

    need_rho = compute_ratios && !organic
    n_draws = need_rho ? max(n_mc, 32) : max(n_mc, 1)

    function _draw_marginal_m(a_m, μ_zm)
        cf_p = _cf_block(block, trt, a_m, factor_treatment)
        cf_m = _cf_block(block, trt, a_m, factor_treatment)
        for r in 1:n_z
            cf_p[!, moc[r]] = μ_zm[:, r]
        end
        μ_m_mean = hcat([
            _pred_on_cf(mm, cf_p, med_parents, trt, a_m, med_parents_schema, factor_treatment)
            for mm in med_models
        ]...)
        μ_m_draws = Matrix{Float64}[]
        m_draws = Matrix{Float64}[]
        if n_mc > 1 || need_rho
            for k in 1:n_draws
                for r in 1:n_z
                    nz = σ_z[r] .* randn(rng, n_te)
                    cf_p[!, moc[r]] = μ_zm[:, r] .+ nz
                    cf_m[!, moc[r]] = μ_zm[:, r] .- nz
                end
                μ_mp = hcat([
                    _pred_on_cf(mm, cf_p, med_parents, trt, a_m, med_parents_schema, factor_treatment)
                    for mm in med_models
                ]...)
                μ_mm = hcat([
                    _pred_on_cf(mm, cf_m, med_parents, trt, a_m, med_parents_schema, factor_treatment)
                    for mm in med_models
                ]...)
                if need_rho
                    push!(μ_m_draws, μ_mp)
                    push!(μ_m_draws, μ_mm)
                end
                if n_mc > 1 && k <= n_mc
                    nm = hcat([σ_m[j] .* randn(rng, n_te) for j in 1:n_med]...)
                    push!(m_draws, μ_mp .+ nm)
                    push!(m_draws, μ_mm .- nm)
                end
            end
        end
        return (μ_m_mean = μ_m_mean, μ_m_draws = μ_m_draws, m_draws = m_draws)
    end

    draws0 = _draw_marginal_m(a0, μ_z0)
    draws1 = _draw_marginal_m(a1, μ_z1)

    ρ0 = need_rho ?
        mediator_marginal_density_ratio_vs_obs(m_obs, draws0.μ_m_draws, μ_obs, σ_m; trunc = trunc) :
        ones(n_te)
    ρ1 = need_rho ?
        mediator_marginal_density_ratio_vs_obs(m_obs, draws1.μ_m_draws, μ_obs, σ_m; trunc = trunc) :
        ones(n_te)

    function _qbar_and_qym(a_t, μ_zt, dr)
        cf_ym_p = _cf_block(block, trt, a_t, factor_treatment)
        cf_q_p = _cf_block(block, trt, a_t, factor_treatment)
        if n_mc <= 1
            for j in 1:n_med
                cf_ym_p[!, mediators[j]] = dr.μ_m_mean[:, j]
                cf_q_p[!, mediators[j]] = dr.μ_m_mean[:, j]
            end
            for r in 1:n_z
                cf_q_p[!, moc[r]] = μ_zt[:, r]
            end
            Q_ym = _pred_on_cf(ols_y, cf_ym_p, adjust, trt, a_t, adjust_schema, factor_treatment)
            Q̄ = _pred_on_cf(ols_y, cf_q_p, adjust, trt, a_t, adjust_schema, factor_treatment)
            return Q̄, Q_ym
        end
        cf_ym_m = _cf_block(block, trt, a_t, factor_treatment)
        cf_q_m = _cf_block(block, trt, a_t, factor_treatment)
        Q_ym = zeros(n_te)
        Q̄ = zeros(n_te)
        for k in 1:n_mc
            mp = dr.m_draws[2k - 1]
            mm = dr.m_draws[2k]
            for j in 1:n_med
                cf_ym_p[!, mediators[j]] = mp[:, j]
                cf_ym_m[!, mediators[j]] = mm[:, j]
                cf_q_p[!, mediators[j]] = mp[:, j]
                cf_q_m[!, mediators[j]] = mm[:, j]
            end
            for r in 1:n_z
                nz = σ_z[r] .* randn(rng, n_te)
                cf_q_p[!, moc[r]] = μ_zt[:, r] .+ nz
                cf_q_m[!, moc[r]] = μ_zt[:, r] .- nz
            end
            Q_ym .+= _pred_on_cf(ols_y, cf_ym_p, adjust, trt, a_t, adjust_schema, factor_treatment) .+
                     _pred_on_cf(ols_y, cf_ym_m, adjust, trt, a_t, adjust_schema, factor_treatment)
            Q̄ .+= _pred_on_cf(ols_y, cf_q_p, adjust, trt, a_t, adjust_schema, factor_treatment) .+
                  _pred_on_cf(ols_y, cf_q_m, adjust, trt, a_t, adjust_schema, factor_treatment)
        end
        inv_mc = 1 / (2 * n_mc)
        return Q̄ .* inv_mc, Q_ym .* inv_mc
    end

    Q̄00, Q_ym00 = _qbar_and_qym(a0, μ_z0, draws0)
    Q̄10, Q_ym10 = _qbar_and_qym(a1, μ_z1, draws0)
    Q̄11, Q_ym11 = _qbar_and_qym(a1, μ_z1, draws1)

    return (
        Q̄00 = Q̄00,
        Q̄10 = Q̄10,
        Q̄11 = Q̄11,
        Q_ym00 = Q_ym00,
        Q_ym10 = Q_ym10,
        Q_ym11 = Q_ym11,
        Q_z_a0_M = Q_z_a0_M,
        Q_z_a1_M = Q_z_a1_M,
        ρ0 = ρ0,
        ρ1 = ρ1,
    )
end
