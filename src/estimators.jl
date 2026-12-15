"""One-step, TMLE, and plugin interventional mediation estimators."""

"""
    _interventional_effects(...) -> (est, se, ic)

    Cross-fitted interventional TE / NDE / NIE point estimates. EIF standard
    errors are supported for static binary treatment arms (with empty or
    nonempty `moc`), uniform observation weights, one-step estimation, and
    `weight_truncation=false`. Other paths retain point estimates and mark
    inferential standard errors unavailable.
"""
function _interventional_effects(
    df::DataFrame,
    outcome::Symbol,
    trt::Symbol,
    covar::Vector{Symbol},
    mediators::Vector{Symbol},
    a_nat::Vector{Float64},
    a_shift::Vector{Float64},
    folds::Int,
    rng;
    learners = DEFAULT_SL_LEARNERS,
    n_mc::Int = 32,
    estimator::Symbol = :onestep,
    moc::Vector{Symbol} = Symbol[],
    L::Union{Nothing, Real} = nothing,
    U::Union{Nothing, Real} = nothing,
    shift::Union{Nothing, Real} = nothing,
    baseline_shift::Real = 0.0,
    fold_cache::Union{Nothing, MediationFoldCache} = nothing,
    epochs::Int = 1,
    organic::Bool = false,
    ipcw_w = nothing,
    weight_truncation::Bool = true,
)
    n = nrow(df)
    ipcw_w === nothing && (ipcw_w = ones(n))
    y = Float64.(df[!, outcome])
    a = Float64.(df[!, trt])
    med_parents = _mediator_parents(covar, moc)
    moc_parents = copy(covar)
    adjust = _outcome_parents(covar, moc, mediators)
    length(ipcw_w) == n || throw(ArgumentError("ipcw_w length must match nrow(df)"))
    if fold_cache === nothing
        covar_schema = CausalTargeted.fit_covariate_schema(df, covar)
        adjust_schema = CausalTargeted.fit_covariate_schema(df, adjust)
        med_parents_schema = CausalTargeted.fit_covariate_schema(df, med_parents)
        moc_parents_schema = CausalTargeted.fit_covariate_schema(df, moc_parents)
    else
        covar_schema = fold_cache.covar_schema
        adjust_schema = fold_cache.adjust_schema
        med_parents_schema = fold_cache.med_parents_schema
        moc_parents_schema = fold_cache.moc_parents_schema
    end
    binary_a = all(x -> x == 0.0 || x == 1.0, a)
    inference_status = _mediation_inference_status(
        a_nat, a_shift;
        estimator = estimator, moc = moc, organic = organic, ipcw_w = ipcw_w,
        observed_treatment = a, binary_treatment = binary_a,
        weight_truncation = weight_truncation,
    )
    base_inference_status = weight_truncation && inference_status === :truncated_weights ? :available : inference_status
    if !weight_truncation && base_inference_status ∉ (:available, :trivial)
        throw(ArgumentError("weight_truncation=false is supported only for static binary one-step interventional mediation with uniform observation weights; got $base_inference_status"))
    end
    psi_te = zeros(n)
    psi_nde = zeros(n)
    psi_nie = zeros(n)
    fold_sets = fold_cache === nothing ? crossfit_indices(n, folds, rng) : fold_cache.fold_sets

    for (fi, test_idx) in enumerate(fold_sets)
        train_idx = CausalTargeted.MediationSPI.complement_indices(n, test_idx)
        train = df[train_idx, :]
        block = df[test_idx, :]
        y_tr = y[train_idx]
        a0 = a_nat[test_idx]
        a1 = a_shift[test_idx]
        A_te = a[test_idx]
        y_te = y[test_idx]

        if fold_cache === nothing
            ols_y = _fit_sl_outcome(
                train, adjust, y_tr; treatment = trt, learners = learners, rng = rng,
                schema = adjust_schema,
            )
            med_models = [
                _fit_sl_outcome(
                    train, med_parents, Float64.(train[!, m]); treatment = trt,
                    learners = learners, rng = rng, schema = med_parents_schema,
                )
                for m in mediators
            ]
            σ_m = [
                _mediator_residual_sd(
                    train, med_models[j], mediators[j], med_parents, trt;
                    schema = med_parents_schema,
                )
                for j in eachindex(mediators)
            ]
            if !isempty(moc)
                moc_models = [
                    _fit_sl_outcome(
                        train, moc_parents, Float64.(train[!, z]); treatment = trt,
                        learners = learners, rng = rng, schema = moc_parents_schema,
                    )
                    for z in moc
                ]
                σ_z = [
                    _mediator_residual_sd(
                        train, moc_models[j], moc[j], moc_parents, trt;
                        schema = moc_parents_schema,
                    )
                    for j in eachindex(moc)
                ]
            else
                moc_models = nothing
                σ_z = Float64[]
            end
        else
            ols_y = fold_cache.outcome_models[fi]
            med_models = fold_cache.mediator_models[fi]
            σ_m = fold_cache.sigma_m[fi]
            moc_models = fold_cache.moc_models[fi]
            σ_z = fold_cache.sigma_z[fi]
        end

        Q_obs = _predict_sl(ols_y, block, adjust; treatment = trt, schema = adjust_schema)
        m_obs = hcat([Float64.(block[!, m]) for m in mediators]...)
        μ_obs = hcat([
            _predict_sl(mm, block, med_parents; treatment = trt, schema = med_parents_schema)
            for mm in med_models
        ]...)

        if binary_a
            Xw = design_matrix(covar_schema, train)
            sl_e = fit_super_learner(
                Xw, a[train_idx];
                learners = (:logistic, :mean),
                family = :binomial,
                metalearner = :invmse,
                rng = rng,
            )
            p_guard = weight_truncation ? 1e-3 : eps(Float64)
            e = clamp.(predict_super_learner(sl_e, design_matrix(covar_schema, block)), p_guard, 1 - p_guard)
            H0, H1 = _static_binary_arm_weights(A_te, e; trunc = weight_truncation ? 10.0 : nothing)
        else
            if fold_cache === nothing
                sl_a = fit_super_learner(
                    design_matrix(covar_schema, train), a[train_idx];
                    learners = learners, rng = rng,
                )
            else
                sl_a = fold_cache.exposure_models[fi]
            end
            mu_tr = predict_super_learner(sl_a, design_matrix(covar_schema, train))
            mu_te = predict_super_learner(sl_a, design_matrix(covar_schema, block))
            σ_a = robust_residual_sd(a[train_idx] .- mu_tr)
            if L !== nothing && U !== nothing && shift !== nothing
                H1_raw = CausalTargeted.MediationSPI.mtp_clever_covariate_clamp_aware(A_te, mu_te, σ_a, shift, L, U)
                H0_raw = CausalTargeted.MediationSPI.mtp_clever_covariate_clamp_aware(A_te, mu_te, σ_a, Float64(baseline_shift), L, U)
            else
                H1_raw = CausalTargeted.MediationSPI.mtp_clever_covariate_gaussian(A_te, a1, mu_te, σ_a)
                H0_raw = CausalTargeted.MediationSPI.mtp_clever_covariate_gaussian(A_te, a0, mu_te, σ_a)
            end
            H1 = truncate_weights(H1_raw; trunc = 10.0)
            H0 = truncate_weights(H0_raw; trunc = 10.0)
        end

        if !isempty(moc)
            comp = _interventional_moc_components(
                ols_y, block, adjust, mediators, med_models, σ_m, med_parents,
                moc, moc_models, σ_z, moc_parents, trt, a0, a1, n_mc, rng;
                adjust_schema = adjust_schema,
                med_parents_schema = med_parents_schema,
                moc_parents_schema = moc_parents_schema,
                m_obs = m_obs,
                μ_obs = μ_obs,
                factor_treatment = false,
                organic = organic,
                compute_ratios = (estimator !== :plugin),
                trunc = weight_truncation ? 5.0 : nothing,
            )
            Q̄00, Q̄10, Q̄11 = comp.Q̄00, comp.Q̄10, comp.Q̄11
            ρ0, ρ1 = comp.ρ0, comp.ρ1
            if estimator === :plugin
                nde = Q̄10 .- Q̄00
                nie = Q̄11 .- Q̄10
                te = nde .+ nie
            else
                H_am0 = base_inference_status === :available ? H0 : zero.(H0)
                H_am1 = base_inference_status === :available ? H1 : zero.(H1)
                ic10 = eif_psi_interventional(Q̄10, comp.Q_ym10, comp.Q_z_a1_M, Q_obs, y_te, H1, H_am0, ρ0)
                ic00 = eif_psi_interventional(Q̄00, comp.Q_ym00, comp.Q_z_a0_M, Q_obs, y_te, H0, H_am0, ρ0)
                ic11 = eif_psi_interventional(Q̄11, comp.Q_ym11, comp.Q_z_a1_M, Q_obs, y_te, H1, H_am1, ρ1)
                parts = decompose_mediation_eif(ic10, ic00, ic11)
                nde, nie, te = parts.nde, parts.nie, parts.te
                if estimator === :tmle
                    resid = y_te .- Q_obs
                    H_nde = H1 .* ρ0 .- H0 .* ρ0
                    H_nie = H1 .* (ρ1 .- ρ0)
                    d_nde = sum(abs2, H_nde)
                    d_nie = sum(abs2, H_nie)
                    if d_nde > 1e-12
                        ε_nde = clamp(sum(H_nde .* resid) / d_nde, -5.0, 5.0)
                        nde = (Q̄10 .- Q̄00) .+ ε_nde .* H_nde
                    end
                    if d_nie > 1e-12
                        ε_nie = clamp(sum(H_nie .* resid) / d_nie, -5.0, 5.0)
                        nie = (Q̄11 .- Q̄10) .+ ε_nie .* H_nie
                    end
                    te = nde .+ nie
                end
            end
        else
            Q̄00, Q̄10, Q̄11 = _nested_mediator_outcome_means(
                ols_y, block, adjust, mediators, med_models, σ_m, med_parents, trt,
                a0, a1, n_mc, rng;
                moc = moc, moc_models = moc_models, σ_z = σ_z, moc_parents = moc_parents,
                adjust_schema = adjust_schema, med_parents_schema = med_parents_schema,
                moc_parents_schema = moc_parents_schema,
            )
            Q_a0_M = _predict_sl(ols_y, block, adjust; treatment = trt, treatment_values = a0, schema = adjust_schema)
            Q_a1_M = _predict_sl(ols_y, block, adjust; treatment = trt, treatment_values = a1, schema = adjust_schema)

            μ0 = hcat([
                _predict_sl(mm, block, med_parents; treatment = trt, treatment_values = a0, schema = med_parents_schema)
                for mm in med_models
            ]...)
            μ1 = hcat([
                _predict_sl(mm, block, med_parents; treatment = trt, treatment_values = a1, schema = med_parents_schema)
                for mm in med_models
            ]...)
            ρ0 = organic ? ones(length(test_idx)) :
                mediator_density_ratio_vs_obs(m_obs, μ0, μ_obs, σ_m; trunc = weight_truncation ? 5.0 : nothing)
            ρ1 = organic ? ones(length(test_idx)) :
                mediator_density_ratio_vs_obs(m_obs, μ1, μ_obs, σ_m; trunc = weight_truncation ? 5.0 : nothing)

            if estimator === :plugin
                nde = Q̄10 .- Q̄00
                nie = Q̄11 .- Q̄10
                te = nde .+ nie
            elseif binary_a
                # Full two-stage EIF for static binary arms and empty moc. The
                # H_am mediator-stage score is required by the target functional.
                ic10 = eif_psi_interventional(Q̄10, Q_a1_M, Q_obs, y_te, H1, H0, ρ0)
                ic00 = eif_psi_interventional(Q̄00, Q_a0_M, Q_obs, y_te, H0, H0, ρ0)
                ic11 = eif_psi_interventional(Q̄11, Q_a1_M, Q_obs, y_te, H1, H1, ρ1)
                parts = decompose_mediation_eif(ic10, ic00, ic11)
                nde, nie, te = parts.nde, parts.nie, parts.te
                if estimator === :tmle
                    resid = y_te .- Q_obs
                    H_nde = H1 .* ρ0 .- H0 .* ρ0
                    H_nie = H1 .* (ρ1 .- ρ0)
                    d_nde = sum(abs2, H_nde)
                    d_nie = sum(abs2, H_nie)
                    if d_nde > 1e-12
                        ε_nde = clamp(sum(H_nde .* resid) / d_nde, -5.0, 5.0)
                        nde = (Q̄10 .- Q̄00) .+ ε_nde .* H_nde
                    end
                    if d_nie > 1e-12
                        ε_nie = clamp(sum(H_nie .* resid) / d_nie, -5.0, 5.0)
                        nie = (Q̄11 .- Q̄10) .+ ε_nie .* H_nie
                    end
                    te = nde .+ nie
                end
            else
                # Preserve the existing continuous-policy point estimator. Its
                # quantile-clamped policy does not meet the static-arm EIF contract.
                resid = y_te .- Q_obs
                zeros_h = zero.(H1)
                ic10 = eif_psi_interventional(Q̄10, Q_a1_M, Q_obs, y_te, H1, zeros_h, ρ0)
                ic00 = eif_psi_interventional(Q̄00, Q_a0_M, Q_obs, y_te, H0, zeros_h, ρ0)
                ic11 = eif_psi_interventional(Q̄11, Q_a1_M, Q_obs, y_te, H1, zeros_h, ρ1)
                parts = decompose_mediation_eif(ic10, ic00, ic11)
                nde, nie, te = parts.nde, parts.nie, parts.te
                if estimator === :tmle
                    H_nde = H1 .* ρ0 .- H0 .* ρ0
                    H_nie = H1 .* (ρ1 .- ρ0)
                    d_nde = sum(abs2, H_nde)
                    d_nie = sum(abs2, H_nie)
                    if d_nde > 1e-12
                        ε_nde = clamp(sum(H_nde .* resid) / d_nde, -5.0, 5.0)
                        nde = (Q̄10 .- Q̄00) .+ ε_nde .* H_nde
                    end
                    if d_nie > 1e-12
                        ε_nie = clamp(sum(H_nie .* resid) / d_nie, -5.0, 5.0)
                        nie = (Q̄11 .- Q̄10) .+ ε_nie .* H_nie
                    end
                    te = nde .+ nie
                end
            end
        end

        psi_nde[test_idx] = nde
        psi_nie[test_idx] = nie
        psi_te[test_idx] = te
    end

    return _summarise_mediation_influence(
        psi_nde, psi_nie, psi_te, ipcw_w, inference_status,
    )
end
