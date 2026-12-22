"""Finite mediator support. Plain integer columns retain the continuous route."""
function _is_categorical_mediator(column)
    T = Base.nonmissingtype(eltype(column))
    return T <: Union{AbstractString, AbstractChar, Symbol, Bool} ||
        (!(T <: Real) && DataFrames.DataAPI.refpool(column) !== nothing)
end

function _categorical_mediator(data, mediators, effect)
    columns = filter(m -> hasproperty(data, m) && _is_categorical_mediator(data[!, m]), mediators)
    isempty(columns) && return nothing
    effect isa InterventionalMediation || throw(ArgumentError(
        "categorical mediators are supported only for InterventionalMediation",
    ))
    length(mediators) == 1 || throw(ArgumentError(
        "categorical mediation requires exactly one mediator column",
    ))
    return only(columns)
end

function _categorical_mediator_estimator(estimator, moc; shift_grid = false)
    chosen = something(estimator, :plugin)
    chosen in (:plugin, :onestep) || throw(ArgumentError(
        "categorical mediation supports estimator=:plugin or :onestep",
    ))
    if chosen === :onestep && (shift_grid || !isempty(moc))
        throw(ArgumentError(
            "categorical mediator one-step estimation requires static treatment arms and empty moc; use estimator=:plugin",
        ))
    end
    return chosen
end

"""Preserve mediator levels through the shared missing-data handler."""
function _categorical_mediator_frame(data, mediator)
    mediator === nothing && return data
    column = data[!, mediator]
    Base.nonmissingtype(eltype(column)) <: AbstractString && return data
    labels = map(value -> ismissing(value) ? missing : string(value), column)
    length(unique(labels)) == length(unique(column)) || throw(ArgumentError(
        "categorical mediator levels must have distinct string labels",
    ))
    result = copy(data; copycols = false)
    result[!, mediator] = labels
    return result
end

function _categorical_mediator_table!(table, se = (;))
    metadata!(table, "mediator_support", :categorical; style = :note)
    if haskey(se, :categorical_overlap)
        metadata!(table, "categorical_overlap", se.categorical_overlap; style = :note)
    end
    return table
end

const _CATEGORICAL_OVERLAP_LIMITS = (
    min_training_count = 3,
    min_effective_sample_size = 10.0,
    min_mean_weight = 2 / 3,
    max_mean_weight = 3.0,
    max_squared_influence_share = 0.5,
)

const _CATEGORICAL_OVERLAP_WARNING_LIMITS = (
    max_squared_influence_share = 0.20,
    max_weight = 15.0,
    min_arm_ess_fraction = 0.50,
)

function _categorical_fold_support(a, labels, arms, levels, test_folds)
    arm_index = Dict(arm => i for (i, arm) in enumerate(arms))
    level_index = Dict(level => i for (i, level) in enumerate(levels))
    fold_counts = map(test_folds) do test_idx
        counts = zeros(Int, length(arms), length(levels))
        for i in test_idx
            j = get(arm_index, a[i], 0)
            j == 0 && continue
            counts[j, level_index[labels[i]]] += 1
        end
        return counts
    end
    totals = sum(fold_counts)
    return [totals - held_out for held_out in fold_counts]
end

function _categorical_weight_summary(weights)
    all(isfinite, weights) || return (
        effective_sample_size = 0.0,
        mean_weight = Inf,
        max_weight = Inf,
        ess_fraction = 0.0,
    )
    scale = maximum(weights)
    iszero(scale) && return (
        effective_sample_size = 0.0,
        mean_weight = 0.0,
        max_weight = 0.0,
        ess_fraction = 0.0,
    )
    scaled = weights ./ scale
    ess = sum(scaled)^2 / sum(abs2, scaled)
    n_active = count(!iszero, weights)
    return (
        effective_sample_size = ess,
        mean_weight = mean(scaled) * scale,
        max_weight = scale,
        ess_fraction = n_active == 0 ? 0.0 : ess / n_active,
    )
end

function _categorical_overlap_warning(weight_summary, influence_share, warning_limits)
    reasons = String[]
    max_share = maximum(values(influence_share))
    if max_share > warning_limits.max_squared_influence_share
        push!(reasons, string(
            "max_squared_influence_share=", round(max_share; digits = 3),
            " > ", warning_limits.max_squared_influence_share,
        ))
    end
    max_weight = maximum(w -> w.max_weight, values(weight_summary))
    if max_weight > warning_limits.max_weight
        push!(reasons, string(
            "max_weight=", round(max_weight; digits = 2),
            " > ", warning_limits.max_weight,
        ))
    end
    min_ess_frac = min(weight_summary.reference.ess_fraction, weight_summary.active.ess_fraction)
    if min_ess_frac < warning_limits.min_arm_ess_fraction
        push!(reasons, string(
            "min_arm_ess_fraction=", round(min_ess_frac; digits = 3),
            " < ", warning_limits.min_arm_ess_fraction,
        ))
    end
    isempty(reasons) && return (weak_conditional_overlap = false, warning_reason = nothing)
    return (
        weak_conditional_overlap = true,
        warning_reason = "Weak conditional overlap (" * join(reasons, "; ") * ").",
    )
end

function _categorical_influence_share(score)
    all(isfinite, score) || return Inf
    scale = maximum(abs, score)
    iszero(scale) && return 0.0
    scaled = score ./ scale
    centred = scaled .- mean(scaled)
    total = sum(abs2, centred)
    return iszero(total) ? 0.0 : maximum(abs2, centred) / total
end

function _categorical_overlap_result(scores, ipcw_w, status, diagnostics)
    if status === :insufficient_overlap
        unavailable = (nde = NaN, nie = NaN, te = NaN)
        influence = map(score -> fill(NaN, length(score)), scores)
        return unavailable, merge(unavailable, (inference_status = status,
                                                categorical_overlap = diagnostics)), influence
    end
    est, se, ic = _summarise_mediation_influence(values(scores)..., ipcw_w, status)
    return est, merge(se, (categorical_overlap = diagnostics,)), ic
end

"""Integrate predictions over independent Gaussian intermediate confounders."""
function _categorical_marginalise_z(predict, frames, moc, models, σ, schema, n_mc, rng)
    centres = map(frames) do frame
        [predict_super_learner(model, design_matrix(schema, frame)) for model in models]
    end
    work = map(copy, frames)
    for (frame, μ) in zip(work, centres), (z, mean_z) in zip(moc, μ)
        frame[!, z] = mean_z
    end
    n_mc == 1 && return map(predict, work)
    sums = map(frame -> zero(predict(frame)), work)
    for _ in 1:n_mc
        noise = [sd .* randn(rng, nrow(first(frames))) for sd in σ]
        for sign in (1, -1), k in eachindex(work)
            for j in eachindex(moc)
                work[k][!, moc[j]] = centres[k][j] .+ sign .* noise[j]
            end
            sums[k] .+= predict(work[k])
        end
    end
    return map(total -> total ./ (2 * n_mc), sums)
end

"""Cross-fitted interventional mediation summed over the categorical support."""
function _interventional_effects_categorical_m(
    df::DataFrame, outcome, trt, covar, mediator, a0, a1, folds, rng;
    learners, n_mc, estimator, moc, ipcw_w, weight_truncation,
)
    n = nrow(df)
    n > 1 || throw(ArgumentError("categorical mediation requires at least two complete rows"))
    n_mc >= 1 || throw(ArgumentError("n_mc must be positive"))
    a = df[!, trt]
    ipcw_w === nothing && (ipcw_w = ones(n))
    factor_a = eltype(a) <: AbstractString
    a = factor_a ? a : Float64.(a)
    if factor_a && estimator === :plugin
        all(in(Set(a)), Iterators.flatten((a0, a1))) || throw(ArgumentError(
            "categorical mediation treatment policies must assign observed levels",
        ))
    end
    status = _mediation_inference_status(
        a0, a1; estimator = estimator, moc = moc, ipcw_w = ipcw_w,
        observed_treatment = a, factor_treatment = factor_a,
        binary_treatment = !factor_a && all(in((0.0, 1.0)), a),
        weight_truncation = weight_truncation,
    )
    if estimator === :onestep &&
       status ∉ (:available, :truncated_weights, :trivial, :unsupported_positivity)
        throw(ArgumentError(
            "categorical mediator one-step estimation requires supported static binary or factor arms and uniform weights; got $status",
        ))
    end
    if !weight_truncation && estimator !== :onestep
        throw(ArgumentError("weight_truncation=false requires estimator=:onestep"))
    end
    nde, nie, te = zeros(n), zeros(n), zeros(n)
    status === :trivial && return _summarise_mediation_influence(nde, nie, te, ipcw_w, status)

    data = copy(df)
    data[!, trt] = a
    labels = data[!, mediator]
    levels = sort!(unique(labels))
    test_folds = crossfit_indices(n, min(n, folds), rng)
    scores = (; nde, nie, te)
    if estimator === :onestep
        arms = (first(a0), first(a1))
        counts = _categorical_fold_support(a, labels, arms, levels, test_folds)
        limits = _CATEGORICAL_OVERLAP_LIMITS
        diagnostics = (;
            arms, mediator_levels = levels, training_counts = counts, limits,
            weights = nothing, squared_influence_share = nothing, reason = :none,
            weak_conditional_overlap = false, warning_reason = nothing,
        )
        if any(count -> minimum(count) < limits.min_training_count, counts)
            return _categorical_overlap_result(
                scores, ipcw_w, :insufficient_overlap,
                merge(diagnostics, (reason = :sparse_training_cells,)),
            )
        end
        weights = (reference = zeros(n), active = zeros(n), cross_arm = zeros(n))
    end
    baseline = CausalTargeted.fit_covariate_schema(data, covar)
    parents = unique(vcat([trt], covar))
    schema_z = CausalTargeted.fit_covariate_schema(data, parents)
    schema_m = CausalTargeted.fit_covariate_schema(data, unique(vcat(parents, moc)))
    schema_y = CausalTargeted.fit_covariate_schema(data, unique(vcat(parents, moc, [mediator])))
    W = CausalTargeted.transform_covariates(baseline, data)
    y = Float64.(data[!, outcome])
    level_index = Dict(level => k for (k, level) in enumerate(levels))

    for test_idx in test_folds
        train_idx = CausalTargeted.MediationSPI.complement_indices(n, test_idx)
        train, block = data[train_idx, :], data[test_idx, :]
        labels_train = train[!, mediator]
        if estimator === :plugin
            length(unique(labels_train)) == length(levels) || throw(ArgumentError(
                "every observed level of categorical mediator :$mediator must occur in each training fold",
            ))
        end
        if factor_a && estimator === :plugin
            fold_levels = Set(train[!, trt])
            all(in(fold_levels), Iterators.flatten((a0[test_idx], a1[test_idx]))) ||
                throw(ArgumentError("a treatment policy level is absent from the training fold"))
        end
        fit_y = fit_super_learner(design_matrix(schema_y, train), y[train_idx]; learners, rng)
        fit_m = if length(levels) == 1
            nothing
        else
            fit_super_learner(
                design_matrix(schema_m, train), labels_train;
                learners, rng, family = :multinomial, levels,
            )
        end
        predict_p(frame) = fit_m === nothing ? ones(nrow(frame), 1) :
            predict_super_learner(fit_m, design_matrix(schema_m, frame))
        function predict_q(frame)
            cf = copy(frame)
            return mapreduce(hcat, levels) do level
                cf[!, mediator] = fill(level, nrow(cf))
                reshape(predict_super_learner(fit_y, design_matrix(schema_y, cf)), :, 1)
            end
        end
        frames = (
            CausalTargeted.MediationSPI.counterfactual_frame(block, trt, a0[test_idx]),
            CausalTargeted.MediationSPI.counterfactual_frame(block, trt, a1[test_idx]),
        )
        if isempty(moc)
            P0, P1 = map(predict_p, frames)
            Q0, Q1 = map(predict_q, frames)
        else
            X_z = design_matrix(schema_z, train)
            z = [Float64.(train[!, column]) for column in moc]
            models = [fit_super_learner(X_z, values; learners, rng) for values in z]
            σ = [robust_residual_sd(values .- predict_super_learner(model, X_z))
                for (values, model) in zip(z, models)]
            P0, P1 = _categorical_marginalise_z(predict_p, frames, moc, models, σ, schema_z, n_mc, rng)
            Q0, Q1 = _categorical_marginalise_z(predict_q, frames, moc, models, σ, schema_z, n_mc, rng)
        end
        ψ00 = vec(sum(Q0 .* P0; dims = 2))
        ψ10 = vec(sum(Q1 .* P0; dims = 2))
        ψ11 = vec(sum(Q1 .* P1; dims = 2))
        if estimator === :onestep
            H0, H1 = _static_factor_arm_ratios(
                a, first(a0), first(a1), W, train_idx, test_idx, rng; trunc = nothing,
            )
            observed = [CartesianIndex(i, level_index[value]) for (i, value) in enumerate(block[!, mediator])]
            Q_obs = predict_super_learner(fit_y, design_matrix(schema_y, block))
            # Only the (active outcome, reference mediator) score uses a cross-arm ratio.
            active = findall(!iszero, H1)
            ρ0 = ones(length(test_idx))
            cells = observed[active]
            ρ0[active] .= P0[cells] ./ P1[cells]
            weights.reference[test_idx] = H0
            weights.active[test_idx] = H1
            weights.cross_arm[test_idx] = H1 .* ρ0
            if weight_truncation
                H0, H1 = min.(H0, 10.0), min.(H1, 10.0)
                ρ0 = min.(ρ0, 5.0)
            end
            same_arm_ratio = ones(length(test_idx))
            y_obs = y[test_idx]
            ψ00 = eif_psi_interventional(ψ00, Q0[observed], Q_obs, y_obs, H0, H0, same_arm_ratio)
            ψ10 = eif_psi_interventional(ψ10, Q1[observed], Q_obs, y_obs, H1, H0, ρ0)
            ψ11 = eif_psi_interventional(ψ11, Q1[observed], Q_obs, y_obs, H1, H1, same_arm_ratio)
        end
        nde[test_idx] = ψ10 .- ψ00
        nie[test_idx] = ψ11 .- ψ10
        te[test_idx] = ψ11 .- ψ00
    end
    if estimator === :onestep
        weight_summary = map(_categorical_weight_summary, weights)
        influence_share = map(_categorical_influence_share, scores)
        reason = if any(w -> w.effective_sample_size < limits.min_effective_sample_size ||
                             !(limits.min_mean_weight <= w.mean_weight <= limits.max_mean_weight),
                        values(weight_summary))
            :unstable_weights
        elseif any(>(limits.max_squared_influence_share), values(influence_share))
            :concentrated_influence
        else
            :none
        end
        warning = _categorical_overlap_warning(
            weight_summary, influence_share, _CATEGORICAL_OVERLAP_WARNING_LIMITS,
        )
        diagnostics = merge(diagnostics, (; weights = weight_summary,
            squared_influence_share = influence_share, reason), warning)
        return _categorical_overlap_result(
            scores, ipcw_w, reason === :none ? status : :insufficient_overlap, diagnostics,
        )
    end
    return _summarise_mediation_influence(nde, nie, te, ipcw_w, status)
end
