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

_categorical_mediator_table!(table) = metadata!(
    table, "mediator_support", :categorical; style = :note,
)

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
    if factor_a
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
    if estimator === :onestep && status ∉ (:available, :truncated_weights, :trivial)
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
    baseline = CausalTargeted.fit_covariate_schema(data, covar)
    parents = unique(vcat([trt], covar))
    schema_z = CausalTargeted.fit_covariate_schema(data, parents)
    schema_m = CausalTargeted.fit_covariate_schema(data, unique(vcat(parents, moc)))
    schema_y = CausalTargeted.fit_covariate_schema(data, unique(vcat(parents, moc, [mediator])))
    W = CausalTargeted.transform_covariates(baseline, data)
    y = Float64.(data[!, outcome])
    level_index = Dict(level => k for (k, level) in enumerate(levels))

    for test_idx in crossfit_indices(n, folds, rng)
        train_idx = CausalTargeted.MediationSPI.complement_indices(n, test_idx)
        train, block = data[train_idx, :], data[test_idx, :]
        labels_train = train[!, mediator]
        length(unique(labels_train)) == length(levels) || throw(ArgumentError(
            "every observed level of categorical mediator :$mediator must occur in each training fold",
        ))
        if factor_a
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
                a, first(a0), first(a1), W, train_idx, test_idx, rng;
                trunc = weight_truncation ? 10.0 : nothing,
            )
            observed = [CartesianIndex(i, level_index[value]) for (i, value) in enumerate(block[!, mediator])]
            Q_obs = predict_super_learner(fit_y, design_matrix(schema_y, block))
            p_obs = predict_p(block)[observed]
            ρ0, ρ1 = P0[observed] ./ p_obs, P1[observed] ./ p_obs
            if weight_truncation
                ρ0, ρ1 = min.(ρ0, 5.0), min.(ρ1, 5.0)
            end
            y_obs = y[test_idx]
            ψ00 = eif_psi_interventional(ψ00, Q0[observed], Q_obs, y_obs, H0, H0, ρ0)
            ψ10 = eif_psi_interventional(ψ10, Q1[observed], Q_obs, y_obs, H1, H0, ρ0)
            ψ11 = eif_psi_interventional(ψ11, Q1[observed], Q_obs, y_obs, H1, H1, ρ1)
        end
        nde[test_idx] = ψ10 .- ψ00
        nie[test_idx] = ψ11 .- ψ10
        te[test_idx] = ψ11 .- ψ00
    end
    return _summarise_mediation_influence(nde, nie, te, ipcw_w, status)
end
