"""Unified `run_mediation` driver and scalar API."""

using Base.Threads

"""
    run_mediation(spec, data; folds, learners, estimator, deltas, n_mc, kwargs...) -> MediationResult

Canonical mediation entry point. Dispatches on `spec.effect` and returns a
[`MediationResult`](@ref) whose `table` is the δ-grid from
[`run_mediation_grid`](@ref).

# Keyword arguments

- `estimator`: `:plugin`, `:onestep`, or `:tmle`; omitted selects `:plugin`
  for `ControlledDirect` and categorical mediators, and `:onestep` otherwise
- `deltas`: MTP shift grid (defaults to CausalTargeted `default_deltas()`)
- `n_mc`: nested mediator Monte Carlo draws per unit (default `32`)
- `folds`, `learners`, `parallel`, `cache_nuisances`: Super Learner / cross-fit controls from CausalTargeted

Natural effects with nonempty `spec.moc` are refused by
[`assert_natural_admissible!`](@ref). Discrete recode policies skip the δ-grid
and return a one-contrast table (`delta = NaN`).

Non-null categorical one-step contrasts include `diagnostics.categorical_overlap`.
A failed overlap screen gives `:insufficient_overlap` and withholds the decomposition.
"""
function run_mediation(
    spec::MediationSpec,
    data::DataFrame;
    folds = mtp_settings().folds,
    learners = DEFAULT_SL_LEARNERS,
    estimator::Union{Nothing, Symbol} = nothing,
    deltas = nothing,
    n_mc::Int = 32,
    rng::AbstractRNG = StableRNG(42),
    parallel::Bool = nthreads() > 1,
    cache_nuisances::Bool = true,
    kwargs...,
)
    assert_natural_admissible!(spec)
    assert_moc_for_ri!(spec)
    _reject_recanting_twin(spec.effect)
    mediator = _categorical_mediator(data, spec.mediators, spec.effect)
    estimator = if mediator === nothing
        _resolve_mediation_estimator(spec.effect, estimator, spec.moc)
    else
        _categorical_mediator_estimator(estimator, spec.moc; shift_grid = !_discrete_spec(spec))
    end
    if _discrete_spec(spec)
        return _run_mediation_discrete(
            spec, data;
            folds = folds, learners = learners, estimator = estimator,
            n_mc = n_mc, rng = rng, kwargs...,
        )
    end

    baseline_shift = spec.policy_d0 isa TrialShiftPolicy ? spec.policy_d0.shift : 0.0
    δs = if deltas !== nothing
        deltas
    elseif spec.policy_d0 isa TrialShiftPolicy
        [spec.policy_d1.shift - spec.policy_d0.shift]
    else
        default_deltas()
    end
    table = run_mediation_grid(
        data, spec.treatment, spec.outcome;
        covar = spec.covariates,
        mediators = spec.mediators,
        moc = spec.moc,
        deltas = δs,
        folds = folds,
        learners = learners,
        estimator = estimator,
        n_mc = n_mc,
        rng = rng,
        parallel = parallel,
        cache_nuisances = cache_nuisances,
        effect = spec.effect,
        lower_q = spec.policy_d0.lower_q,
        upper_q = spec.policy_d0.upper_q,
        shift_scale = spec.policy_d0.scale,
        baseline_shift = baseline_shift,
        kwargs...,
    )
    est, se, ic = _summarise_grid(table)
    miss_meta = try
        missingness_metadata(table)
    catch
        (strategy = :unknown, rung = :L2, time_indexed = false)
    end
    scales = _sensitivity_scales(spec, data, table)
    scale_diag = scales === nothing ? NamedTuple() : scales
    return MediationResult(
        spec, est, se, ic,
        merge((
            n_mc = n_mc,
            estimator = estimator,
            n_rows = nrow(table),
            missingness = miss_meta,
            inference_status = se.inference_status,
        ), scale_diag),
        table,
    )
end

"""
    _run_mediation_discrete(spec, data; folds, learners, estimator, n_mc, rng, ...) -> MediationResult

Discrete-treatment mediation: `spec` must carry `CausalTargeted.DiscreteTreatmentPolicy` arms on
`policy_d0` and `policy_d1`. The treatment column is coerced to `String` levels,
`CausalTargeted.apply_discrete_policy` builds counterfactual arms, and `_interventional_effects_discrete_a`
estimates TE / NDE / NIE with classification-style density ratios. Requires non-empty `spec.mediators` and
a categorical `spec.treatment`; a continuous `treatment` column is an error.
"""
function _run_mediation_discrete(
    spec::MediationSpec,
    data::DataFrame;
    folds,
    learners,
    estimator::Symbol,
    n_mc::Int,
    rng::AbstractRNG,
    handle_missing::Symbol = :drop,
    weight_truncation::Bool = true,
    kwargs...,
)
    trt = spec.treatment
    kind = _treatment_column_kind(data[!, trt])
    if kind === :continuous
        throw(ArgumentError(
            "mediation does not mix continuous and categorical treatments; " *
            "DiscreteTreatmentPolicy requires a categorical :$trt " *
            "(String or Integer codes), not a continuous column",
        ))
    end
    if kind === :other
        throw(ArgumentError(
            "treatment :$trt has unsupported eltype $(eltype(data[!, trt])) for DiscreteTreatmentPolicy",
        ))
    end
    isempty(spec.mediators) && throw(ArgumentError("categorical-A mediation requires mediators"))

    all_cols = unique(vcat(spec.covariates, spec.mediators, spec.moc, [trt]))
    mediator = _categorical_mediator(data, spec.mediators, spec.effect)
    miss = handle_missing_data(
        _categorical_mediator_frame(data, mediator), spec.outcome, all_cols, handle_missing;
        rng = rng, rung = :L2, time_indexed = false,
    )
    df, ipcw_w, extra_cols = miss
    covar = isempty(extra_cols) ? copy(spec.covariates) : unique(vcat(spec.covariates, extra_cols))
    covar = columns_present(df, covar)
    mediators = columns_present(df, spec.mediators)
    moc = columns_present(df, spec.moc)
    df = copy(df)
    df[!, trt] = string.(CausalTargeted.MediationSPI.factorise_treatment(df[!, trt]))
    a = collect(df[!, trt])
    covar_schema = CausalTargeted.fit_covariate_schema(df, covar)
    W = Matrix{Float64}(CausalTargeted.MediationSPI.covariate_matrix(covar_schema, df))
    a0 = string.(apply_discrete_policy(a, W, spec.policy_d0))
    a1 = string.(apply_discrete_policy(a, W, spec.policy_d1))
    df[!, trt] = a
    pos = discrete_positivity(a, a1)
    estimate = mediator === nothing ? _interventional_effects_discrete_a :
        _interventional_effects_categorical_m
    est, se, ic = estimate(
        df, spec.outcome, trt, covar, mediator === nothing ? mediators : mediator, a0, a1, folds, rng;
        learners = learners, n_mc = n_mc, estimator = estimator, moc = moc,
        ipcw_w = ipcw_w, weight_truncation = weight_truncation,
    )
    table = _discrete_mediation_table(est, se; positivity = pos)
    mediator === nothing || _categorical_mediator_table!(table, se)
    attach_missingness_metadata!(table, miss.meta)
    scales = _sensitivity_scales(spec, data, table)
    scale_diag = scales === nothing ? NamedTuple() : scales
    overlap_diag = if haskey(se, :categorical_overlap)
        overlap = (categorical_overlap = se.categorical_overlap,)
        se = (nde = se.nde, nie = se.nie, te = se.te, inference_status = se.inference_status)
        overlap
    else
        NamedTuple()
    end
    return MediationResult(
        spec, est, se, ic,
        merge((
            n_mc = n_mc,
            estimator = estimator,
            n_rows = nrow(table),
            density_ratio = estimator === :plugin && mediator !== nothing ? :none : :classification,
            positivity = pos,
            missingness = miss.meta,
            inference_status = se.inference_status,
        ), scale_diag, overlap_diag),
        table,
    )
end

"""
    _summarise_grid(table) -> (est, se, ic)

Reduce a mediation δ-grid `table` to scalar NDE / NIE / TE point estimates and standard errors
for `MediationResult`. Preferentially keeps rows at the smallest non-zero `delta` (or all
rows when every `delta` is `NaN`, as for discrete contrasts). Sets SEs to `NaN` when inference
status mixes across rows.
"""
function _summarise_grid(table::DataFrame)
    delta = _summary_delta(table)
    function get_est(lab)
        i = findfirst(eachindex(table.estimand)) do i
            (delta === nothing || table.delta[i] == delta) && string(table.estimand[i]) == lab
        end
        return isnothing(i) ? (NaN, NaN) : (Float64(table.est[i]), Float64(table.se[i]))
    end
    nde, nde_se = get_est("NDE")
    nie, nie_se = get_est("NIE")
    te, te_se = get_est("TE")
    est = (nde = nde, nie = nie, te = te)
    status = if :inference_status in propertynames(table)
        codes = unique(Symbol.(table.inference_status))
        length(codes) == 1 ? only(codes) : :mixed
    else
        :unsupported_inference
    end
    if status === :mixed
        nde_se = nie_se = te_se = NaN
    end
    se = (nde = nde_se, nie = nie_se, te = te_se, inference_status = status)
    ic = (nde = Float64[], nie = Float64[], te = Float64[])
    return est, se, ic
end

"""
    _result_table(est, se) -> DataFrame

Build a three-row summary `DataFrame` (`effect`, `estimate`, `se`, `lower`, `upper`,
`inference_status`) from mediation effect named tuples, using a Wald interval on each component.
"""
function _result_table(est, se)
    rows = Dict{String, Any}[]
    for lab in keys(est)
        e = getfield(est, lab)
        s = haskey(se, lab) ? getfield(se, lab) : NaN
        lwr, upr = wald_ci(e, s)
        push!(rows, Dict(
            "effect" => uppercase(string(lab)),
            "estimate" => e,
            "se" => s,
            "lower" => lwr,
            "upper" => upr,
            "inference_status" => string(get(se, :inference_status, :unsupported_inference)),
        ))
    end
    return DataFrame(rows)
end

"""
    run_mediation_scalar(data, trt, outcome; mediators, covar, moc, kwargs...) -> DataFrame

Binary contrast `d0=0` vs `d1=1` with NDE / NIE / TE rows.
The omitted estimator selects `:plugin` for `ControlledDirect` or a categorical
mediator, and `:onestep` otherwise. Plug-in rows have NaN SE and confidence limits
for non-null contrasts.

`weight_truncation=true` (default) retains the configured propensity and
mediator-ratio caps; capped static-arm fits report unavailable EIF inference.
Set it to `false` for uncapped static binary or factor-arm one-step inference.
The opt-out errors for non-static treatment policies and unsupported estimators.
Categorical one-step fits report `"insufficient_overlap"` with unavailable
estimates and intervals when the overlap screen fails. Inspect
`metadata(table, "categorical_overlap")` for details on non-null one-step fits.
"""
function run_mediation_scalar(
    data::DataFrame,
    trt::Symbol,
    outcome::Symbol;
    mediators::Vector{Symbol},
    covar::Vector{Symbol},
    moc::Vector{Symbol} = Symbol[],
    folds::Int = mtp_settings().folds,
    epochs::Int = 1,
    learners = DEFAULT_SL_LEARNERS,
    n_mc::Int = 32,
    estimator::Union{Nothing, Symbol} = nothing,
    effect::MediationEffect = InterventionalMediation(),
    rng = StableRNG(42),
    handle_missing::Symbol = :drop,
    weight_truncation::Bool = true,
)
    _reject_recanting_twin(effect)
    mediator = _categorical_mediator(data, mediators, effect)
    estimator = mediator === nothing ? _resolve_mediation_estimator(effect, estimator, moc) :
        _categorical_mediator_estimator(estimator, moc)
    all_cols = unique(vcat(covar, mediators, moc, [trt]))
    miss = handle_missing_data(
        _categorical_mediator_frame(data, mediator), outcome, all_cols, handle_missing;
        rng = rng, rung = :L2, time_indexed = false,
    )
    df, ipcw_w, extra_cols = miss
    if !isempty(extra_cols)
        covar = unique(vcat(covar, extra_cols))
    end
    covar = columns_present(df, covar)
    mediators = columns_present(df, mediators)
    moc = columns_present(df, moc)
    n = nrow(df)
    a0 = zeros(n)
    a1 = ones(n)
    est, se, _ = _effects_dispatch(
        effect, df, outcome, trt, covar, mediators, a0, a1, folds, rng;
        learners = learners,
        n_mc = n_mc,
        estimator = estimator,
        moc = moc,
        epochs = epochs,
        ipcw_w = ipcw_w,
        weight_truncation = weight_truncation,
    )
    table = _result_table(est, se)
    mediator === nothing || _categorical_mediator_table!(table, se)
    attach_missingness_metadata!(table, miss.meta)
    return table
end
