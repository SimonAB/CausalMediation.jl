"""δ-grid interventional mediation (MTP / binary)."""

using Base.Threads
using Logging

"""
    run_mediation_grid(data, trt, outcome; covar, mediators, moc, deltas, estimator, effect, kwargs...) -> DataFrame

Mediation δ-grid as a `DataFrame` (rows for TE / NDE / NIE × δ × stratum).
Supports optional `moc` intermediate confounders and
`estimator ∈ (:plugin, :onestep, :tmle)`. The omitted estimator selects
`:plugin` for `ControlledDirect` or a categorical mediator and `:onestep`
otherwise. Controlled direct
effects with nonempty `moc` or explicit `:onestep` / `:tmle` are refused.

Prefer [`run_mediation`](@ref) with a [`MediationSpec`](@ref) when you already
have an identification certificate. Pass `effect` to select natural / organic /
RT / controlled-direct families (default `InterventionalMediation()`).

`weight_truncation=true` (default) retains the configured propensity and
mediator-ratio caps; capped static-arm fits report unavailable EIF inference.
Set it to `false` only for uncapped static binary or factor-arm one-step
inference. This δ-grid uses non-static policies and rejects that opt-out.
"""
function run_mediation_grid(
    data::DataFrame,
    trt::Symbol,
    outcome::Symbol;
    covar::Vector{Symbol},
    mediators::Vector{Symbol},
    moc::Vector{Symbol} = Symbol[],
    deltas = default_deltas(),
    lower_q = mtp_settings().lower_q,
    upper_q = mtp_settings().upper_q,
    folds = mtp_settings().folds,
    epochs::Int = 1,
    stratify_by = resolved_stratify_by(),
    shift_scale = mtp_settings().shift_scale,
    learners = DEFAULT_SL_LEARNERS,
    n_mc::Int = 32,
    estimator::Union{Nothing, Symbol} = nothing,
    rng::AbstractRNG = StableRNG(42),
    parallel::Bool = nthreads() > 1,
    cache_nuisances::Bool = true,
    positivity::Bool = false,
    handle_missing::Symbol = :drop,
    effect::MediationEffect = InterventionalMediation(),
    weight_truncation::Bool = true,
    baseline_shift::Real = 0.0,
)
    _reject_recanting_twin(effect)
    mediator = _categorical_mediator(data, mediators, effect)
    estimator = mediator === nothing ? _resolve_mediation_estimator(effect, estimator, moc) :
        _categorical_mediator_estimator(estimator, moc; shift_grid = true)
    weight_truncation || throw(ArgumentError(
        "weight_truncation=false is limited to static binary or factor-arm mediation; " *
        "run_mediation_grid uses non-static treatment policies",
    ))
    all_cols = unique(vcat(covar, mediators, moc, [trt]))
    miss = handle_missing_data(
        _categorical_mediator_frame(data, mediator), outcome, all_cols, handle_missing;
        rng = rng, rung = :L2, time_indexed = false,
    )
    data_clean, ipcw_w, extra_cols = miss
    if !isempty(extra_cols)
        covar = unique(vcat(covar, extra_cols))
    end
    kind = _treatment_column_kind(data_clean[!, trt])
    if kind === :factor
        throw(ArgumentError(
            "run_mediation_grid expects a numeric treatment; " *
            "categorical :$trt requires MediationSpec with DiscreteTreatmentPolicy on both arms",
        ))
    end
    df = make_analysis_strata(data_clean, stratify_by)
    pooled = stratify_by !== nothing
    covar = columns_present(df, unique(vcat(covar, pooled ? [stratify_by] : Symbol[])))
    covar = [c for c in covar if c != trt && !(c in moc) && !(c in mediators)]
    mediators = columns_present(df, mediators)
    moc = columns_present(df, moc)
    a = Float64.(df[!, trt])
    sd_a = std(a)
    L, U = exposure_bounds(a, lower_q, upper_q)
    base_shift = Float64(baseline_shift)
    a_nat = apply_shift_policy(a, base_shift, L, U)

    use_sparse_learners = sparse_exposure_diagnostic(a).sparse &&
        Base.get_extension(CausalTargeted, :CausalTargetedEvoTreesExt) !== nothing
    eff_learners = use_sparse_learners ? (:evotree, :mean) : learners

    fold_cache = cache_nuisances && mediator === nothing ? build_mediation_fold_cache(
        df, outcome, trt, covar, mediators, folds, rng; learners = eff_learners, moc = moc,
    ) : nothing

    strata = get_target_strata(df)
    jobs = CausalTargeted.MediationSPI.parallel_delta_jobs(deltas, strata)
    base_seed = CausalTargeted.MediationSPI.rng_base_seed(rng)
    n_jobs = count(d -> !isapprox(d, 0; atol = 1e-12), first.(jobs))

    _run_job = let cov = covar, meds = mediators, mc = moc, fc = fold_cache, lrn = eff_learners
        function(j)
            d, stratum = jobs[j]
            local_rng = CausalTargeted.MediationSPI.job_rng(base_seed, j, stratum, d)
            return _mediation_delta_job(
                d, stratum, df, outcome, trt, cov, meds, mc, a, a_nat, sd_a,
                L, U, lower_q, upper_q, shift_scale, stratify_by, pooled,
                folds, epochs, local_rng, fc, lrn, n_mc, estimator, effect, j, n_jobs,
                ipcw_w,
                weight_truncation,
                base_shift,
            )
        end
    end

    job_rows = Vector{Vector{NamedTuple}}(undef, length(jobs))
    if parallel && nthreads() > 1
        @threads for j in eachindex(jobs)
            job_rows[j] = _run_job(j)
        end
    else
        for j in eachindex(jobs)
            job_rows[j] = _run_job(j)
        end
    end

    rows = NamedTuple[]
    for jr in job_rows
        append!(rows, jr)
    end

    out = DataFrame(rows)
    mediator === nothing || _categorical_mediator_table!(out)
    if positivity
        rep = positivity_report(
            data, trt;
            deltas = deltas, stratify_by = stratify_by,
            lower_q = lower_q, upper_q = upper_q, shift_scale = shift_scale,
        )
        attach_positivity_summary!(out, rep)
    end
    attach_missingness_metadata!(out, miss.meta)
    return out
end

"""
    _mediation_delta_job(d, stratum, df, outcome, trt, ...; ...) -> Vector{NamedTuple}

Single (δ, stratum) job for [`run_mediation_grid`](@ref): restrict to `stratum`, build shift diagnostics,
apply the requested MTP shift, call `_effects_dispatch`, and return three named tuples
(NDE, NIE, TE) or trivial / unsupported / failure rows. When stratification pools strata, estimates are
divided by the stratum mass (`scale_by`) so pooled entries are population means.
"""
function _mediation_delta_job(
    d::Float64,
    stratum::String,
    df::DataFrame,
    outcome::Symbol,
    trt::Symbol,
    covar::Vector{Symbol},
    mediators::Vector{Symbol},
    moc::Vector{Symbol},
    a::Vector{Float64},
    a_nat::Vector{Float64},
    sd_a::Float64,
    L::Real,
    U::Real,
    lower_q::Real,
    upper_q::Real,
    shift_scale,
    stratify_by,
    pooled::Bool,
    folds::Int,
    epochs::Int,
    rng::AbstractRNG,
    fold_cache,
    learners,
    n_mc::Int,
    estimator::Symbol,
    effect::MediationEffect,
    job_i::Int,
    n_jobs::Int,
    ipcw_w::AbstractVector{<:Real},
    weight_truncation::Bool,
    baseline_shift::Float64 = 0.0,
)
    stratum_mask = BitVector(string.(df.STRAT) .== stratum)
    scale_by = pooled ? mean(stratum_mask) : 1.0
    diag = support_diagnostics(
        df, trt, stratum, stratify_by, lower_q, upper_q, d, shift_scale;
        min_stratum_n = mtp_settings().min_stratum_n,
        max_stratum_clamp_prop = mtp_settings().max_stratum_clamp_prop,
        min_shift_retention = mtp_settings().min_shift_retention,
    )
    if isapprox(d, 0; atol = 1e-12)
        return [
            _mediation_row(
                d, lab, 0.0, 0.0, 0.0, 0.0, diag, lower_q, upper_q, sd_a;
                stratum = stratum, inference_status = "trivial",
            )
            for lab in ("NDE", "NIE", "TE")
        ]
    end
    @info "mediation grid" trt outcome stratum delta = d progress = "$job_i/$n_jobs" n_mc estimator
    req = diag.requested_shift
    if !isfinite(req)
        return [
            _mediation_row(
                d, lab, NaN, NaN, NaN, NaN, diag, lower_q, upper_q, sd_a;
                stratum = stratum, inference_status = "unsupported_policy",
            )
            for lab in ("NDE", "NIE", "TE")
        ]
    end
    shift1 = baseline_shift + req
    a_shift = apply_shift_policy(a, shift1, L, U; stratum_mask = pooled ? stratum_mask : nothing)
    add_diag = CausalTargeted.additive_clamp_diagnostics(
        pooled ? a[stratum_mask] : a, shift1, L, U,
    )
    try
        est, se, _ = _effects_dispatch(
            effect, df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = learners,
            n_mc = n_mc,
            estimator = estimator,
            moc = moc,
            L = L,
            U = U,
            shift = shift1,
            baseline_shift = baseline_shift,
            fold_cache = fold_cache,
            epochs = epochs,
            ipcw_w = ipcw_w,
            weight_truncation = weight_truncation,
        )
        rows = NamedTuple[]
        labs = if haskey(est, :path_direct)
            (("NDE", est.path_direct, se.path_direct),
             ("NIE", est.path_indirect, se.path_indirect),
             ("TE", est.te, se.te))
        else
            (("NDE", est.nde, se.nde), ("NIE", est.nie, se.nie), ("TE", est.te, se.te))
        end
        for (lab, e, s) in labs
            e_s = e / scale_by
            s_s = s / scale_by
            lwr, upr = wald_ci(e_s, s_s)
            push!(rows, _mediation_row(
                d, lab, e_s, s_s, lwr, upr, diag, lower_q, upper_q, sd_a;
                severity = add_diag.severity, clamp_rate = add_diag.clamp, stratum = stratum,
                inference_status = string(se.inference_status),
            ))
        end
        return rows
    catch
        return [
            _mediation_row(
                d, lab, NaN, NaN, NaN, NaN, diag, lower_q, upper_q, sd_a;
                stratum = stratum, inference_status = "estimation_failed",
            )
            for lab in ("NDE", "NIE", "TE")
        ]
    end
end

"""
    _mediation_row(d, lab, est, se, lwr, upr, diag, lower_q, upper_q, sd_a; ...) -> NamedTuple

One row of the mediation grid `DataFrame`: effect label, δ, Wald limits, clamp and support diagnostics,
quantile bounds, exposure SD, stratum, and `inference_status`. `clamp_rate` overrides clamp proportion
when additive clamp diagnostics supply it; otherwise `diag.stratum_clamp_prop` or `diag.global_clamp_prop` is used.
"""
function _mediation_row(d, lab, est, se, lwr, upr, diag, lower_q, upper_q, sd_a; severity = 0.0, clamp_rate = nothing, stratum = "full_population", inference_status = "available")
    clamp_v = Float64(
        clamp_rate === nothing ? coalesce(diag.stratum_clamp_prop, diag.global_clamp_prop, 0.0) : clamp_rate,
    )
    return (
        delta = Float64(d),
        estimand = string(lab),
        est = Float64(est),
        se = Float64(se),
        lwr = Float64(lwr),
        upr = Float64(upr),
        clamp = clamp_v,
        severity = Float64(severity),
        effective_shift = Float64(diag.effective_shift_mean),
        shift_retention = Float64(diag.shift_retention),
        lower_q = Float64(lower_q),
        upper_q = Float64(upper_q),
        sd_exposure = Float64(sd_a),
        support_status = string(diag.support_status),
        stratum = string(stratum),
        inference_status = string(inference_status),
    )
end

"""
    _effects_dispatch(effect, df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng; kwargs...)

Route `effect` (`Natural`, `Organic`, RT, `ControlledDirect`, or default interventional) to the matching
estimator implementation, resolving `estimator` with `_resolve_mediation_estimator`. `kwargs` typically
include `learners`, `n_mc`, `moc`, `L`, `U`, `shift`, `fold_cache`, `epochs`, and `ipcw_w`.
"""
function _effects_dispatch(
    effect::MediationEffect,
    df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
    kwargs...,
)
    kw = Dict{Symbol, Any}(pairs(kwargs))
    mediator = _categorical_mediator(df, mediators, effect)
    weight_truncation = get(kw, :weight_truncation, true)
    if mediator !== nothing
        moc = get(kw, :moc, Symbol[])
        estimator = _categorical_mediator_estimator(get(kw, :estimator, nothing), moc)
        return _interventional_effects_categorical_m(
            df, outcome, trt, covar, mediator, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            n_mc = get(kw, :n_mc, 32),
            estimator, moc, ipcw_w = get(kw, :ipcw_w, nothing), weight_truncation,
        )
    end
    chosen = _resolve_mediation_estimator(
        effect, get(kw, :estimator, nothing), get(kw, :moc, Symbol[]),
    )
    if !weight_truncation && !(effect isa InterventionalMediation || effect isa NaturalMediation)
        throw(ArgumentError("weight_truncation=false is supported only for static interventional or natural mediation"))
    end
    if effect isa NaturalMediation
        moc = get(kw, :moc, Symbol[])
        isempty(moc) || throw(ArgumentError("Natural effects require empty moc"))
        return _natural_effects(
            df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            n_mc = get(kw, :n_mc, 32),
            estimator = chosen,
            L = get(kw, :L, nothing),
            U = get(kw, :U, nothing),
            shift = get(kw, :shift, nothing),
            fold_cache = get(kw, :fold_cache, nothing),
            ipcw_w = get(kw, :ipcw_w, nothing),
            weight_truncation = weight_truncation,
        )
    elseif effect isa OrganicMediation
        return _without_mediation_inference(_organic_effects(
            df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            n_mc = get(kw, :n_mc, 32),
            estimator = chosen,
            moc = get(kw, :moc, Symbol[]),
            L = get(kw, :L, nothing),
            U = get(kw, :U, nothing),
            shift = get(kw, :shift, nothing),
            fold_cache = get(kw, :fold_cache, nothing),
            ipcw_w = get(kw, :ipcw_w, nothing),
        ), :unsupported_estimand)
    elseif effect isa RecantingTwinMediation
        return _without_mediation_inference(_recanting_twin_effects(
            df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            n_mc = get(kw, :n_mc, 32),
            estimator = chosen,
            moc = get(kw, :moc, Symbol[]),
            L = get(kw, :L, nothing),
            U = get(kw, :U, nothing),
            shift = get(kw, :shift, nothing),
            fold_cache = get(kw, :fold_cache, nothing),
            ipcw_w = get(kw, :ipcw_w, nothing),
        ), :unsupported_estimand)
    elseif effect isa ControlledDirect
        return _without_mediation_inference(_controlled_direct_effects(
            df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            m_fixed = effect.m,
            moc = get(kw, :moc, Symbol[]),
            estimator = chosen,
            L = get(kw, :L, nothing),
            U = get(kw, :U, nothing),
            shift = get(kw, :shift, nothing),
            ipcw_w = get(kw, :ipcw_w, nothing),
        ), :unsupported_estimand)
    else
        return _interventional_effects(
            df, outcome, trt, covar, mediators, a_nat, a_shift, folds, rng;
            learners = get(kw, :learners, DEFAULT_SL_LEARNERS),
            n_mc = get(kw, :n_mc, 32),
            estimator = chosen,
            moc = get(kw, :moc, Symbol[]),
            L = get(kw, :L, nothing),
            U = get(kw, :U, nothing),
            shift = get(kw, :shift, nothing),
            baseline_shift = get(kw, :baseline_shift, 0.0),
            fold_cache = get(kw, :fold_cache, nothing),
            epochs = get(kw, :epochs, 1),
            ipcw_w = get(kw, :ipcw_w, nothing),
            weight_truncation = weight_truncation,
        )
    end
end
