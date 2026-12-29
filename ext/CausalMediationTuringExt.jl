module CausalMediationTuringExt

import CausalMediation as CM
import MCMCDiagnosticTools as MDT
using Turing, LinearAlgebra, Random, Statistics, Distributions

include("collapsed.jl")

function _diagnose(name, values, n_chains)
    chains = reshape(values, :, n_chains)
    if !all(isfinite, chains) || any(allequal, eachcol(chains)) || size(chains, 1) < 10
        return (; name, rhat = NaN, bulk_ess = NaN, tail_ess = NaN, mcse = NaN, passed = false)
    end
    rhat = MDT.rhat(chains; kind = :rank)
    bulk_ess = MDT.ess(chains; kind = :bulk)
    tail_ess = MDT.ess(chains; kind = :tail)
    mcse = MDT.mcse(chains; kind = mean)
    passed = all(isfinite, (rhat, bulk_ess, tail_ess, mcse)) &&
        0 < rhat < 1.01 && min(bulk_ess, tail_ess) >= 400
    return (; name, rhat, bulk_ess, tail_ess, mcse, passed)
end

function _diagnostics(parameters, n_div)
    return (; passed = iszero(n_div) && all(parameters.passed),
        max_rhat = maximum(parameters.rhat), min_bulk_ess = minimum(parameters.bulk_ess),
        min_tail_ess = minimum(parameters.tail_ess), n_div, parameters)
end

function fit_nuts(spec, d, priors, outcome_degree, dimensions, rng;
        n_samples, n_warmup, n_chains, target_accept)
    n_samples >= 2 || throw(ArgumentError("n_samples must be at least two"))
    n_chains >= 2 || throw(ArgumentError("n_chains must be at least two"))
    n_warmup > 0 || throw(ArgumentError("n_warmup must be positive"))
    0 < target_accept < 1 || throw(ArgumentError("target_accept must lie between zero and one"))

    function mechanism(name, X, y)
        raw = _sample_mechanism(X, y, d.cluster_ids, priors[name], rng;
            n_samples, n_warmup, n_chains, target_accept)
        rows = [_diagnose("$name.β[$i]", v, n_chains) for (i, v) in enumerate(eachrow(raw.beta_draws))]
        push!(rows, _diagnose("$name.σ²ε", raw.σ2_eps, n_chains))
        push!(rows, _diagnose("$name.σ²b", raw.σ2_b, n_chains))
        diagnostics = _diagnostics(CM.DataFrame(rows), raw.n_div)
        status = diagnostics.passed ? :converged : :diagnostics_failed
        return (; raw..., diagnostics, status, converged = diagnostics.passed)
    end
    z = mechanism(:confounder, d.Xz, d.yz)
    m = mechanism(:mediator, d.Xm, d.ym)
    y = mechanism(:outcome, d.Xy, d.yy)
    diagnostics = _diagnostics(vcat(z.diagnostics.parameters, m.diagnostics.parameters,
        y.diagnostics.parameters), z.n_div + m.n_div + y.n_div)
    metadata = (; engine = :turing, approximation = :collapsed_nuts,
        identification_status = :user_assumed, outcome_model_status = :user_assumed,
        likelihood = :hierarchical_gaussian_factorised, n_clusters = length(unique(d.cluster_ids)),
        n_observations = length(d.yy), outcome_degree, dimensions,
        mechanism_statuses = (; confounder = z.status, mediator = m.status, outcome = y.status),
        n_samples, n_warmup, n_chains, target_accept, diagnostics,
        chain_ids = repeat(1:n_chains; inner = n_samples))
    status = diagnostics.passed ? :converged : :diagnostics_failed
    return CM.BayesianClusterMediationFit(spec, z, m, y, outcome_degree,
        status, diagnostics.passed, metadata)
end

function nuts_effects(fit, target, weighting, level)
    clusters = CM._target_cluster_records(fit.spec, target)
    z, m, y = fit.confounder, fit.mediator, fit.outcome
    labels = [:te, :stochastic_total, :ide, :iie, :iime, :isme]
    meta = fit.metadata
    n_draws = length(meta.chain_ids)
    draws = Matrix{Float64}(undef, length(labels), n_draws)
    for s in 1:n_draws
        effects = CM._evaluate_bayesian_cm_draw(clusters, fit.outcome_degree, weighting,
            view(z.beta_draws, :, s), z.σ2_eps[s], z.σ2_b[s],
            view(m.beta_draws, :, s), m.σ2_eps[s], m.σ2_b[s], view(y.beta_draws, :, s))
        for (j, label) in enumerate(labels)
            draws[j, s] = effects[label]
        end
    end
    checks = CM.DataFrame([_diagnose(string(label), values, meta.n_chains)
        for (label, values) in zip(labels, eachrow(draws))])
    diagnostics = _diagnostics(vcat(meta.diagnostics.parameters, checks), meta.diagnostics.n_div)
    available = diagnostics.passed && fit.converged
    metadata = (; meta..., diagnostics, weighting, n_target_clusters = length(clusters),
        n_draws, level, correction = :none, correction_status = :skipped,
        uncertainty = available ? :posterior : :unavailable,
        intervals = available ? :equal_tail : :unavailable, intervals_available = available)
    if !available
        blank = fill(NaN, length(labels))
        estimates = CM.DataFrame(effect = labels, mean = blank, sd = blank,
            lower = blank, upper = blank, mcse = blank)
        return (; estimates, covariance = fill(NaN, length(labels), length(labels)),
            draws, joint = nothing, metadata)
    end
    α = (1 - level) / 2
    means = vec(mean(draws; dims = 2))
    estimates = CM.DataFrame(effect = labels, mean = means, sd = std.(eachrow(draws)),
        lower = [quantile(row, α) for row in eachrow(draws)],
        upper = [quantile(row, 1 - α) for row in eachrow(draws)], mcse = checks.mcse)
    ids = [(chain, iteration) for chain in 1:meta.n_chains for iteration in 1:meta.n_samples]
    context = (; population = :target_clusters, conditioning = :cluster_mediation, unit = weighting)
    joint = CM.CausalDynamics.joint_uncertainty(labels, means; kind = :posterior, context,
        rows = Matrix(draws'), ids, source = :draws, retain = true, iid = false,
        diagnostics = (; chain_ids = meta.chain_ids))
    return (; estimates, covariance = Matrix(joint.covariance), draws, joint, metadata)
end

end
