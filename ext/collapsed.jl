# Write β = μ + Lz. Eliminating z by QR of [I; XL] whitens [Z ỹ]
# under A = I + XVX′, where Z is the cluster indicator and ỹ = y - Xμ.
# The upper block retains the triangular system for conditional draws.
function _collapse_gaussian(X, y, ids, prior)
    n, p = size(X)
    length(ids) == length(y) == n || throw(DimensionMismatch("one cluster ID and response per row required"))
    groups = Dict(id => i for (i, id) in enumerate(unique(ids)))
    k = length(groups)
    L = Matrix(cholesky(Symmetric(prior.covariance)).L)
    design = zeros(p + n, p + k + 1)
    design[1:p, 1:p] .= Matrix{Float64}(I, p, p)
    design[p+1:end, 1:p] .= X * L
    for (i, id) in enumerate(ids)
        design[p+i, p+groups[id]] = 1
    end
    design[p+1:end, end] .= y - X * prior.mean
    R = qr!(design).R
    # Singular values of the whitened Z avoid forming its normal equations.
    U, d, Q = svd(R[p+1:end, p+1:p+k])
    r = R[p+1:end, end]
    t = U' * r
    return (; n, λ = d .^ 2, t, rss = sum(abs2, r - U * t),
        logdetA = 2sum(log ∘ abs, diag(R)[1:p]),
        offset = prior.mean + L * (UpperTriangular(R[1:p, 1:p]) \ R[1:p, end]),
        factor = L / UpperTriangular(R[1:p, 1:p]),
        projection = R[1:p, p+1:p+k] * Q)
end

function _collapsed_loglikelihood(data, e, b)
    value = data.logdetA + (data.n - length(data.λ)) * log(e) + data.rss / e
    for i in eachindex(data.λ)
        variance = e + b * data.λ[i]
        value += log(variance) + data.t[i]^2 / variance
    end
    return -value / 2
end

Turing.@model function _collapsed_model(data, prior)
    σ2_eps ~ InverseGamma(prior.residual_shape, prior.residual_scale)
    σ2_b ~ InverseGamma(prior.cluster_shape, prior.cluster_scale)
    Turing.@addlogprob! _collapsed_loglikelihood(data, σ2_eps, σ2_b)
end

# In the right singular basis, the random intercepts have independent
# conditional distributions. Integrate their uncertainty into each β draw.
function _conditional_beta(data, e, b, rng)
    variance = e .+ b .* data.λ
    effects = (b .* sqrt.(data.λ) .* data.t ./ variance .+
        sqrt.(e .* b ./ variance) .* randn(rng, length(variance)))
    return data.offset + data.factor * (sqrt(e) .* randn(rng, length(data.offset)) -
        data.projection * effects)
end

function _sample_mechanism(X, y, ids, prior, rng; n_samples, n_warmup, n_chains, target_accept)
    data = _collapse_gaussian(X, y, ids, prior)
    model = _collapsed_model(data, prior)
    chains = Turing.sample(rng, model, Turing.NUTS(n_warmup, target_accept),
        Turing.MCMCSerial(), n_samples, n_chains; discard_adapt = true, progress = false)
    fc = parentmodule(typeof(chains))
    n_div = sum(chains[fc.Extra(:numerical_error)])
    σ2_eps = vec(Matrix{Float64}(chains[:σ2_eps]))
    σ2_b = vec(Matrix{Float64}(chains[:σ2_b]))
    beta_draws = Matrix{Float64}(undef, size(X, 2), length(σ2_eps))
    for s in eachindex(σ2_eps)
        beta_draws[:, s] = _conditional_beta(data, σ2_eps[s], σ2_b[s], rng)
    end
    return (; beta_draws, σ2_eps, σ2_b, n_div)
end
