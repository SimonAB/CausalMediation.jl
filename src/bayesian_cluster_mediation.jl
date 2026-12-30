# Bayesian hierarchical Gaussian clustered stochastic mediation (Milestone 3).
# Targets follow Ham, Cheng & Li (2026), arXiv:2611.11903.
# Mechanism fits reuse CausalTargeted's structured Gaussian VI engine.

"""
    cluster_mediation_design_dimensions(spec::ClusterMediationSpec; outcome_degree=2)

Return `(confounder, mediator, outcome)` coefficient counts for explicit
`ClusterGaussianPrior` construction in [`fit_bayesian_cluster_mediation`](@ref).
"""
function cluster_mediation_design_dimensions(spec::ClusterMediationSpec; outcome_degree::Integer = 2)
    outcome_degree in (1, 2) || throw(ArgumentError("outcome_degree must be 1 (linear) or 2 (quadratic)"))
    d_base = 1 + 2 * length(spec.covariates) # [N, C_j, C̄]
    p_z = 2 + d_base                         # [1, A, N, C_j, C̄]
    p_m = 2 + d_base + 2                     # [1, A, N, C_j, C̄, Z_j, Z̄_{-j}]
    # Outcome basis: [ϕ_d(x_no_A); A .* ϕ_d(x_no_A)] where x_no_A = [N, C_j, C̄, Z_j, Z̄_{-j}, M_j, M̄_{-j}]
    d_y_in = d_base + 4
    q_y = outcome_degree == 1 ? (1 + d_y_in) : (1 + d_y_in + div(d_y_in * (d_y_in + 1), 2))
    return (; confounder = p_z, mediator = p_m, outcome = 2 * q_y)
end

"""
    cluster_mediation_priors(spec::ClusterMediationSpec; outcome_degree=2,
        coef_sd=2.0, quad_sd=0.25*coef_sd, size_scale=5.0,
        residual_shape=2.0, residual_scale=0.5,
        cluster_shape=2.0, cluster_scale=0.2)

Construct explicit, dimension-matched `ClusterGaussianPrior` specifications for
`:confounder`, `:mediator`, and `:outcome` mechanisms in
[`fit_bayesian_cluster_mediation`](@ref), using inverse-gamma variance priors.
Conditional on the residual variance, `β | σ²ε ~ N(0, σ²ε V₀)`, where `V₀` is
diagonal with entries determined by `coef_sd` (linear main effects and
intercepts), `quad_sd` (quadratic and pairwise interaction terms when
`outcome_degree == 2`), and `size_scale` (dividing cluster-size `N` columns by
`size_scale` and `N²` columns by `size_scale²`). Pass `quad_sd = coef_sd` and
`size_scale = 1.0` to recover isotropic `V₀ = coef_sd² I`.
"""
function cluster_mediation_priors(spec::ClusterMediationSpec;
        outcome_degree::Integer = 2, coef_sd::Real = 2.0,
        quad_sd::Real = 0.25 * coef_sd, size_scale::Real = 5.0,
        residual_shape::Real = 2.0, residual_scale::Real = 0.5,
        cluster_shape::Real = 2.0, cluster_scale::Real = 0.2)
    isfinite(coef_sd) && coef_sd > 0 || throw(ArgumentError("coef_sd must be positive and finite"))
    isfinite(quad_sd) && quad_sd > 0 || throw(ArgumentError("quad_sd must be positive and finite"))
    isfinite(size_scale) && size_scale > 0 || throw(ArgumentError("size_scale must be positive and finite"))
    isfinite(residual_shape) && residual_shape > 1 || throw(ArgumentError("residual_shape must exceed 1"))
    isfinite(residual_scale) && residual_scale > 0 || throw(ArgumentError("residual_scale must be positive and finite"))
    isfinite(cluster_shape) && cluster_shape > 1 || throw(ArgumentError("cluster_shape must exceed 1"))
    isfinite(cluster_scale) && cluster_scale > 0 || throw(ArgumentError("cluster_scale must be positive and finite"))
    dims = cluster_mediation_design_dimensions(spec; outcome_degree)
    c_sd = Float64(coef_sd)
    q_sd = Float64(quad_sd)
    s_sc = Float64(size_scale)

    sd_z = fill(c_sd, dims.confounder)
    sd_z[3] = c_sd / s_sc # N column in [1, A, N, C_j, C̄]
    sd_m = fill(c_sd, dims.mediator)
    sd_m[3] = c_sd / s_sc # N column in [1, A, N, C_j, C̄, Z_j, Z̄_{-j}]

    d_y_in = 1 + 2 * length(spec.covariates) + 4
    x_scales = ones(Float64, d_y_in)
    x_scales[1] = s_sc # N column in [N, C_j, C̄, Z_j, Z̄_{-j}, M_j, M̄_{-j}]
    sd_half = Float64[c_sd]
    for j in 1:d_y_in
        push!(sd_half, c_sd / x_scales[j])
    end
    if outcome_degree == 2
        for j in 1:d_y_in, k in j:d_y_in
            push!(sd_half, q_sd / (x_scales[j] * x_scales[k]))
        end
    end
    sd_y = vcat(sd_half, sd_half)
    @assert length(sd_y) == dims.outcome

    mk(sds) = CausalTargeted.ClusterGaussianPrior(;
        mean = zeros(length(sds)),
        covariance = Matrix{Float64}(Diagonal(sds .^ 2)),
        residual_shape = Float64(residual_shape),
        residual_scale = Float64(residual_scale),
        cluster_shape = Float64(cluster_shape),
        cluster_scale = Float64(cluster_scale),
    )
    return (; confounder = mk(sd_z),
        mediator = mk(sd_m),
        outcome = mk(sd_y))
end

function _peer_leave_one_out_mean(v::AbstractVector{Float64})
    N = length(v)
    N <= 1 && return zeros(Float64, N)
    s = sum(v)
    inv_nm1 = 1.0 / (N - 1)
    return [(s - v[j]) * inv_nm1 for j in 1:N]
end

function _bayesian_cm_basis_vector(x::AbstractVector{Float64}, degree::Int)
    return degree == 1 ? [1.0; x] : _cluster_polynomial(x)
end

function _build_bayesian_cm_designs(records, outcome_degree::Int)
    rows_z = Vector{Vector{Float64}}()
    rows_m = Vector{Vector{Float64}}()
    rows_y = Vector{Vector{Float64}}()
    ys_z = Float64[]
    ys_m = Float64[]
    ys_y = Float64[]
    cids = Any[]
    for O in records
        C̄ = isempty(O.C) ? Float64[] : vec(mean(O.C; dims = 1))
        Z_peer = _peer_leave_one_out_mean(O.Z)
        M_peer = _peer_leave_one_out_mean(O.M)
        Af = Float64(O.A)
        Nf = Float64(O.N)
        for j in 1:O.N
            Cj = isempty(O.C) ? Float64[] : vec(O.C[j, :])
            base = [Nf; Cj; C̄]
            push!(rows_z, [1.0; Af; base])
            push!(rows_m, [1.0; Af; base; O.Z[j]; Z_peer[j]])
            y_in = [base; O.Z[j]; Z_peer[j]; O.M[j]; M_peer[j]]
            ϕ_y = _bayesian_cm_basis_vector(y_in, outcome_degree)
            push!(rows_y, [ϕ_y; Af .* ϕ_y])
            push!(ys_z, O.Z[j])
            push!(ys_m, O.M[j])
            push!(ys_y, O.Y[j])
            push!(cids, O.id)
        end
    end
    Xz = Matrix(reduce(hcat, rows_z)')
    Xm = Matrix(reduce(hcat, rows_m)')
    Xy = Matrix(reduce(hcat, rows_y)')
    return (; Xz, Xm, Xy, yz = ys_z, ym = ys_m, yy = ys_y, cluster_ids = cids)
end

function _fit_hierarchical_mechanism(X::Matrix{Float64}, y::Vector{Float64},
        cluster_ids::Vector, prior::CausalTargeted.ClusterGaussianPrior;
        maxiter::Int, tol::Float64, standardize::Bool)
    p = size(X, 2)
    transform = standardize ? CausalTargeted.MediationSPI.freeze_affine_transform(X) :
        CausalTargeted.MediationSPI.FrozenAffineDesignTransform(
            Matrix{Float64}(I, p, p), Matrix{Float64}(I, p, p),
            CausalTargeted.MediationSPI.detect_intercept_column(X), zeros(p), ones(p))
    X_std = CausalTargeted.MediationSPI.apply_affine_transform(X, transform)
    prior_std = CausalTargeted.MediationSPI.transform_prior(prior, transform)
    stats_std = CausalTargeted.MediationSPI.cluster_sufficient_stats(X_std, y, cluster_ids)
    stats_raw = CausalTargeted.MediationSPI.cluster_sufficient_stats(X, y, cluster_ids)
    vi = CausalTargeted.MediationSPI.structured_vi_hierarchical_gaussian(stats_std, prior_std; maxiter, tol)
    state_orig = CausalTargeted.MediationSPI.untransform_block_state(vi.state, transform)
    return (; posterior_mean = state_orig.beta_mean,
        posterior_covariance = state_orig.beta_cov,
        block_state = state_orig,
        residual_shape = vi.residual_shape,
        residual_scale = vi.residual_scale,
        cluster_shape = vi.cluster_shape,
        cluster_scale = vi.cluster_scale,
        status = vi.status,
        converged = vi.converged,
        iterations = vi.iterations,
        elbo = vi.elbo,
        elbo_trace = vi.elbo_trace,
        prior, transform, stats_raw)
end

"""
Typed fit object returned by [`fit_bayesian_cluster_mediation`](@ref), retaining
the three hierarchical Gaussian mechanism fits (`confounder`, `mediator`,
`outcome`), `ClusterMediationSpec`, convergence status, and design metadata.
With `engine=:turing`, each mechanism retains `beta_draws` (coefficients × draws),
`σ2_eps` and `σ2_b` in chain order. The fit checks all coefficients and variances.
The summary also checks the six effects. Each check requires rank-normalised
split R̂ below 1.01, bulk and tail ESS of at least 400, and zero divergences.
"""
struct BayesianClusterMediationFit
    spec::ClusterMediationSpec
    confounder::NamedTuple
    mediator::NamedTuple
    outcome::NamedTuple
    outcome_degree::Int
    status::Symbol
    converged::Bool
    metadata::NamedTuple
end

"""
    fit_bayesian_cluster_mediation(spec::ClusterMediationSpec, data; priors,
        engine=:vi, outcome_degree=2, maxiter=1000, tol=1e-8, standardize=true)

Fit the factorised hierarchical Gaussian clustered mediation model
`p(Z|A,C,N) p(M|A,Z,C,N) p(Y|A,Z,M,C,N)` using `CausalTargeted`'s structured
variational engine (`q(β, b) q(σ_ε⁻²) q(σ_b⁻²)`) by default. After
`using Turing, MCMCDiagnosticTools`, set `engine=:turing` for collapsed NUTS
with `rng=Random.default_rng()`, `n_samples=1000` retained draws per chain,
`n_warmup=1000`, `n_chains=4` and `target_accept=0.9`. The variational
controls `standardize`, `maxiter` and `tol` apply only to `engine=:vi`.

`priors` must be a `NamedTuple` with explicit `ClusterGaussianPrior` entries
for `:confounder`, `:mediator`, and `:outcome` whose dimensions match
[`cluster_mediation_design_dimensions`](@ref). Separate from
[`run_cluster_mediation`](@ref); identification is marked `:user_assumed`.
"""
function fit_bayesian_cluster_mediation(spec::ClusterMediationSpec, data;
        priors::NamedTuple, outcome_degree::Integer = 2,
        maxiter::Integer = 1000, tol::Real = 1e-8, standardize::Bool = true,
        engine::Symbol = :vi, rng::AbstractRNG = Random.default_rng(),
        n_samples::Integer = 1000, n_warmup::Integer = 1000,
        n_chains::Integer = 4, target_accept::Real = 0.9)
    engine in (:vi, :turing) || throw(ArgumentError("engine must be :vi or :turing"))
    all(k -> hasproperty(priors, k), (:confounder, :mediator, :outcome)) ||
        throw(ArgumentError("priors must provide :confounder, :mediator, and :outcome ClusterGaussianPrior entries"))
    for k in (:confounder, :mediator, :outcome)
        getproperty(priors, k) isa CausalTargeted.ClusterGaussianPrior ||
            throw(ArgumentError("priors.$k must be a CausalTargeted.ClusterGaussianPrior"))
    end
    dims = cluster_mediation_design_dimensions(spec; outcome_degree)
    for k in (:confounder, :mediator, :outcome)
        length(getproperty(priors, k).mean) == getproperty(dims, k) ||
            throw(DimensionMismatch("priors.$k dimension $(length(getproperty(priors, k).mean)) must match design width $(getproperty(dims, k))"))
    end

    records = _cluster_records(spec, data)
    for O in records
        O.A in (0, 1) || throw(ArgumentError("treatment column :$(spec.treatment) must be binary 0/1"))
    end
    length(unique(O.A for O in records)) == 2 ||
        throw(ArgumentError("cluster mediation requires both treatment arms (0 and 1)"))
    designs = _build_bayesian_cm_designs(records, Int(outcome_degree))

    if engine === :turing
        ext = Base.get_extension(@__MODULE__, :CausalMediationTuringExt)
        isnothing(ext) && throw(ArgumentError("engine=:turing requires using Turing, MCMCDiagnosticTools"))
        return ext.fit_nuts(spec, designs, priors, Int(outcome_degree), dims, rng;
            n_samples, n_warmup, n_chains, target_accept)
    end

    fit_z = _fit_hierarchical_mechanism(designs.Xz, designs.yz, designs.cluster_ids,
        priors.confounder; maxiter = Int(maxiter), tol = Float64(tol), standardize)
    fit_m = _fit_hierarchical_mechanism(designs.Xm, designs.ym, designs.cluster_ids,
        priors.mediator; maxiter = Int(maxiter), tol = Float64(tol), standardize)
    fit_y = _fit_hierarchical_mechanism(designs.Xy, designs.yy, designs.cluster_ids,
        priors.outcome; maxiter = Int(maxiter), tol = Float64(tol), standardize)

    converged = fit_z.converged && fit_m.converged && fit_y.converged
    status = converged ? :converged : :maxiter_reached
    metadata = (; identification_status = :user_assumed,
        outcome_model_status = :user_assumed,
        likelihood = :hierarchical_gaussian_factorised,
        approximation = :structured_variational,
        n_clusters = length(records),
        n_observations = length(designs.yy),
        outcome_degree = Int(outcome_degree),
        dimensions = dims,
        mechanism_statuses = (; confounder = fit_z.status, mediator = fit_m.status, outcome = fit_y.status))
    return BayesianClusterMediationFit(spec, fit_z, fit_m, fit_y, Int(outcome_degree),
        status, converged, metadata)
end

function _sample_mechanism_global(mech, n_draws::Int, rng::AbstractRNG)
    p = length(mech.posterior_mean)
    Z = randn(rng, p, n_draws)
    ldiv!(mech.block_state.beta_precision_chol.U, Z)
    beta_draws = Z .+ mech.posterior_mean
    # σ² ~ InvGamma(shape, scale) ≡ 1 / Gamma(shape, 1 / scale)
    σ2_eps = [rand(rng, InverseGamma(mech.residual_shape, mech.residual_scale)) for _ in 1:n_draws]
    σ2_b = [rand(rng, InverseGamma(mech.cluster_shape, mech.cluster_scale)) for _ in 1:n_draws]
    return (; beta_draws, σ2_eps, σ2_b)
end

function _bayesian_cm_arm_beta(β_y::AbstractVector{Float64}, a_y::Float64)
    q = div(length(β_y), 2)
    return a_y == 0.0 ? view(β_y, 1:q) : (view(β_y, 1:q) .+ view(β_y, (q + 1):(2 * q)))
end

function _exchangeable_summary_cov(N::Int, wz::Float64, bz::Float64,
        wm::Float64, bm::Float64, wzm::Float64, bzm::Float64; indep_own_peer_m::Bool = false)
    # Exact 4×4 covariance of [Z_j, Z̄_{-j}, M_j, M̄_{-j}] in O(1) without N×N matrices.
    S = zeros(Float64, 4, 4)
    S[1, 1] = wz + bz
    S[3, 3] = wm + bm
    S[1, 3] = S[3, 1] = wzm + bzm
    if N > 1
        inv_nm1 = 1.0 / (N - 1)
        S[1, 2] = S[2, 1] = bz
        S[2, 2] = wz * inv_nm1 + bz
        S[3, 4] = S[4, 3] = indep_own_peer_m ? 0.0 : bm
        S[4, 4] = wm * inv_nm1 + bm
        S[1, 4] = S[4, 1] = bzm
        S[2, 3] = S[3, 2] = bzm
        S[2, 4] = S[4, 2] = wzm * inv_nm1 + bzm
    end
    return S
end

function _eval_quad_with_tail_cov(β::AbstractVector{Float64}, μ_x::AbstractVector{Float64},
        S_tail::Matrix{Float64}, np::Int, degree::Int)
    d = length(μ_x)
    val = β[1]
    @inbounds for j in 1:d
        val += β[1 + j] * μ_x[j]
    end
    degree == 1 && return val
    idx = 1 + d
    @inbounds for j in 1:d
        μj = μ_x[j]
        tj = j - np
        for k in j:d
            idx += 1
            tk = k - np
            cov_jk = (tj >= 1 && tk >= 1) ? S_tail[tj, tk] : 0.0
            val += β[idx] * (μj * μ_x[k] + cov_jk)
        end
    end
    return val
end

"""
Exact cluster-level mediation functionals for one joint parameter draw,
using exact O(1) exchangeable covariance algebra (zero N×N allocations).
Returns `(te, stochastic_total, ide, iie, iime, isme, θ00, θ10, θ11, τ, μ_nat0, μ_nat1)`.
"""
function _evaluate_bayesian_cm_draw(target_clusters, degree::Int, weighting::Symbol,
        β_z::AbstractVector{Float64}, σ2_ez::Float64, σ2_bz::Float64,
        β_m::AbstractVector{Float64}, σ2_em::Float64, σ2_bm::Float64,
        β_y::AbstractVector{Float64})
    K = length(target_clusters)
    weights = weighting === :cluster ? fill(1.0 / K, K) :
        begin
            N_tot = sum(c -> c.N, target_clusters)
            [c.N / N_tot for c in target_clusters]
        end

    γ_own = β_m[end - 1]
    γ_peer = β_m[end]
    β_m_base = view(β_m, 1:(length(β_m) - 2))
    β_arm0 = _bayesian_cm_arm_beta(β_y, 0.0)
    β_arm1 = _bayesian_cm_arm_beta(β_y, 1.0)

    θ00 = 0.0; θ10 = 0.0; θ11 = 0.0; τ_val = 0.0
    μ_nat0 = 0.0; μ_nat1 = 0.0

    for (idx, cl) in enumerate(target_clusters)
        w = weights[idx]
        N = cl.N
        Nf = Float64(N)
        inv_nm1 = N > 1 ? 1.0 / (N - 1) : 0.0

        # Confounder means μ_Z(0), μ_Z(1) and exchangeable covariance (wz, bz)
        μ_z0 = cl.X_base0 * β_z
        μ_z1 = cl.X_base1 * β_z
        wz, bz = σ2_ez, σ2_bz

        # Exchangeable operator G_M = α I + β J
        α = N == 1 ? γ_own : (γ_own - γ_peer * inv_nm1)
        βg = N == 1 ? 0.0 : (γ_peer * inv_nm1)

        # Marginal mediator means μ_M(a) = X_base(a) β_m_base + G_M μ_Z(a) in O(N)
        sum_z0 = sum(μ_z0)
        sum_z1 = sum(μ_z1)
        μ_m0 = cl.X_base0 * β_m_base .+ α .* μ_z0 .+ (βg * sum_z0)
        μ_m1 = cl.X_base1 * β_m_base .+ α .* μ_z1 .+ (βg * sum_z1)
        sum_m0 = sum(μ_m0)
        sum_m1 = sum(μ_m1)

        # Exchangeable covariances Σ_ZM = (wzm, bzm) and Σ_M = (wm, bm) in O(1)
        wzm = wz * α
        bzm = wz * βg + bz * α + Nf * bz * βg
        wm = σ2_em + α * wzm
        bm = σ2_bm + α * bzm + βg * wzm + Nf * βg * bzm

        S_indep = _exchangeable_summary_cov(N, wz, bz, wm, bm, 0.0, 0.0)
        S_nat = _exchangeable_summary_cov(N, wz, bz, wm, bm, wzm, bzm)
        S_tau = _exchangeable_summary_cov(N, wz, bz, wm, bm, 0.0, 0.0; indep_own_peer_m = true)

        np = 1 + 2 * size(cl.C, 2)
        μ_x = Vector{Float64}(undef, np + 4)
        μ_x[1] = Nf
        if !isempty(cl.C̄)
            dc = length(cl.C̄)
            @inbounds for c in 1:dc
                μ_x[1 + dc + c] = cl.C̄[c]
            end
        end

        c_θ00 = 0.0; c_θ10 = 0.0; c_θ11 = 0.0; c_τ = 0.0
        c_nat0 = 0.0; c_nat1 = 0.0
        dc = size(cl.C, 2)

        @inbounds for j in 1:N
            for c in 1:dc
                μ_x[1 + c] = cl.C[j, c]
            end
            z0j = μ_z0[j]; z0p = N > 1 ? (sum_z0 - z0j) * inv_nm1 : 0.0
            z1j = μ_z1[j]; z1p = N > 1 ? (sum_z1 - z1j) * inv_nm1 : 0.0
            m0j = μ_m0[j]; m0p = N > 1 ? (sum_m0 - m0j) * inv_nm1 : 0.0
            m1j = μ_m1[j]; m1p = N > 1 ? (sum_m1 - m1j) * inv_nm1 : 0.0

            # Arm 0, (Z0, M0): θ00 (indep) and μ_nat0 (joint)
            μ_x[np + 1] = z0j; μ_x[np + 2] = z0p; μ_x[np + 3] = m0j; μ_x[np + 4] = m0p
            c_θ00 += _eval_quad_with_tail_cov(β_arm0, μ_x, S_indep, np, degree)
            c_nat0 += _eval_quad_with_tail_cov(β_arm0, μ_x, S_nat, np, degree)

            # Arm 1, (Z1, M0): θ10
            μ_x[np + 1] = z1j; μ_x[np + 2] = z1p; μ_x[np + 3] = m0j; μ_x[np + 4] = m0p
            c_θ10 += _eval_quad_with_tail_cov(β_arm1, μ_x, S_indep, np, degree)

            # Arm 1, (Z1, M1): θ11 (indep) and μ_nat1 (joint)
            μ_x[np + 3] = m1j; μ_x[np + 4] = m1p
            c_θ11 += _eval_quad_with_tail_cov(β_arm1, μ_x, S_indep, np, degree)
            c_nat1 += _eval_quad_with_tail_cov(β_arm1, μ_x, S_nat, np, degree)

            # Arm 1, (Z1, own M1, peer M0): τ
            μ_x[np + 3] = m1j; μ_x[np + 4] = m0p
            c_τ += _eval_quad_with_tail_cov(β_arm1, μ_x, S_tau, np, degree)
        end

        inv_N = 1.0 / N
        θ00 += w * (c_θ00 * inv_N)
        θ10 += w * (c_θ10 * inv_N)
        θ11 += w * (c_θ11 * inv_N)
        τ_val += w * (c_τ * inv_N)
        μ_nat0 += w * (c_nat0 * inv_N)
        μ_nat1 += w * (c_nat1 * inv_N)
    end

    ide = θ10 - θ00
    iie = θ11 - θ10
    stochastic_total = θ11 - θ00
    iime = τ_val - θ10
    isme = θ11 - τ_val
    te = μ_nat1 - μ_nat0
    return (; te, stochastic_total, ide, iie, iime, isme, θ00, θ10, θ11, τ = τ_val, μ_nat0, μ_nat1)
end

function _target_cluster_records(spec::ClusterMediationSpec, target)
    cols = [spec.cluster, spec.covariates...]
    all(c -> hasproperty(target, c), cols) ||
        throw(ArgumentError("target data missing required cluster/covariate columns"))
    nrow(target) > 0 || throw(ArgumentError("target data must be nonempty"))
    any(ismissing, target[!, spec.cluster]) && throw(ArgumentError("target cluster column must not contain missing values"))
    for c in spec.covariates
        all(x -> x isa Real && isfinite(x), target[!, c]) ||
            throw(ArgumentError("target covariate :$c must contain complete finite numeric values"))
    end
    return map(collect(groupby(target, spec.cluster; sort = true))) do block
        N = nrow(block)
        C = isempty(spec.covariates) ? zeros(Float64, N, 0) : Matrix{Float64}(block[:, spec.covariates])
        C̄ = isempty(spec.covariates) ? Float64[] : vec(mean(C; dims = 1))
        Nf = Float64(N)
        X_base0 = Matrix(reduce(hcat, [[1.0; 0.0; Nf; (isempty(C) ? Float64[] : vec(C[j, :])); C̄] for j in 1:N])')
        X_base1 = Matrix(reduce(hcat, [[1.0; 1.0; Nf; (isempty(C) ? Float64[] : vec(C[j, :])); C̄] for j in 1:N])')
        (; id = block[1, spec.cluster], N, C, C̄, X_base0, X_base1)
    end
end

function _systematic_resample_indices(weights::AbstractVector{Float64}, n::Int, rng::AbstractRNG)
    cdf = cumsum(weights)
    cdf[end] = 1.0
    u0 = rand(rng) / n
    idx = Vector{Int}(undef, n)
    j = 1
    @inbounds for s in 1:n
        u = u0 + (s - 1) / n
        while j < length(cdf) && cdf[j] < u
            j += 1
        end
        idx[s] = j
    end
    return idx
end

function _resolve_psis_backend(backend::Symbol)
    if hasproperty(CausalTargeted.MediationSPI, :psis_backend)
        return CausalTargeted.MediationSPI.psis_backend(backend)
    end
    return CausalTargeted._psis_backend(backend)
end

function _psis_mechanism_weights(mech, draws_m, backend; khat_max::Float64 = 0.7, ess_min::Float64 = 400.0)
    lr = CausalTargeted.MediationSPI.cluster_log_importance_ratios(mech.stats_raw,
        mech.prior, mech.block_state,
        mech.residual_shape, mech.residual_scale,
        mech.cluster_shape, mech.cluster_scale,
        draws_m.beta_draws, draws_m.σ2_eps, draws_m.σ2_b)
    return _psis_smooth_from_log_ratios(lr, backend; khat_max, ess_min)
end

function _psis_smooth_from_log_ratios(lr::AbstractVector{Float64}, backend;
        khat_max::Float64 = 0.7, ess_min::Float64 = 400.0)
    failures = Symbol[]
    if !all(isfinite, lr)
        push!(failures, :nonfinite_log_ratios)
        return (; passed = false, failures, khat = missing, ess = missing, weights = Float64[])
    end
    sm = backend.smoother(lr)
    w = sm.weights
    khat = Float64(sm.khat)
    ess = Float64(sm.ess)
    if !(all(isfinite, w) && isfinite(khat) && isfinite(ess) && sum(w) > 0)
        push!(failures, :nonfinite_psis_weights)
        return (; passed = false, failures,
            khat = isfinite(khat) ? khat : missing,
            ess = isfinite(ess) ? ess : missing,
            weights = Float64[])
    end
    w = w ./ sum(w)
    khat >= khat_max && push!(failures, :khat_exceeded)
    ess < ess_min && push!(failures, :ess_below_minimum)
    return (; passed = isempty(failures), failures, khat, ess, weights = w)
end

function _bayesian_cm_joint(effect_names, estimate, draws::Matrix{Float64},
        weighting::Symbol, correction::Symbol, available::Bool)
    ctx = (population = :target_clusters, conditioning = :cluster_mediation, unit = weighting)
    if !available
        all(isfinite, estimate) || return nothing
        return CausalDynamics.joint_uncertainty(effect_names, estimate;
            kind = :posterior, context = ctx, status = :unavailable)
    end
    S = size(draws, 2)
    return CausalDynamics.joint_uncertainty(effect_names, estimate;
        kind = :posterior, context = ctx,
        rows = Matrix(draws'), ids = collect(1:S),
        source = :draws, retain = true,
        iid = (correction === :none), status = :available)
end

"""
    bayesian_mediation_effects(fit::BayesianClusterMediationFit, target;
        n_draws=2000, rng=Random.default_rng(), level=0.95,
        weighting=fit.spec.weighting, correction=:none, psis_backend=:builtin)

Compute joint posterior summaries for `te`, `stochastic_total`, `ide`, `iie`,
`iime`, and `isme` from a [`BayesianClusterMediationFit`](@ref), using shared
posterior draws across all contrasts and exact Gaussian integration over both
cluster random effects and `(Z, M)`. Returns `(; estimates, covariance, draws,
joint, metadata)` where `joint` is a `CausalDynamics.JointUncertainty` object
(or `nothing` when point estimates are withheld).

For `engine=:turing`, all retained draws are used, irrespective of `n_draws`.
Raw draws remain available for diagnosis if any parameter or effect fails
the convergence checks. Summary estimates and covariance are then NaN and
`joint` is `nothing`. See `metadata.diagnostics.parameters` for individual checks.

When `correction === :psis`, PSIS smoothing and operational gates (`khat < 0.7`,
`ess >= 400`) are evaluated independently on each factorised mechanism
`(Z, M, Y)`, followed by systematic resampling per mechanism. Use
`psis_backend = :builtin` (default) or `psis_backend = :psisjl` (after `using PSIS`).

For PSIS, `metadata.psis_diagnostics` records `requested_backend`, the executed
`backend`, its package `version` and `tail_rule`. The last three are `missing`
when the fit did not converge and smoothing was skipped.

If `fit.status !== :converged` or any PSIS gate fails, intervals and joint
covariance are withheld (`NaN` / `intervals_available = false`), and
`metadata.correction_status` distinguishes `:skipped`, `:skipped_nonconverged`,
`:rejected`, and `:accepted`.
"""
function bayesian_mediation_effects(fit::BayesianClusterMediationFit, target;
        n_draws::Integer = 2000, rng::AbstractRNG = Random.default_rng(),
        level::Real = 0.95, weighting::Symbol = fit.spec.weighting,
        correction::Symbol = :none, psis_backend::Symbol = :builtin)
    correction in (:none, :psis) || throw(ArgumentError(
        "correction must be :none or :psis"))
    weighting in (:cluster, :individual) || throw(ArgumentError("weighting must be :cluster or :individual"))
    n_draws >= 2 || throw(ArgumentError("n_draws must be at least 2"))
    isfinite(level) && 0 < level < 1 || throw(ArgumentError("level must lie strictly between zero and one"))
    if get(fit.metadata, :engine, :vi) === :turing
        correction === :none || throw(ArgumentError("PSIS correction requires a variational fit"))
        ext = Base.get_extension(@__MODULE__, :CausalMediationTuringExt)
        isnothing(ext) && throw(ArgumentError("load Turing and MCMCDiagnosticTools to summarise NUTS draws"))
        return ext.nuts_effects(fit, target, weighting, Float64(level))
    end
    backend = correction === :psis ? _resolve_psis_backend(psis_backend) : nothing

    target_clusters = _target_cluster_records(fit.spec, target)
    effect_names = [:te, :stochastic_total, :ide, :iie, :iime, :isme]
    m = length(effect_names)
    S = Int(n_draws)

    if fit.status !== :converged
        # Evaluate point estimate at variational posterior means only; withhold uncertainty
        pt = _evaluate_bayesian_cm_draw(target_clusters, fit.outcome_degree, weighting,
            fit.confounder.posterior_mean,
            fit.confounder.residual_scale / (fit.confounder.residual_shape - 1.0),
            fit.confounder.cluster_scale / (fit.confounder.cluster_shape - 1.0),
            fit.mediator.posterior_mean,
            fit.mediator.residual_scale / (fit.mediator.residual_shape - 1.0),
            fit.mediator.cluster_scale / (fit.mediator.cluster_shape - 1.0),
            fit.outcome.posterior_mean)
        est = [getproperty(pt, e) for e in effect_names]
        nan_vec = fill(NaN, m)
        estimates = DataFrame(effect = effect_names, mean = est, sd = nan_vec,
            lower = nan_vec, upper = nan_vec, mcse = nan_vec)
        joint = _bayesian_cm_joint(effect_names, est, fill(NaN, m, 0), weighting, correction, false)
        base_meta = (; fit.metadata..., weighting, n_target_clusters = length(target_clusters),
            level = Float64(level), n_draws = S, correction,
            correction_status = correction === :psis ? :skipped_nonconverged : :skipped,
            uncertainty = :unavailable, intervals = :unavailable, intervals_available = false)
        metadata = if correction === :psis
            psis_diagnostics = (; requested_backend = psis_backend,
                backend = missing, version = missing, tail_rule = missing,
                passed = false, status = :skipped_nonconverged,
                failures = [:fit_not_converged], khat = missing, ess = missing,
                max_mcse_to_sd = missing, mechanism_diagnostics = missing)
            (; base_meta..., psis_diagnostics)
        else
            base_meta
        end
        return (; estimates, covariance = fill(NaN, m, m), draws = fill(NaN, m, 0), joint, metadata)
    end

    dz = _sample_mechanism_global(fit.confounder, S, rng)
    dm = _sample_mechanism_global(fit.mediator, S, rng)
    dy = _sample_mechanism_global(fit.outcome, S, rng)

    if correction === :psis
        provenance = (; requested_backend = psis_backend, backend = backend.backend,
            version = backend.version, tail_rule = backend.tail_rule)
        pz = _psis_mechanism_weights(fit.confounder, dz, backend)
        pm = _psis_mechanism_weights(fit.mediator, dm, backend)
        py = _psis_mechanism_weights(fit.outcome, dy, backend)
        mech_diags = (;
            confounder = (; passed = pz.passed, failures = pz.failures, khat = pz.khat, ess = pz.ess),
            mediator = (; passed = pm.passed, failures = pm.failures, khat = pm.khat, ess = pm.ess),
            outcome = (; passed = py.passed, failures = py.failures, khat = py.khat, ess = py.ess),
        )
        failures = unique(vcat(pz.failures, pm.failures, py.failures))
        khats = [x for x in (pz.khat, pm.khat, py.khat) if !ismissing(x)]
        esses = [x for x in (pz.ess, pm.ess, py.ess) if !ismissing(x)]
        khat = isempty(khats) ? missing : maximum(khats)
        ess = isempty(esses) ? missing : minimum(esses)
        if !isempty(failures)
            nan_vec = fill(NaN, m)
            estimates = DataFrame(effect = effect_names, mean = nan_vec, sd = nan_vec,
                lower = nan_vec, upper = nan_vec, mcse = nan_vec)
            psis_diagnostics = (; provenance..., passed = false, status = :rejected, failures, khat, ess,
                max_mcse_to_sd = missing, mechanism_diagnostics = mech_diags)
            joint = _bayesian_cm_joint(effect_names, nan_vec, fill(NaN, m, 0), weighting, correction, false)
            metadata = (; fit.metadata..., weighting, n_target_clusters = length(target_clusters),
                level = Float64(level), n_draws = S, correction,
                correction_status = :rejected,
                uncertainty = :unavailable, intervals = :unavailable,
                intervals_available = false, psis_diagnostics)
            return (; estimates, covariance = fill(NaN, m, m), draws = fill(NaN, m, 0), joint, metadata)
        end

        iz = _systematic_resample_indices(pz.weights, S, rng)
        im = _systematic_resample_indices(pm.weights, S, rng)
        iy = _systematic_resample_indices(py.weights, S, rng)

        draws = Matrix{Float64}(undef, m, S)
        for s in 1:S
            sz, sm_idx, sy = iz[s], im[s], iy[s]
            ev = _evaluate_bayesian_cm_draw(target_clusters, fit.outcome_degree, weighting,
                view(dz.beta_draws, :, sz), dz.σ2_eps[sz], dz.σ2_b[sz],
                view(dm.beta_draws, :, sm_idx), dm.σ2_eps[sm_idx], dm.σ2_b[sm_idx],
                view(dy.beta_draws, :, sy))
            draws[1, s] = ev.te
            draws[2, s] = ev.stochastic_total
            draws[3, s] = ev.ide
            draws[4, s] = ev.iie
            draws[5, s] = ev.iime
            draws[6, s] = ev.isme
        end

        α = (1.0 - Float64(level)) / 2.0
        means = vec(mean(draws; dims = 2))
        sds = [std(view(draws, j, :)) for j in 1:m]
        # Heuristic marginal-ESS scaling (not an independent gate beyond ess >= 400)
        mcses = sds ./ sqrt(ess)
        max_ratio = maximum(j -> sds[j] > 1e-14 ? mcses[j] / sds[j] : 0.0, 1:m)

        lowers = [quantile(view(draws, j, :), α) for j in 1:m]
        uppers = [quantile(view(draws, j, :), 1.0 - α) for j in 1:m]
        cov_mat = Matrix(Symmetric(cov(draws; dims = 2)))
        estimates = DataFrame(effect = effect_names, mean = means, sd = sds,
            lower = lowers, upper = uppers, mcse = mcses)
        psis_diagnostics = (; provenance..., passed = true, status = :accepted, failures, khat, ess,
            max_mcse_to_sd = max_ratio, mechanism_diagnostics = mech_diags)
        joint = _bayesian_cm_joint(effect_names, means, draws, weighting, correction, true)
        metadata = (; fit.metadata..., weighting, n_target_clusters = length(target_clusters),
            level = Float64(level), n_draws = S, correction,
            correction_status = :accepted,
            uncertainty = :psis_refined_moments, intervals = :pointwise,
            intervals_available = true, psis_diagnostics)
        return (; estimates, covariance = cov_mat, draws, joint, metadata)
    end

    draws = Matrix{Float64}(undef, m, S)
    for s in 1:S
        ev = _evaluate_bayesian_cm_draw(target_clusters, fit.outcome_degree, weighting,
            view(dz.beta_draws, :, s), dz.σ2_eps[s], dz.σ2_b[s],
            view(dm.beta_draws, :, s), dm.σ2_eps[s], dm.σ2_b[s],
            view(dy.beta_draws, :, s))
        draws[1, s] = ev.te
        draws[2, s] = ev.stochastic_total
        draws[3, s] = ev.ide
        draws[4, s] = ev.iie
        draws[5, s] = ev.iime
        draws[6, s] = ev.isme
    end

    α = (1.0 - Float64(level)) / 2.0
    means = vec(mean(draws; dims = 2))
    sds = [std(view(draws, j, :)) for j in 1:m]
    mcses = sds ./ sqrt(S)
    lowers = [quantile(view(draws, j, :), α) for j in 1:m]
    uppers = [quantile(view(draws, j, :), 1.0 - α) for j in 1:m]
    cov_mat = Matrix(Symmetric(cov(draws; dims = 2)))

    estimates = DataFrame(effect = effect_names, mean = means, sd = sds,
        lower = lowers, upper = uppers, mcse = mcses)
    joint = _bayesian_cm_joint(effect_names, means, draws, weighting, correction, true)
    metadata = (; fit.metadata..., weighting, n_target_clusters = length(target_clusters),
        level = Float64(level), n_draws = S, correction,
        correction_status = :skipped,
        uncertainty = :structured_variational, intervals = :pointwise, intervals_available = true)
    return (; estimates, covariance = cov_mat, draws, joint, metadata)
end
