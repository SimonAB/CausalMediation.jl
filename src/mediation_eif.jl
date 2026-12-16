"""Interventional mediation EIF for MTP / binary treatments.

Estimands (interventional, not natural):

```
ψ(a_t, a_m) = E[ ∫ Q(a_t, m, W) g(m | a_m, W) dm ]
NDE = ψ(a₁, a₀) − ψ(a₀, a₀)
NIE = ψ(a₁, a₁) − ψ(a₁, a₀)
TE  = ψ(a₁, a₁) − ψ(a₀, a₀)
```

Two-stage EIF for ψ(a_t, a_m) (cross-fitted nuisances, static treatment arms,
empty `moc`, and unweighted observations):

```
D = H^{a_t} · ρ(a_m) · (Y − Q(A,M,W))
  + H^{a_m} · (Q(a_t, M, W) − Q̄(a_t, a_m, W))
  + Q̄(a_t, a_m, W)
```

where `H^{a}` is the treatment density / propensity ratio for the static arm `a`,
and `ρ(a_m) = g(M|a_m,W) / g(M|A,W)`.

With nonempty intermediate confounders `Z` (`moc`), the four-term EIF
([Díaz, Hejazi, Rudolph & van der Laan 2021](https://doi.org/10.1093/biomet/asaa085),
*Biometrika*, Theorem 1) is:

```
D = H^{a_t} · ρ_moc(a_m) · (Y − Q_Y(A,Z,M,W))
  + H^{a_t} · (Q_{Y,M}(a_t, a_m, Z, W) − Q̄(a_t, a_m, W))
  + H^{a_m} · (Q_Z(a_t, M, W) − Q̄(a_t, a_m, W))
  + Q̄(a_t, a_m, W)
```

where `ρ_moc(a_m) = p_M(M|a_m,W) / p(M|A,Z,W)` integrates over `Z | a_m, W`.
Factual-A-dependent policy arms, IPCW, and continuous-treatment clamping remain
outside the validated EIF variance contract and withhold standard errors.

# References

- Vansteelandt & Daniel (2017) — interventional (randomised) mediation effects
- Díaz & Hejazi (2020); Hejazi et al. (2023) — stochastic intervention mediation
- Díaz, Hejazi, Rudolph & van der Laan (2021), *Biometrika* 108(3): 627–641 —
  nonparametric efficient causal mediation with intermediate confounders (`moc`), Theorem 1
- Liu et al. (2024) — general targeted mediation with MTPs
"""

"""
    eif_psi_interventional(Q̄, Q_at_M, Q_obs, y, H_at, H_am, ρ_am) -> Vector

Uncentred EIF contributions for ψ(a_t, a_m).
"""
function eif_psi_interventional(
    Q̄::AbstractVector{<:Real},
    Q_at_M::AbstractVector{<:Real},
    Q_obs::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    H_at::AbstractVector{<:Real},
    H_am::AbstractVector{<:Real},
    ρ_am::AbstractVector{<:Real},
)
    Base.require_one_based_indexing(y, Q̄, Q_at_M, Q_obs, H_at, H_am, ρ_am)
    eachindex(y, Q̄, Q_at_M, Q_obs, H_at, H_am, ρ_am)  # check axes before @inbounds
    n = length(y)
    out = similar(Q̄, Float64)
    @inbounds for i in 1:n
        resid_y = y[i] - Q_obs[i]
        resid_m = Q_at_M[i] - Q̄[i]
        out[i] = H_at[i] * ρ_am[i] * resid_y + H_am[i] * resid_m + Q̄[i]
    end
    return out
end

"""
    eif_psi_interventional(Q̄, Q_ym, Q_z_at_M, Q_obs, y, H_at, H_am, ρ_am) -> Vector

Uncentred EIF contributions for `ψ(a_t, a_m)` with intermediate confounders `Z`
(`moc`), following Díaz, Hejazi, Rudolph & van der Laan (2021, *Biometrika*,
Theorem 1):
`H_at * ρ_am * (Y - Q_obs) + H_at * (Q_ym - Q̄) + H_am * (Q_z_at_M - Q̄) + Q̄`.
"""
function eif_psi_interventional(
    Q̄::AbstractVector{<:Real},
    Q_ym::AbstractVector{<:Real},
    Q_z_at_M::AbstractVector{<:Real},
    Q_obs::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    H_at::AbstractVector{<:Real},
    H_am::AbstractVector{<:Real},
    ρ_am::AbstractVector{<:Real},
)
    Base.require_one_based_indexing(y, Q̄, Q_ym, Q_z_at_M, Q_obs, H_at, H_am, ρ_am)
    eachindex(y, Q̄, Q_ym, Q_z_at_M, Q_obs, H_at, H_am, ρ_am)  # check axes before @inbounds
    n = length(y)
    out = similar(Q̄, Float64)
    @inbounds for i in 1:n
        resid_y = y[i] - Q_obs[i]
        resid_z = Q_ym[i] - Q̄[i]
        resid_m = Q_z_at_M[i] - Q̄[i]
        out[i] = H_at[i] * ρ_am[i] * resid_y +
            H_at[i] * resid_z +
            H_am[i] * resid_m +
            Q̄[i]
    end
    return out
end

"""
    mediator_density_ratio_vs_obs(m_obs, μ_pol, μ_obs, σ; trunc) -> Vector

`g(M|a_pol,·) / g(M|A_obs,·)` under independent Gaussian mediator conditionals.
Pass a numeric `trunc` (default `5.0`) to retain the capped ratio. `trunc=nothing`
computes an uncapped log-density ratio and raises `DomainError` when it cannot be
represented as a finite `Float64`.
"""
function mediator_density_ratio_vs_obs(
    m_obs::AbstractMatrix{<:Real},
    μ_pol::AbstractMatrix{<:Real},
    μ_obs::AbstractMatrix{<:Real},
    σ::Vector{Float64};
    trunc::Union{Nothing, Real} = 5.0,
)
    n, p = size(m_obs)
    r = ones(n)
    if trunc === nothing
        log_r = zeros(n)
        for j in 1:p
            isfinite(σ[j]) || throw(DomainError(
                σ[j], "uncapped mediator density ratio requires a finite residual standard deviation",
            ))
            σj = max(σ[j], 1e-6)
            for i in 1:n
                μp = μ_pol[i, j]
                μo = μ_obs[i, j]
                all(isfinite, (m_obs[i, j], μp, μo)) || throw(DomainError(
                    (m_obs[i, j], μp, μo),
                    "uncapped mediator density ratio requires finite observations and means",
                ))
                isequal(μp, μo) && continue
                Δμ = (μp - μo) / σj
                z_pol = (m_obs[i, j] - μp) / σj
                z_obs = (m_obs[i, j] - μo) / σj
                contribution = Δμ * (z_pol / 2 + z_obs / 2)
                isfinite(contribution) || throw(DomainError(
                    contribution,
                    "uncapped mediator density ratio is not representable in Float64",
                ))
                log_r[i] += contribution
            end
        end
        lower_log = log(nextfloat(0.0))
        upper_log = log(floatmax(Float64))
        for i in eachindex(log_r)
            (isfinite(log_r[i]) && lower_log <= log_r[i] <= upper_log) || throw(DomainError(
                log_r[i],
                "uncapped mediator density ratio is not representable in Float64",
            ))
        end
        return exp.(log_r)
    end
    for j in 1:p
        σj = max(σ[j], 1e-6)
        for i in 1:n
            num = CausalTargeted.MediationSPI.gaussian_density(m_obs[i, j], μ_pol[i, j], σj)
            den = max(CausalTargeted.MediationSPI.gaussian_density(m_obs[i, j], μ_obs[i, j], σj), 1e-12)
            r[i] *= clamp(num / den, 1 / trunc, trunc)
        end
    end
    return r
end

"""
    mediator_marginal_density_ratio_vs_obs(m_obs, μ_pol_draws, μ_obs, σ; trunc=5.0) -> Vector

Monte Carlo mixture estimate of `p_M(M | a_pol, W) / p(M | A_obs, Z_obs, W)`
when intermediate confounders `moc` are present, where `μ_pol_draws` is a vector
of `n × p` conditional mediator mean matrices evaluated at draws `Z^(s) ~ P(Z | a_pol, W)`.
"""
function mediator_marginal_density_ratio_vs_obs(
    m_obs::AbstractMatrix{<:Real},
    μ_pol_draws::AbstractVector{<:AbstractMatrix{<:Real}},
    μ_obs::AbstractMatrix{<:Real},
    σ::Vector{Float64};
    trunc::Union{Nothing, Real} = 5.0,
)
    isempty(μ_pol_draws) && throw(ArgumentError("μ_pol_draws must contain at least one draw"))
    trunc === nothing || (isfinite(trunc) && trunc >= 1) ||
        throw(ArgumentError("trunc must be finite and at least one"))
    n, p = size(m_obs)
    S = length(μ_pol_draws)
    length(σ) == p && size(μ_obs) == (n, p) && all(m -> size(m) == (n, p), μ_pol_draws) ||
        throw(DimensionMismatch("each mean must match the observations and each mediator needs a scale"))
    all(x -> isfinite(x) && x >= 0, σ) || throw(DomainError(σ, "invalid mediator residual scales"))
    scales = max.(σ, 1e-6)
    lower_log = log(nextfloat(0.0))
    upper_log = log(floatmax(Float64))
    log_lo = trunc === nothing ? -Inf : log(1 / Float64(trunc))
    log_hi = trunc === nothing ? Inf : log(Float64(trunc))
    r = Vector{Float64}(undef, n)
    log_draws = Vector{Float64}(undef, S)
    for i in 1:n
        for s in 1:S
            μ_pol = μ_pol_draws[s]
            acc = 0.0
            for j in 1:p
                σj = scales[j]
                μp = μ_pol[i, j]
                μo = μ_obs[i, j]
                all(isfinite, (m_obs[i, j], μp, μo)) || throw(DomainError(
                    (m_obs[i, j], μp, μo), "mediator observations and means must be finite",
                ))
                isequal(μp, μo) && continue
                Δμ = (μp - μo) / σj
                z_pol = (m_obs[i, j] - μp) / σj
                z_obs = (m_obs[i, j] - μo) / σj
                acc += Δμ * (z_pol / 2 + z_obs / 2)
            end
            if isnan(acc) || (trunc === nothing && !isfinite(acc))
                throw(DomainError(
                    acc, "mediator log-density ratio is not representable in Float64",
                ))
            end
            log_draws[s] = acc
        end
        m_max = maximum(log_draws)
        if !isfinite(m_max)
            trunc === nothing && throw(DomainError(
                m_max, "uncapped mediator density ratio is not representable in Float64",
            ))
            r[i] = m_max > 0 ? Float64(trunc) : 1 / Float64(trunc)
            continue
        end
        avg_scaled = 0.0
        @inbounds for s in 1:S
            avg_scaled += exp(log_draws[s] - m_max)
        end
        log_r = m_max + log(avg_scaled / S)
        if trunc === nothing
            (isfinite(log_r) && lower_log <= log_r <= upper_log) || throw(DomainError(
                log_r, "uncapped mediator density ratio is not representable in Float64",
            ))
            r[i] = exp(log_r)
        else
            r[i] = clamp(exp(clamp(log_r, log_lo, log_hi)), 1 / Float64(trunc), Float64(trunc))
        end
    end
    return r
end

"""
    decompose_mediation_eif(ic10, ic00, ic11) -> NamedTuple

Map ψ EIF vectors to NDE / NIE / TE uncentred influence contributions.
"""
function decompose_mediation_eif(
    ic10::AbstractVector{<:Real},
    ic00::AbstractVector{<:Real},
    ic11::AbstractVector{<:Real},
)
    nde = ic10 .- ic00
    nie = ic11 .- ic10
    te = ic11 .- ic00
    return (nde = nde, nie = nie, te = te)
end
