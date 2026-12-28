using CausalMediation, DataFrames, Random, Statistics

"""
    foraging_mediation_example(; K=160, rng=MersenneTwister(2026))

Synthetic experiment with six animals per enclosure. Randomised enrichment
affects early activity, subsequent foraging time and later body mass gain.
The activity and foraging measures are standardised. The coefficients are
illustrative and do not come from a particular species or study.
"""
function foraging_mediation_example(; K=160, rng=MersenneTwister(2026))
    n = 6
    enclosure = repeat(1:K, inner=n)
    enrichment = repeat(Int.(rand(rng, Bool, K)), inner=n)
    activity = 0.1 .* enrichment .+ 0.1 .* randn(rng, K)[enclosure] .+ 0.45 .* randn(rng, n*K)
    foraging = 0.2 .* enrichment .+ 0.15 .* activity .+
        0.1 .* randn(rng, K)[enclosure] .+ 0.65 .* randn(rng, n*K)
    group_sum = vec(sum(reshape(foraging, n, K); dims=1))
    peer_mean = (group_sum[enclosure] .- foraging) ./ (n - 1)
    gain = 0.4 .* enrichment .+ 0.2 .* activity .+ 0.6 .* foraging .+
        0.25 .* peer_mean .+ 0.2 .* randn(rng, K)[enclosure] .+ 0.3 .* randn(rng, n*K)
    data = DataFrame(; enclosure, enrichment, activity, foraging, gain)
    spec = ClusterMediationSpec(:enrichment, :gain; cluster=:enclosure,
        mediator=:foraging, confounder=:activity, π=0.5, weighting=:cluster)
    # In this additive model, setting the mediator distribution also removes
    # the activity → foraging pathway, leaving the activity → gain pathway.
    Δm = 0.2 + 0.15 * 0.1
    ide = 0.4 + 0.2 * 0.1
    iime, isme = 0.6 * Δm, 0.25 * Δm
    iie = iime + isme
    truth = (; ide, iie, iime, isme, stochastic_total=ide+iie, te=ide+iie)
    result = run_cluster_mediation(spec, data; folds=3, rng)
    return (; data, spec, truth, result)
end
