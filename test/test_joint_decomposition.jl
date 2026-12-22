using Test, DataFrames, Statistics, CausalMediation, StableRNGs
import CausalDynamics, CausalTargeted

@testset "Sampling covariance of an additive decomposition" begin
    d0 = CausalTargeted.discrete_recode_policy(Dict("1" => "0"))
    d1 = CausalTargeted.discrete_recode_policy(Dict("0" => "1"))
    spec = MediationSpec(:A, :Y; mediators=[:M], covariates=[:W], policy_d0=d0, policy_d1=d1)
    d = [0., 1., 2., 3.]
    for sign in (-1., 1.)
        i = sign .* d .+ 1
        point, se, ic = CausalMediation._summarise_mediation_influence(d, i, d+i, ones(4))
        make(ic, se=se) = MediationResult(spec, point, se, ic, (;), DataFrame())
        joint = joint_decomposition(make(ic))
        @test joint.status === :available
        @test joint.covariance[1,2] ≈ sign*var(d)/4
        @test joint.covariance[3,3] ≈ (1+sign)^2 * var(d)/4
        @test joint.covariance * [1,1,-1] ≈ zeros(3) atol=1e-12
        @test joint_decomposition(make(merge(ic,(te=reverse(ic.te) .+ 1,)))).status === :nonadditive_scores
        @test joint_decomposition(make(merge(ic,(te=[0.],)))).covariance === nothing
        @test joint_decomposition(make(ic,merge(se,(te=100.,)))).status === :inconsistent_variance
        empty_ic = (nde=Float64[], nie=Float64[], te=Float64[])
        @test joint_decomposition(make(empty_ic)).status === :no_joint_scores
        for reason in (:truncated_weights,:insufficient_overlap,:unsupported_policy)
            withheld = joint_decomposition(make(ic,merge(se,(inference_status=reason,))))
            @test withheld.status === reason
            @test withheld.point == point
            @test isnothing(withheld.covariance)
        end
    end
    rng = StableRNG(242)
    w = randn(rng, 360)
    a = rand(rng, 0:1, length(w))
    m = 0.2w + 0.3a + randn(rng, length(w))
    data = DataFrame(A=string.(a), M=m, W=w, Y=0.2a+0.5m+randn(rng,length(w)))
    for capped in (false,true)
        fit = run_mediation(spec,data; estimator=:onestep,learners=(:glm,:mean),folds=2,
            n_mc=8,parallel=false,rng=StableRNG(243),weight_truncation=capped)
        joint = joint_decomposition(fit)
        @test joint.status === (capped ? :truncated_weights : :available)
        if capped
            @test isnothing(joint.covariance)
        else
            @test joint.covariance[3,3] ≈ fit.se.te^2
            @test joint.covariance[3,3] ≈ fit.se.nde^2 + fit.se.nie^2 + 2joint.covariance[1,2]
            ctx = (population=:study, unit=:subject, conditioning=:baseline, pairing=:mediation)
            u = CausalDynamics.joint_uncertainty(collect(joint.labels), joint.point;
                kind=:sampling, context=ctx, covariance=joint.covariance)
            null_c = CausalDynamics.contrast_uncertainty(u, (nde=1.0, nie=1.0, te=-1.0))
            @test null_c.status === :available
            @test 0.0 <= only(CausalDynamics.joint_covariance(null_c)) <= 1e-14
        end
    end
end
