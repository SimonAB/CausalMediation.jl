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
            u_cap = CausalDynamics.joint_uncertainty(fit)
            @test u_cap.status === :truncated_weights
            @test CausalDynamics.joint_covariance(u_cap) === nothing
            @test u_cap.labels == [:nde, :nie, :te]
            @test u_cap.estimate == [fit.estimates.nde, fit.estimates.nie, fit.estimates.te]
        else
            @test joint.covariance[3,3] ≈ fit.se.te^2
            @test joint.covariance[3,3] ≈ fit.se.nde^2 + fit.se.nie^2 + 2joint.covariance[1,2]
            ctx = (population=:study, unit=:subject, conditioning=:baseline, pairing=:mediation)
            u = CausalDynamics.joint_uncertainty(collect(joint.labels), joint.point;
                kind=:sampling, context=ctx, covariance=joint.covariance)
            null_c = CausalDynamics.contrast_uncertainty(u, (nde=1.0, nie=1.0, te=-1.0))
            @test null_c.status === :available
            @test 0.0 <= only(CausalDynamics.joint_covariance(null_c)) <= 1e-14

            expected_diff_var = var(fit.influence.nde .- fit.influence.nie) / length(fit.influence.nde)
            for ret in (false, true)
                u_fit = CausalDynamics.joint_uncertainty(fit; retain = ret)
                @test u_fit.status === :available
                @test u_fit.labels == [:nde, :nie, :te]
                @test u_fit.estimate ≈ [fit.estimates.nde, fit.estimates.nie, fit.estimates.te]
                @test Matrix(CausalDynamics.joint_covariance(u_fit)) ≈ joint.covariance
                @test isnothing(u_fit.rows) == !ret

                null_fit = CausalDynamics.contrast_uncertainty(u_fit, (nde = 1.0, nie = 1.0, te = -1.0))
                @test null_fit.status === :available
                @test 0.0 <= only(CausalDynamics.joint_covariance(null_fit)) <= 1e-14

                diff_fit = CausalDynamics.contrast_uncertainty(u_fit, (nde = 1.0, nie = -1.0, te = 0.0))
                @test diff_fit.status === :available
                @test diff_fit.estimate ≈ [fit.estimates.nde - fit.estimates.nie]
                @test only(CausalDynamics.joint_covariance(diff_fit)) ≈ expected_diff_var
            end

            u_ctx = CausalDynamics.joint_uncertainty(fit; context = ctx)
            @test u_ctx.metadata.context == ctx
        end
    end

    nan_est = (nde = NaN, nie = NaN, te = NaN)
    nan_se = (nde = NaN, nie = NaN, te = NaN, inference_status = :insufficient_overlap)
    nan_ic = (nde = fill(NaN, 4), nie = fill(NaN, 4), te = fill(NaN, 4))
    nan_fit = MediationResult(spec, nan_est, nan_se, nan_ic, (; inference_status = :insufficient_overlap), DataFrame())
    u_nan = CausalDynamics.joint_uncertainty(nan_fit)
    @test u_nan.status === :insufficient_overlap
    @test CausalDynamics.joint_covariance(u_nan) === nothing
    @test u_nan.labels == [:nde, :nie, :te]
    @test all(isnan, u_nan.estimate)
end
