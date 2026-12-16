using CausalTargeted: discrete_static_policy

@testset "Categorical mediator interventional effects" begin
    df = DataFrame(A = Int[], M = String[], W = String[], Y = Float64[])
    for (arm, counts) in enumerate(([6, 3, 1], [1, 4, 5]))
        a = arm - 1
        for (level, count, effect) in zip(["low", "mid", "high"], counts, [0, 1, 3])
            for w in ("open", "closed"), _ in 1:(20 * count)
                push!(df, (a, level, w, 2a + effect + (w == "open")))
            end
        end
    end
    options = (covar = [:W], mediators = [:M], folds = 2, learners = (:glm,))
    effect_value(table, label, column = :estimate) = only(table[table.effect .== label, column])

    plugin = run_mediation_scalar(df, :A, :Y; options..., n_mc = 1, rng = StableRNG(913))
    @test effect_value(plugin, "NDE") ≈ 2.0 atol = 1e-8
    @test effect_value(plugin, "NIE") ≈ 1.3 atol = 0.15
    @test effect_value(plugin, "TE") ≈
        effect_value(plugin, "NDE") + effect_value(plugin, "NIE")
    @test all(isnan, plugin.se)
    @test isequal(
        plugin, run_mediation_scalar(df, :A, :Y; options..., n_mc = 40, rng = StableRNG(913)),
    )
    @test_throws ArgumentError mediation_sensitivity(plugin)

    one_step = run_mediation_scalar(
        df, :A, :Y; options..., estimator = :onestep, weight_truncation = false,
        rng = StableRNG(913),
    )
    @test all(==("available"), one_step.inference_status)
    @test all(isfinite, one_step.se)
    @test effect_value(one_step, "NDE") ≈ 2.0 atol = 1e-8
    @test effect_value(one_step, "NIE") ≈ 1.3 atol = 0.15

    factor = DataFrames.transform(df, :A => ByRow(a -> a == 0 ? "reference" : "active") => :A)
    spec = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W],
        policy_d0 = discrete_static_policy("reference"),
        policy_d1 = discrete_static_policy("active"))
    result = run_mediation(
        spec, factor; estimator = :onestep, folds = 2, learners = (:glm,),
        weight_truncation = false, rng = StableRNG(913),
    )
    @test result.se.inference_status === :available
    @test result.estimates.nie ≈ effect_value(one_step, "NIE") atol = 1e-8
    @test result.estimates.nde ≈ effect_value(one_step, "NDE") atol = 1e-8
    @test length(result.influence.te) == nrow(df)
    @test all(isfinite, result.influence.te)
    @test_throws ArgumentError mediation_sensitivity(result)

    capped = run_mediation(
        spec, factor; estimator = :onestep, folds = 2, learners = (:glm,), rng = StableRNG(913),
    )
    @test capped.se.inference_status === :truncated_weights
    @test isnan(capped.se.nie)
    @test all(isnan, capped.influence.nie)

    shift_grid = run_mediation_grid(
        df, :A, :Y; options..., deltas = [0.0, 1.0], shift_scale = "raw",
        lower_q = 0.0, upper_q = 1.0, parallel = false, rng = StableRNG(913),
    )
    @test all(isfinite, shift_grid.est)
    @test only(shift_grid[(shift_grid.delta .== 1.0) .& (shift_grid.estimand .== "TE"), :est]) ≈
        effect_value(plugin, "TE") / 2 atol = 0.15

    post = DataFrames.transform(df, [:A, :W] => ByRow((a, w) -> a + (w == "open")) => :Z)
    with_moc = run_mediation_scalar(
        post, :A, :Y; options..., moc = [:Z], n_mc = 4, rng = StableRNG(913),
    )
    @test effect_value(with_moc, "TE") ≈ effect_value(plugin, "TE") atol = 0.15
    @test all(isnan, with_moc.se)
    @test_throws ArgumentError run_mediation_scalar(
        post, :A, :Y; options..., moc = [:Z], estimator = :onestep,
    )
    @test_throws ArgumentError run_mediation_scalar(df, :A, :Y; options..., effect = NaturalMediation())
    @test_throws ArgumentError run_mediation_scalar(
        df, :A, :Y; covar = Symbol[], mediators = [:M, :W],
    )
end
