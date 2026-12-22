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
    overlap = metadata(one_step, "categorical_overlap")
    @test overlap.reason === :none
    @test overlap.weak_conditional_overlap === false
    @test overlap.warning_reason === nothing
    @test overlap.arms == (0.0, 1.0)
    @test overlap.mediator_levels == ["high", "low", "mid"]
    @test sum(overlap.training_counts) == [40 240 120; 200 40 160]
    @test overlap.weights.cross_arm.effective_sample_size >= overlap.limits.min_effective_sample_size
    @test overlap.weights.reference.ess_fraction > 0.5
    @test overlap.weights.active.ess_fraction > 0.5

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
    @test result.diagnostics.categorical_overlap == metadata(result.table, "categorical_overlap")
    @test_throws ArgumentError mediation_sensitivity(result)

    capped = run_mediation(
        spec, factor; estimator = :onestep, folds = 2, learners = (:glm,), rng = StableRNG(913),
    )
    @test capped.se.inference_status === :truncated_weights
    @test isnan(capped.se.nie)
    @test all(isnan, capped.influence.nie)
    @test capped.diagnostics.categorical_overlap.weights == result.diagnostics.categorical_overlap.weights

    @testset "Overlap screening" begin
        sparse = filter(row -> row.A == 0 || row.M != "low", df)
        push!(sparse, (1, "low", "open", 3.0))
        function one_step_fit(data; weight_truncation = false)
            return run_mediation_scalar(data, :A, :Y; options..., estimator = :onestep,
                weight_truncation, rng = StableRNG(913))
        end
        function check_refused(table, reason)
            @test all(==("insufficient_overlap"), table.inference_status)
            @test all(isnan, Matrix(table[:, [:estimate, :se, :lower, :upper]]))
            diag = metadata(table, "categorical_overlap")
            @test diag.reason === reason
            return diag
        end
        diag = check_refused(one_step_fit(sparse), :sparse_training_cells)
        @test sum(count[2, 2] for count in diag.training_counts) == 1
        @test diag.weights === nothing
        @test diag.squared_influence_share === nothing
        @test diag.weak_conditional_overlap === false
        @test diag.warning_reason === nothing
        check_refused(one_step_fit(sparse; weight_truncation = true), :sparse_training_cells)
        check_refused(one_step_fit(filter(row -> row.A == 0, df)), :sparse_training_cells)

        sparse_factor = filter(row -> row.A == "reference" || row.M != "low", factor)
        failed = run_mediation(spec, sparse_factor; estimator = :onestep, folds = 2,
            learners = (:glm,), weight_truncation = false, rng = StableRNG(913))
        @test failed.se.inference_status === :insufficient_overlap
        @test all(isnan, values(failed.estimates))
        @test all(score -> all(isnan, score), values(failed.influence))
        @test failed.diagnostics.categorical_overlap.reason === :sparse_training_cells
        identical = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W],
            policy_d0 = discrete_static_policy("reference"),
            policy_d1 = discrete_static_policy("reference"))
        null_fit = run_mediation(identical, sparse_factor; estimator = :onestep,
            folds = 2, learners = (:glm,), weight_truncation = false, rng = StableRNG(913))
        @test null_fit.se.inference_status === :trivial
        @test all(iszero, values(null_fit.estimates))
        @test !haskey(null_fit.diagnostics, :categorical_overlap)

        confounded = DataFrames.transform(df, :A => ByRow(string) => :W)
        diag = check_refused(one_step_fit(confounded), :unstable_weights)
        @test all(count -> minimum(count) >= diag.limits.min_training_count, diag.training_counts)
        @test diag.weights.active.mean_weight < diag.limits.min_mean_weight

        outlier = copy(df)
        outlier.Y[1] += 1e6
        diag = check_refused(one_step_fit(outlier), :concentrated_influence)
        @test maximum(values(diag.squared_influence_share)) > diag.limits.max_squared_influence_share

        # Moderate-strong confounding where all training counts pass and status is :available,
        # yet conditional overlap is weak enough to trigger the structured warning.
        rng_weak = StableRNG(31201)
        n_weak = 400
        w_weak = randn(rng_weak, n_weak)
        a_weak = Int.(rand(rng_weak, n_weak) .< 1 ./ (1 .+ exp.(-1.5 .* w_weak)))
        u_weak = rand(rng_weak, n_weak)
        m_weak = ifelse.(u_weak .< ifelse.(a_weak .== 1, 0.25, 0.55), "low",
            ifelse.(u_weak .< ifelse.(a_weak .== 1, 0.60, 0.85), "mid", "high"))
        y_weak = 2.0 .* a_weak .+ w_weak .+ (m_weak .== "mid") .+ 3.0 .* (m_weak .== "high") .+
            randn(rng_weak, n_weak)
        df_weak = DataFrame(A = a_weak, W = w_weak, M = m_weak, Y = y_weak)
        tab_weak = run_mediation_scalar(
            df_weak, :A, :Y; covar = [:W], mediators = [:M], folds = 3,
            learners = (:glm,), estimator = :onestep, weight_truncation = false,
            rng = StableRNG(31202),
        )
        @test all(==("available"), tab_weak.inference_status)
        @test all(isfinite, tab_weak.se)
        ov_weak = metadata(tab_weak, "categorical_overlap")
        @test ov_weak.reason === :none
        @test all(count -> minimum(count) >= ov_weak.limits.min_training_count, ov_weak.training_counts)
        @test ov_weak.weak_conditional_overlap === true
        @test ov_weak.warning_reason isa String
        @test occursin("Weak conditional overlap", ov_weak.warning_reason)
    end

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
