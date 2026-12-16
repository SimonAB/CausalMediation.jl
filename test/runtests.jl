using Test
using CausalMediation
using CausalTargeted:
    SMALL_N_SL_LEARNERS, DEFAULT_SL_LEARNERS, effective_sd_shift,
    fit_covariate_schema, fit_super_learner, design_matrix,
    discrete_recode_policy, DiscreteTreatmentPolicy, ShiftPolicy
using CausalDynamics
using DataFrames
using Graphs
using StableRNGs
using Statistics

const _CORE_ONLY = get(ENV, "CAUSALMEDIATION_CORE_ONLY", "0") == "1"

@testset "CausalMediation" begin
    include("test_cluster_mediation.jl")
    include("test_bayesian_cluster_mediation.jl")
    include("test_mediation_oracles.jl")
    include("test_truncation_contract.jl")
    @testset "mediation sweep validation" begin
        good = DataFrame(n_mc = [16], estimand = ["TE"], est = [0.2], se = [0.1])
        @test validate_mediation_sweep(good).valid
        bad = DataFrame(n_mc = [0], estimand = ["TE"], est = [NaN], se = [-1.0])
        result = validate_mediation_sweep(bad)
        @test !result.valid
        @test length(result.issues) == 3
    end
    @testset "effect gates" begin
        spec = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], moc = [:L],
            effect = NaturalMediation())
        @test_throws ArgumentError assert_natural_admissible!(spec)
        a = assumptions(MediationSpec(:A, :Y; mediators = [:M], covariates = [:W]))
        @test a.natural_admissible
    end

    @testset "binary mediation scalar" begin
        df, truth = CausalMediation.simulate_mediation(300; rng = StableRNG(2))
        res = CausalMediation.run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M],
            folds = 2, n_mc = 8, estimator = :onestep,
            learners = SMALL_N_SL_LEARNERS, rng = StableRNG(2),
        )
        te = only(res[res.effect .== "TE", :estimate])
        @test abs(te - truth.te) < 0.35
    end

    @testset "continuous MTP full EIF" begin
        df, truth = CausalMediation.simulate_continuous_mtp_mediation(600; rng = StableRNG(3))
        eff = effective_sd_shift(df.A, 1.0)
        t = truth.effects(eff)
        grid = CausalMediation.run_mediation_grid(
            df, :A, :Y;
            covar = [:W], mediators = [:M],
            deltas = [1.0], folds = 3, n_mc = 48,
            estimator = :onestep,
            learners = (:glm, :mean),
            parallel = false, cache_nuisances = false, rng = StableRNG(3),
        )
        te = only(filter(r -> r.estimand == "TE", eachrow(grid))).est
        @test abs(te - t.te) < 0.45
    end

    @testset "moc intermediate confounding" begin
        df, truth = CausalMediation.simulate_intermediate_confounding_mediation(600; rng = StableRNG(12))
        ora = truth.oracle(1.0)
        r = CausalMediation.run_mediation_grid(
            df, :A, :Y;
            covar = [:W], mediators = [:M], moc = [:L],
            deltas = [1.0], folds = 3, n_mc = 64,
            estimator = :onestep,
            learners = (:glm, :mean),
            parallel = false, cache_nuisances = false, rng = StableRNG(12),
        )
        nde = only(filter(row -> row.estimand == "NDE", eachrow(r))).est
        te = only(filter(row -> row.estimand == "TE", eachrow(r))).est
        @test abs(nde - ora.nde) < 0.50
        @test abs(te - ora.te) < 0.55
    end

    @testset "natural / organic / CDE / RT dispatch" begin
        df, _ = CausalMediation.simulate_mediation(200; rng = StableRNG(4))
        for eff in (NaturalMediation(), OrganicMediation(), ControlledDirect(:M => 0.0))
            spec = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], effect = eff)
            res = run_mediation(spec, df; deltas = [1.0], folds = 2, n_mc = 4,
                estimator = eff isa ControlledDirect ? :plugin : :onestep,
                learners = SMALL_N_SL_LEARNERS, parallel = false, rng = StableRNG(4))
            @test nrow(res.table) >= 3
            d = decompose(res)
            @test haskey(d, :te)
        end
        @test_throws ArgumentError run_mediation(
            MediationSpec(:A, :Y; mediators = [:M], covariates = [:W],
                effect = RecantingTwinMediation()),
            DataFrame(); deltas = [1.0], folds = 2, n_mc = 4,
            estimator = :onestep, learners = SMALL_N_SL_LEARNERS,
            parallel = false, rng = StableRNG(4),
        )
        tt = target_trial_mediation(
            :A, :Y;
            mediators = [:M], covariates = [:W],
            intervention_d0 = -0.25, intervention_d1 = 0.75,
        )
        @test tt.effect isa InterventionalMediation
        @test tt.policy_d0 isa TrialShiftPolicy
        @test tt.policy_d1 isa TrialShiftPolicy
        @test tt.policy_d0 != tt.policy_d1
        @test tt.policy_d0.shift == -0.25
        @test tt.policy_d1.shift == 0.75

        tt_struct = TargetTrialMediation(
            :A, :Y;
            mediators = [:M], covariates = [:W],
            intervention_d0 = -0.25, intervention_d1 = 0.75,
        )
        tt_from_struct = MediationSpec(tt_struct)
        @test tt_from_struct.policy_d0 == tt.policy_d0
        @test tt_from_struct.policy_d1 == tt.policy_d1

        df_tt, _ = CausalMediation.simulate_continuous_mtp_mediation(240; rng = StableRNG(94))
        res_tt = run_mediation(
            tt, df_tt;
            folds = 2, n_mc = 16, estimator = :onestep,
            learners = (:glm, :mean), parallel = false, rng = StableRNG(95),
        )
        d_tt = decompose(res_tt)
        @test isfinite(d_tt.te) && abs(d_tt.te) > 1e-2
        @test only(unique(res_tt.table.delta)) ≈ 1.0

        tt_same = target_trial_mediation(
            :A, :Y;
            mediators = [:M], covariates = [:W],
            intervention_d0 = 0.5, intervention_d1 = 0.5,
        )
        @test tt_same.policy_d0 == tt_same.policy_d1
        res_same = run_mediation(
            tt_same, df_tt;
            folds = 2, n_mc = 8, estimator = :onestep,
            learners = (:glm, :mean), parallel = false, rng = StableRNG(95),
        )
        @test decompose(res_same).te == 0.0
    end

    @testset "identify natural vs interventional" begin
        g = SimpleDiGraph(5)
        add_edge!(g, 5, 1); add_edge!(g, 5, 4)
        add_edge!(g, 1, 2); add_edge!(g, 2, 3); add_edge!(g, 3, 4)
        add_edge!(g, 1, 3); add_edge!(g, 1, 4); add_edge!(g, 2, 4)
        names = Dict(1 => :A, 2 => :L, 3 => :M, 4 => :Y, 5 => :W)
        @test_throws IdentificationError identify(
            g, MediationQuery(:A, :Y, [:M]; effect_kind = :natural); node_names = names,
        )
        id = identify(
            g, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional); node_names = names,
        )
        @test id.strategy === :mediation_interventional
        @test :L in id.moc || :L in Symbol.(id.moc)
    end

    @testset "riesz stub without Lux" begin
        @test riesz_available() == false
        @test_throws ErrorException fit_riesz_representer(randn(10, 2), randn(10))
    end
    if !_CORE_ONLY
        @eval using Lux
        @testset "riesz Lux extension" begin
            @test Base.get_extension(CausalMediation, :CausalMediationLuxExt) !== nothing
            @test riesz_available() == true
            rng_r = StableRNG(707)
            X_r = randn(rng_r, 80, 3)
            y_r = 0.5 .* X_r[:, 1] .- 0.3 .* X_r[:, 2] .+ 0.2 .* sin.(X_r[:, 3])
            fit = fit_riesz_representer(X_r, y_r; hidden = 16, lambda = 1e-3, rng = StableRNG(708))
            @test fit.kind === :lux_riesz_mlp
            @test fit.model isa Lux.Chain
            yhat = fit.predict(X_r)
            @test length(yhat) == size(X_r, 1)
            @test all(isfinite, yhat)
            @test mean(abs2, yhat .- y_r) < 0.05
        end
    end

    @testset "string covariate schema" begin
        rng = StableRNG(20)
        W_numeric = Float64.(rand(rng, 0:1, 250))
        W = string.(Int.(W_numeric))
        p = 1 ./ (1 .+ exp.(-(-0.5 .+ W_numeric)))
        A = Float64.(rand(rng, 250) .< p)
        M = 0.5 .* A .+ 0.7 .* W_numeric .+ 0.5 .* randn(rng, 250)
        Y = 0.4 .* A .+ 0.6 .* M .+ 0.8 .* W_numeric .+ 0.5 .* randn(rng, 250)
        df = DataFrame(W = W, A = A, M = M, Y = Y)
        truth = (te = 0.4 + 0.6 * 0.5,)

        categorical_schema = fit_covariate_schema(df, [:W])
        numeric_df = DataFrame(W = W_numeric)
        numeric_schema = fit_covariate_schema(numeric_df, [:W])
        @test design_matrix(categorical_schema, df) == design_matrix(numeric_schema, numeric_df)

        res = CausalMediation.run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M],
            folds = 2, n_mc = 8,
            estimator = :onestep,
            learners = (:glm, :mean),
            rng = StableRNG(20),
        )
        te = only(res[res.effect .== "TE", :estimate])
        @test isfinite(te)
        @test abs(te - truth.te) < 0.35
    end

    function _mar_missing_y!(df, rng; intercept, slope)
        df.Y = Vector{Union{Float64, Missing}}(df.Y)
        p_miss = 1.0 ./ (1.0 .+ exp.(-(intercept .+ slope .* df.W)))
        for i in 1:nrow(df)
            rand(rng) < p_miss[i] && (df.Y[i] = missing)
        end
        return df
    end

    @testset "MAR outcome IPCW" begin
        df, truth = CausalMediation.simulate_mediation(280; rng = StableRNG(21))
        _mar_missing_y!(df, StableRNG(22); intercept = -1.2, slope = 0.9)
        drop = CausalMediation.run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M],
            folds = 2, n_mc = 8, estimator = :onestep,
            learners = (:glm, :mean), handle_missing = :drop, rng = StableRNG(23),
        )
        ipcw = CausalMediation.run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M],
            folds = 2, n_mc = 8, estimator = :onestep,
            learners = (:glm, :mean), handle_missing = :ipcw, rng = StableRNG(23),
        )
        te_drop = only(drop[drop.effect .== "TE", :estimate])
        te_ipcw = only(ipcw[ipcw.effect .== "TE", :estimate])
        @test isfinite(te_drop)
        @test isfinite(te_ipcw)
        @test !isapprox(te_drop, te_ipcw; atol = 1e-10)
        @test abs(te_ipcw - truth.te) < 0.35
    end

    @testset "conjugate bootstrap handle_missing (CM#4)" begin
        df, truth = CausalMediation.simulate_mediation(200; rng = StableRNG(31))
        _mar_missing_y!(df, StableRNG(32); intercept = -1.0, slope = 0.7)
        drop = conjugate_mediation_bootstrap(
            df, :A, :Y, [:W], [:M];
            n_boot = 40, rng = StableRNG(33), handle_missing = :drop,
        )
        ipcw = conjugate_mediation_bootstrap(
            df, :A, :Y, [:W], [:M];
            n_boot = 40, rng = StableRNG(33), handle_missing = :ipcw,
        )
        te_drop = only(drop[drop.effect .== "TE", :estimate])
        te_ipcw = only(ipcw[ipcw.effect .== "TE", :estimate])
        @test isfinite(te_drop) && isfinite(te_ipcw)
        @test !isapprox(te_drop, te_ipcw; atol = 1e-10)
    end

    include("test_tmle3_contract.jl")

    @testset "categorical A interventional mediation" begin
        recode = discrete_recode_policy(Dict("2" => "1"))
        identity = discrete_recode_policy(Dict{String, String}())
        @test_throws ArgumentError MediationSpec(
            :A, :Y; mediators = [:M],
            policy_d0 = ShiftPolicy(), policy_d1 = recode,
        )
        @test_throws ArgumentError MediationSpec(
            :A, :Y; mediators = [:M],
            policy_d0 = identity, policy_d1 = recode,
            effect = NaturalMediation(),
        )
        spec_moc = MediationSpec(
            :A, :Y; mediators = [:M], moc = [:L],
            policy_d0 = identity, policy_d1 = recode,
        )
        @test spec_moc.moc == [:L]

        df_num, _ = CausalMediation.simulate_mediation(80; rng = StableRNG(60))
        spec_disc = MediationSpec(
            :A, :Y; mediators = [:M], covariates = [:W],
            policy_d0 = identity, policy_d1 = recode,
        )
        @test_throws ArgumentError run_mediation(
            spec_disc, df_num; folds = 2, n_mc = 2, learners = (:glm, :mean),
            rng = StableRNG(60),
        )

        df, truth = CausalMediation.simulate_categorical_a_mediation(400; rng = StableRNG(61))
        @test_throws ArgumentError run_mediation_grid(
            df, :A, :Y; covar = [:W], mediators = [:M], deltas = [1.0],
            folds = 2, n_mc = 2, learners = (:glm, :mean), parallel = false,
            rng = StableRNG(61),
        )
        res = run_mediation(
            spec_disc, df;
            folds = 3, n_mc = 24, estimator = :onestep,
            learners = (:glm, :mean), rng = StableRNG(61),
        )
        d = decompose(res)
        @test isfinite(d.nde) && isfinite(d.nie) && isfinite(d.te)
        @test abs(d.te - truth.te) < 0.40
        @test all(isnan, res.table.delta)

        g = SimpleDiGraph(4)
        add_edge!(g, 1, 2); add_edge!(g, 1, 3); add_edge!(g, 1, 4)
        add_edge!(g, 2, 3); add_edge!(g, 2, 4); add_edge!(g, 3, 4)
        names = Dict(1 => :W, 2 => :A, 3 => :M, 4 => :Y)
        id = identify(
            g, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional);
            node_names = names,
        )
        spec_id = spec_from_identification(id; policy_d0 = identity, policy_d1 = recode)
        @test spec_id.policy_d1 isa DiscreteTreatmentPolicy
        @test spec_id.covariates == [:W]
    end

    @testset "schema covariate mismatch (CM#7)" begin
        df, _ = CausalMediation.simulate_mediation(80; rng = StableRNG(50))
        schema_w = fit_covariate_schema(df, [:W])
        X = design_matrix(schema_w, df; treatment = :A)
        sl = fit_super_learner(X, Float64.(df.Y); learners = (:mean,), rng = StableRNG(51))
        @test_throws ArgumentError CausalMediation._predict_sl(
            sl, df, [:W, :M]; treatment = :A, schema = schema_w,
        )
        @test_throws ArgumentError conjugate_mediation_bootstrap(
            df[1:1, :], :A, :Y, [:W], [:M]; n_boot = 2, rng = StableRNG(52),
        )
    end

    include("test_representation_bridge.jl")
    include("test_semantic_paths.jl")
    include("test_review_regressions.jl")
    include("test_mediation_moc_se.jl")
    include("test_categorical_mediator.jl")
    if !_CORE_ONLY
        include("test_aqua.jl")
    end
end
