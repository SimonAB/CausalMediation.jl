using Test, CausalMediation, DataFrames, Random, Statistics, LinearAlgebra
import CausalDynamics

# Canonical targets/scores and intercept fluctuation: Ham, Cheng & Li (2026),
# Theorem 2, Table 1 and Appendix I.2. https://doi.org/10.48550/arXiv.2611.11903
# Fixtures below are independent analytic checks and our own synthetic DGP.

const CMCluster = CausalMediation

"""Independent Gaussian DGP with a treatment-dependent Z×M outcome interaction."""
function cluster_mediation_fixture(K; seed = 821)
    rng = MersenneTwister(seed)
    df = DataFrame(id = Int[], A = Int[], Z = Float64[], M = Float64[], Y = Float64[])
    for i in 1:K
        N = rand(rng, 4:7)
        A = rand(rng, Bool)
        Z = 0.3A .+ 0.25randn(rng) .+ 0.6randn(rng, N)
        M = 0.4A .+ 0.35Z .+ 0.2randn(rng) .+ 0.65randn(rng, N)
        peer_M = (sum(M) .- M) ./ (N - 1)
        Y = 0.5A .+ 0.2Z .+ 0.7M .+ 0.3peer_M .+
            0.15(1 + A) .* Z .* M .+ 0.12M .* peer_M .+ 0.25randn(rng, N)
        append!(df, DataFrame(id = fill(i, N), A = fill(Int(A), N), Z = Z, M = M, Y = Y))
    end
    μ_z(a) = 0.3a
    μ_m(a) = 0.4a + 0.35μ_z(a)
    v_peer = 0.35^2 * 0.25^2 + 0.2^2
    θ(a, a′) = 0.5a + 0.2μ_z(a) + μ_m(a′) +
        0.15(1 + a) * μ_z(a) * μ_m(a′) + 0.12(μ_m(a′)^2 + v_peer)
    τ = 0.5 + 0.2μ_z(1) + 0.7μ_m(1) + 0.3μ_m(0) +
        0.3μ_z(1) * μ_m(1) + 0.12μ_m(1) * μ_m(0)
    truth = (ide = θ(1, 0) - θ(0, 0), iie = θ(1, 1) - θ(1, 0),
        iime = τ - θ(1, 0), isme = θ(1, 1) - τ,
        stochastic_total = θ(1, 1) - θ(0, 0),
        te = θ(1, 1) - θ(0, 0) + 0.15 * 0.35 * (0.25^2 + 0.6^2))
    return df, truth
end

@testset "canonical cluster mediation" begin
    @testset "fold intercept fluctuation solves the weighted residual equation" begin
        W = [1.0, 3.0, 2.0]
        H = [2.0 0.5; 0.0 4.0; 1.0 0.0]
        R = [4.0 -1.0; 0.0 8.0; -1.0 0.0]
        ψ = [0.4 1.2; 0.7 -0.4; -0.2 0.8] + R
        original = copy(ψ)
        ε = CMCluster._stabilise_cluster_fold!(ψ, R, H, W)
        @test vec(sum(R - H .* ε'; dims = 1)) ≈ zeros(2) atol = 1e-12
        @test ψ ≈ original + (W .- H) .* ε'
        @test vec(sum(ψ; dims = 1)) ≈ vec(sum(original - R; dims = 1)) + sum(W) * ε
        @test_throws ArgumentError CMCluster._stabilise_cluster_fold!(copy(ψ), R, zeros(size(H)), W)
    end

    @testset "quadratic Gaussian integration retains covariance" begin
        # Basis: 1, x₁, x₂, x₁², x₁x₂, x₂².
        β = [1.0, 2.0, -1.0, 0.5, 3.0, -0.25]
        μ = [0.2, -0.4]
        Σ = [0.8 0.3; 0.3 0.7]
        expected = 1 + 2μ[1] - μ[2] + 0.5(μ[1]^2 + Σ[1, 1]) +
            3(μ[1] * μ[2] + Σ[1, 2]) - 0.25(μ[2]^2 + Σ[2, 2])
        @test CMCluster._cluster_quadratic_mean(β, μ, Σ) ≈ expected
        @test CMCluster._cluster_quadratic_mean(β, μ, zeros(2, 2)) ≈
            dot(β, CMCluster._cluster_polynomial(μ))
    end

    @testset "Theorem 2 scores preserve off-arm structural zeros" begin
        Y, η, ω = [2.0, 3.0], [1.0, 1.0], [4.0, 5.0]
        u = (u₁ = [0.4, 0.5], u₂ = [0.8, 0.9], u₃ = [0.2, 0.3])
        @test CMCluster._cluster_θ_score(0, Y, η, ω, u, 0.4, 1, 0) ≈
            (u.u₂ .- u.u₃) ./ 0.6 .+ u.u₃
        @test CMCluster._cluster_θ_score(1, Y, η, ω, u, 0.4, 1, 0) ≈
            (ω .* (Y .- η) .+ u.u₁ .- u.u₃) ./ 0.4 .+ u.u₃
        r = (r₁ = [0.4, 0.5], r₂ = [0.6, 0.7], r₃ = [0.8, 0.9], r₄ = [0.2, 0.3])
        @test CMCluster._cluster_τ_score(0, Y, η, ω, r, 0.4) ≈
            (r.r₃ .- r.r₄) ./ 0.6 .+ r.r₄
        @test CMCluster._cluster_τ_score(1, Y, η, ω, r, 0.4) ≈
            (ω .* (Y .- η) .+ r.r₁ .+ r.r₂ .- 2r.r₄) ./ 0.4 .+ r.r₄
    end

    @testset "population Gaussian intervention laws match analytic truths" begin
        df, truth = cluster_mediation_fixture(10)
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)
        O = first(CMCluster._cluster_records(spec, df))
        Σ_within = [0.6^2 0.35*0.6^2; 0.35*0.6^2 0.35^2*0.6^2+0.65^2]
        Σ_between = [0.25^2 0.35*0.25^2; 0.35*0.25^2 0.35^2*0.25^2+0.2^2]
        h = ntuple(2) do k
            a = k - 1
            β_y = zeros(21)
            β_y[[1, 3, 5, 6, 14, 20]] = [0.5a, 0.2, 0.7, 0.3, 0.15(1 + a), 0.12]
            CMCluster._GaussianClusterArm([0.3a, 0], [0.505a, 0], Σ_within, Σ_between, β_y)
        end
        laws = map(arm -> CMCluster._cluster_laws(arm, O), h)
        θ(a, a′) = mean(CMCluster._cluster_u(h[a+1], O, laws[a+1].ϕ, laws[a′+1].κ).u₃)
        τ = mean(CMCluster._cluster_r(h[2], O, laws[2].ϕ, laws[2].κ, laws[1].κ).r₄)
        @test θ(1, 0) - θ(0, 0) ≈ truth.ide
        @test θ(1, 1) - θ(1, 0) ≈ truth.iie
        @test τ - θ(1, 0) ≈ truth.iime
        @test θ(1, 1) - τ ≈ truth.isme
        natural(a) = mean(CMCluster._cluster_outcome_mean(h[a+1], O,
            mean(laws[a+1].ϕ), cov(laws[a+1].ϕ), mean(laws[a+1].κ), cov(laws[a+1].κ);
            Σ_zm = Σ_within[1, 2] * Matrix{Float64}(I, O.N, O.N) + Σ_between[1, 2] * ones(O.N, O.N)))
        @test natural(1) - natural(0) ≈ truth.te
        @test abs(truth.te - truth.stochastic_total) > 0.02
    end

    @testset "quadratic fitting is invariant to a confounder's measurement origin" begin
        df, _ = cluster_mediation_fixture(160; seed = 2026)
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)
        shifted = copy(df)
        shifted.Z .+= 1e6
        original = run_cluster_mediation(spec, df; folds = 3, rng = MersenneTwister(43))
        translated = run_cluster_mediation(spec, shifted; folds = 3, rng = MersenneTwister(43))
        @test collect(values(original.estimates)) ≈ collect(values(translated.estimates)) atol = 1e-7
        @test collect(values(original.se)) ≈ collect(values(translated.se)) atol = 1e-7
        df.W = randn(MersenneTwister(77), nrow(df))
        spec_w = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M,
            confounder = :Z, covariates = [:W])
        shifted_w = copy(df)
        shifted_w.W .+= 1e6
        original_w = run_cluster_mediation(spec_w, df; folds = 3, rng = MersenneTwister(43))
        translated_w = run_cluster_mediation(spec_w, shifted_w; folds = 3, rng = MersenneTwister(43))
        @test collect(values(original_w.estimates)) ≈ collect(values(translated_w.estimates)) atol = 1e-6
    end

    @testset "point estimate accuracy against analytic truth" begin
        df_acc, truth = cluster_mediation_fixture(300)
        spec_acc = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M,
            confounder = :Z, π = 0.5)
        result_acc = run_cluster_mediation(spec_acc, df_acc; folds = 3, rng = MersenneTwister(43))
        for effect in keys(truth)
            @test abs(result_acc.estimates[effect] - truth[effect]) < 0.12
            @test result_acc.se[effect] > 0
        end
    end

    @testset "fitting, weighting, covariance and cluster folds" begin
        df, _ = cluster_mediation_fixture(160)
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M,
            confounder = :Z, π = 0.5)
        result = run_cluster_mediation(spec, df; folds = 3, rng = MersenneTwister(43))
        @test result.diagnostics.n_clusters == 160
        @test length(result.fold_ids) == 160
        @test all(1 .<= result.fold_ids .<= 3)
        @test result.diagnostics.integration === :exact_gaussian
        @test result.diagnostics.inference_status === :asymptotic
        @test isfinite(result.diagnostics.max_log_ratio)
        @test result.diagnostics.min_log_ratio <= result.diagnostics.max_log_ratio
        @test result.diagnostics.capped_fraction == 0
        stable = run_cluster_mediation(spec, df; folds = 3, stabilise = true, rng = MersenneTwister(43))
        @test stable.diagnostics.stabilise
        @test stable.fold_ids == result.fold_ids
        @test stable.estimates.te == result.estimates.te
        @test maximum(abs, stable.diagnostics.fold_residual_sums) < 1e-9
        @test size(stable.diagnostics.fold_fluctuations) == (3, 4)
        @test stable.estimates.iime + stable.estimates.isme ≈ stable.estimates.iie
        @test stable.covariance ≈ cov(stable.influence) / 160
        @test result.estimates.ide + result.estimates.iie ≈ result.estimates.stochastic_total
        @test result.estimates.iime + result.estimates.isme ≈ result.estimates.iie
        @test vec(mean(result.influence; dims = 1)) ≈ zeros(6) atol = 1e-12
        @test result.covariance ≈ cov(result.influence) / 160
        @test minimum(eigvals(Symmetric(result.covariance))) > -1e-12
        # Joint covariance must preserve the dependence between component estimates.
        @test result.covariance[2, 2] ≈
            result.covariance[3, 3] + result.covariance[4, 4] + 2result.covariance[3, 4]

        permutation = randperm(MersenneTwister(4), nrow(df))
        reordered = run_cluster_mediation(spec, df[permutation, :]; folds = 3, rng = MersenneTwister(43))
        @test collect(values(result.estimates)) ≈ collect(values(reordered.estimates)) atol = 1e-10
        @test result.fold_ids == reordered.fold_ids

        weighted = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M,
            confounder = :Z, π = 0.5, weighting = :individual)
        individual = run_cluster_mediation(weighted, df; folds = 3, rng = MersenneTwister(43))
        @test individual.diagnostics.weighting === :individual
        @test individual.diagnostics.total_weight == nrow(df)
        stable_individual = run_cluster_mediation(weighted, df; folds = 3, stabilise = true, rng = MersenneTwister(43))
        @test maximum(abs, stable_individual.diagnostics.fold_residual_sums) < 1e-8
        @test stable_individual.diagnostics.fold_fluctuations != stable.diagnostics.fold_fluctuations
        capped = run_cluster_mediation(spec, df; folds = 3, ratio_cap = 2.0, rng = MersenneTwister(43))
        @test capped.diagnostics.inference_status === :truncated_weights
        @test 0 < capped.diagnostics.capped_fraction <= 1
        @test all(isnan, values(capped.se))
        @test all(isnan, capped.covariance)
    end

    @testset "singleton clusters have no peer mediation" begin
        df, _ = cluster_mediation_fixture(150)
        singleton = combine(groupby(df, :id), first)
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)
        result = run_cluster_mediation(spec, singleton; folds = 2, rng = MersenneTwister(1))
        @test result.estimates.isme ≈ 0 atol = 1e-12
        @test result.se.isme < 1e-12
        @test result.estimates.iime ≈ result.estimates.iie
    end

    @testset "invalid designs fail before fitting" begin
        df, _ = cluster_mediation_fixture(40)
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)
        @test_throws ArgumentError ClusterMediationSpec(:A, :Y; cluster = :id,
            mediator = :M, confounder = :Z, π = 0)
        @test_throws ArgumentError ClusterMediationSpec(:A, :Y; cluster = :id,
            mediator = :M, confounder = :Z, weighting = :unknown)
        @test_throws ArgumentError run_cluster_mediation(spec, df; folds = 1)
        @test_throws ArgumentError run_cluster_mediation(spec, df; ratio_cap = 0.0)
        mixed = copy(df)
        mixed.A[1] = 1 - mixed.A[2]
        @test_throws ArgumentError run_cluster_mediation(spec, mixed)
        absent = copy(df)
        absent.A .= 0
        @test_throws ArgumentError run_cluster_mediation(spec, absent)
        incomplete = copy(df)
        allowmissing!(incomplete, :Y)
        incomplete.Y[1] = missing
        @test_throws ArgumentError run_cluster_mediation(spec, incomplete)
        nonfinite = copy(df)
        nonfinite.Z[1] = Inf
        @test_throws ArgumentError run_cluster_mediation(spec, nonfinite)
    end

    @testset "experimental restriction and unstable-ratio diagnostics" begin
        function sim_regime(K, sizes, γ, σ_wz, σ_wm, seed)
            rng = MersenneTwister(seed)
            out = DataFrame(id = Int[], A = Int[], Z = Float64[], M = Float64[], Y = Float64[])
            for k in 1:K
                N = sizes[k]
                A = Int(rand(rng) < 0.5)
                Z = 0.1A .+ 0.10randn(rng) .+ σ_wz * randn(rng, N)
                M = 0.1A .+ γ * Z .+ 0.10randn(rng) .+ σ_wm * randn(rng, N)
                peer_M = (sum(M) .- M) ./ (N - 1)
                Y = 0.4A .+ 0.2Z .+ 0.6M .+ 0.25peer_M .+
                    0.15(1 + A) .* Z .* M .+ 0.2randn(rng) .+ 0.3randn(rng, N)
                append!(out, DataFrame(id = fill(k, N), A = fill(A, N), Z = Z, M = M, Y = Y))
            end
            return out
        end

        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)

        df_good = sim_regime(80, fill(6, 80), 0.15, 0.45, 0.65, 31401)
        res_good = run_cluster_mediation(spec, df_good; folds = 3, rng = MersenneTwister(31402))
        @test res_good.diagnostics.max_abs_log_ratio <= log(20.0)
        @test res_good.diagnostics.unequal_cluster_sizes === false
        @test res_good.diagnostics.unstable_ratio_warning === false
        @test res_good.diagnostics.warning_reason === nothing
        @test res_good.diagnostics.restriction_diagnostics.experimental === true
        @test res_good.diagnostics.restriction_diagnostics.unstable_ratio_warning === false
        @test res_good.diagnostics.restriction_diagnostics.warning_reason === nothing
        @test !isempty(res_good.diagnostics.restriction_diagnostics.restriction)

        res_good_stab = run_cluster_mediation(spec, df_good; folds = 3, stabilise = true,
            rng = MersenneTwister(31402))
        @test res_good_stab.diagnostics.unstable_ratio_warning === false
        @test res_good_stab.diagnostics.warning_reason === nothing

        df_unequal = sim_regime(100, repeat([3, 5], 50), 0.05, 0.25, 0.70, 31409)
        res_unequal_raw = run_cluster_mediation(spec, df_unequal; folds = 3,
            rng = MersenneTwister(31410))
        @test res_unequal_raw.diagnostics.max_abs_log_ratio <= log(20.0)
        @test res_unequal_raw.diagnostics.unequal_cluster_sizes === true
        @test res_unequal_raw.diagnostics.unstable_ratio_warning === false

        res_unequal_stab = run_cluster_mediation(spec, df_unequal; folds = 3, stabilise = true,
            rng = MersenneTwister(31410))
        @test res_unequal_stab.diagnostics.unstable_ratio_warning === true
        @test res_unequal_stab.diagnostics.warning_reason isa String
        @test occursin("unequal cluster sizes", res_unequal_stab.diagnostics.warning_reason)
        @test res_unequal_stab.diagnostics.restriction_diagnostics.unstable_ratio_warning === true

        df_bad = sim_regime(80, fill(6, 80), 0.85, 0.65, 0.45, 31405)
        res_bad = run_cluster_mediation(spec, df_bad; folds = 3, rng = MersenneTwister(31406))
        @test res_bad.diagnostics.max_abs_log_ratio > log(20.0)
        @test res_bad.diagnostics.unstable_ratio_warning === true
        @test res_bad.diagnostics.warning_reason isa String
        @test occursin("max_abs_log_ratio", res_bad.diagnostics.warning_reason)
        @test res_bad.diagnostics.restriction_diagnostics.unstable_ratio_warning === true
        @test res_bad.diagnostics.restriction_diagnostics.experimental === true

        res_bad_cap = run_cluster_mediation(spec, df_bad; folds = 3, ratio_cap = 20.0,
            rng = MersenneTwister(31406))
        @test res_bad_cap.diagnostics.inference_status === :truncated_weights
        @test res_bad_cap.diagnostics.unstable_ratio_warning === true
        @test res_bad_cap.diagnostics.restriction_diagnostics.inference_status === :truncated_weights
    end

    @testset "overlap / density-ratio gate and joint_uncertainty bridge" begin
        spec = ClusterMediationSpec(:A, :Y; cluster = :id, mediator = :M, confounder = :Z)

        # Well-overlapped synthetic regime stays :asymptotic and bridges to JointUncertainty
        rng_well = MersenneTwister(41001)
        df_well = DataFrame(id = Int[], A = Int[], Z = Float64[], M = Float64[], Y = Float64[])
        for k in 1:60
            N = 5
            A = k <= 30 ? 0 : 1
            Z = 0.1A .+ 0.10randn(rng_well) .+ 0.50randn(rng_well, N)
            M = 0.1A .+ 0.15Z .+ 0.10randn(rng_well) .+ 0.65randn(rng_well, N)
            peer_M = (sum(M) .- M) ./ (N - 1)
            Y = 0.4A .+ 0.2Z .+ 0.6M .+ 0.25peer_M .+ 0.2randn(rng_well) .+ 0.3randn(rng_well, N)
            append!(df_well, DataFrame(id = fill(k, N), A = fill(A, N), Z = Z, M = M, Y = Y))
        end
        res_well = run_cluster_mediation(spec, df_well; folds = 3, rng = MersenneTwister(41002))
        @test res_well isa ClusterMediationResult
        @test res_well.diagnostics.inference_status === :asymptotic
        @test res_well.diagnostics.max_log_ratio_gate == 15.0
        @test res_well.diagnostics.overlap_gate_triggered === false
        @test all(isfinite, values(res_well.se))
        @test all(isfinite, res_well.table.lower)
        @test all(isfinite, res_well.table.upper)
        @test all(==(Symbol(:asymptotic)), res_well.table.inference_status)

        u_cov = CausalDynamics.joint_uncertainty(res_well)
        @test u_cov.status === :available
        @test u_cov.labels == [:ide, :iie, :iime, :isme, :stochastic_total, :te]
        @test u_cov.estimate ≈ collect(values(res_well.estimates))
        @test Matrix(CausalDynamics.joint_covariance(u_cov)) ≈ res_well.covariance
        @test isnothing(u_cov.rows)

        u_inf = CausalDynamics.joint_uncertainty(res_well; retain = :influence)
        @test u_inf.status === :available
        @test Matrix(CausalDynamics.joint_covariance(u_inf)) ≈ res_well.covariance
        @test !isnothing(u_inf.rows)
        @test u_inf.ids == res_well.cluster_ids

        sum_contrast = CausalDynamics.contrast_uncertainty(
            u_cov, (ide = 1.0, iie = 1.0, iime = 0.0, isme = 0.0, stochastic_total = -1.0, te = 0.0),
        )
        @test sum_contrast.status === :available
        @test 0.0 <= only(CausalDynamics.joint_covariance(sum_contrast)) <= 1e-12

        # Tight threshold triggers :inadequate_overlap; Inf disables the log-ratio gate
        res_tight = run_cluster_mediation(spec, df_well; folds = 3, max_log_ratio_gate = 0.5,
            rng = MersenneTwister(41002))
        @test res_tight.diagnostics.inference_status === :inadequate_overlap
        @test res_tight.diagnostics.overlap_gate_triggered === true
        @test :max_log_ratio_exceeded in res_tight.diagnostics.overlap_gate_reasons
        @test all(isnan, values(res_tight.se))
        @test all(isnan, res_tight.covariance)
        @test all(isnan, res_tight.influence)
        @test all(isnan, res_tight.table.se)
        @test all(isnan, res_tight.table.lower)
        @test all(isnan, res_tight.table.upper)
        @test all(==(Symbol(:inadequate_overlap)), res_tight.table.inference_status)

        u_tight = CausalDynamics.joint_uncertainty(res_tight)
        @test u_tight.status === :unavailable
        @test CausalDynamics.joint_covariance(u_tight) === nothing

        res_disabled = run_cluster_mediation(spec, df_well; folds = 3, max_log_ratio_gate = Inf,
            rng = MersenneTwister(41002))
        @test res_disabled.diagnostics.inference_status === :asymptotic
        @test res_disabled.diagnostics.max_log_ratio_gate == Inf

        # Poor-overlap synthetic clusters produce extreme log density ratios (> 10.0)
        rng_poor = MersenneTwister(41003)
        df_poor = DataFrame(id = Int[], A = Int[], Z = Float64[], M = Float64[], Y = Float64[])
        for k in 1:30
            N = 6
            A = k <= 15 ? 0 : 1
            Z = 0.8A .+ 0.15randn(rng_poor) .+ 0.55randn(rng_poor, N)
            M = 1.6A .+ 0.4Z .+ 0.15randn(rng_poor) .+ 0.55randn(rng_poor, N)
            peer_M = (sum(M) .- M) ./ (N - 1)
            Y = 0.5A .+ 0.2Z .+ 0.6M .+ 0.2peer_M .+ 0.3randn(rng_poor, N)
            append!(df_poor, DataFrame(id = fill(k, N), A = fill(A, N), Z = Z, M = M, Y = Y))
        end
        res_poor = run_cluster_mediation(spec, df_poor; folds = 3, rng = MersenneTwister(41004))
        @test res_poor.diagnostics.max_abs_log_ratio > 10.0
        @test res_poor.diagnostics.inference_status === :inadequate_overlap
        @test res_poor.diagnostics.restriction_diagnostics.inference_status === :inadequate_overlap
        @test all(isnan, values(res_poor.se))
        @test all(isnan, res_poor.covariance)
        @test all(isnan, res_poor.influence)
        @test all(isnan, res_poor.table.se)
        @test all(isnan, res_poor.table.lower)
        @test all(isnan, res_poor.table.upper)
        @test all(==(Symbol(:inadequate_overlap)), res_poor.table.inference_status)

        u_poor = CausalDynamics.joint_uncertainty(res_poor)
        @test u_poor.status === :unavailable
        @test CausalDynamics.joint_covariance(u_poor) === nothing
        u_poor_inf = CausalDynamics.joint_uncertainty(res_poor; retain = :influence)
        @test u_poor_inf.status === :unavailable
        @test CausalDynamics.joint_covariance(u_poor_inf) === nothing

        # Capped fit preserves :truncated_weights and withholds joint_uncertainty covariance
        res_cap = run_cluster_mediation(spec, df_well; folds = 3, ratio_cap = 2.0,
            rng = MersenneTwister(41002))
        u_cap = CausalDynamics.joint_uncertainty(res_cap)
        @test u_cap.status === :truncated_weights
        @test CausalDynamics.joint_covariance(u_cap) === nothing

        # Non-finite / explosive estimates on ClusterMediationResult return :unavailable cleanly
        names_cm = (:ide, :iie, :iime, :isme, :stochastic_total, :te)
        nan_est = NamedTuple{names_cm}(ntuple(_ -> NaN, 6))
        nan_se = NamedTuple{names_cm}(ntuple(_ -> NaN, 6))
        bad_fit = ClusterMediationResult(
            spec, nan_est, nan_se, fill(NaN, 6, 6), fill(NaN, 4, 6),
            DataFrame(), collect(1:4), [1, 1, 2, 2],
            (; inference_status = :inadequate_overlap),
        )
        u_bad = CausalDynamics.joint_uncertainty(bad_fit)
        @test u_bad.status === :unavailable
        @test CausalDynamics.joint_covariance(u_bad) === nothing
        @test all(isnan, u_bad.estimate)

        # Invalid arguments fail explicitly
        @test_throws ArgumentError run_cluster_mediation(spec, df_well; max_log_ratio_gate = -1.0)
        @test_throws ArgumentError run_cluster_mediation(spec, df_well; max_log_ratio_gate = NaN)
        @test_throws ArgumentError CausalDynamics.joint_uncertainty(res_well; retain = :invalid)
    end
end

Base.include(@__MODULE__, joinpath(@__DIR__, "..", "examples", "foraging_mediation.jl"))

@testset "enrichment, foraging and gain" begin
    ex = foraging_mediation_example()
    @test nrow(ex.data) == 160 * 6
    @test all(g -> all(==(first(g.enrichment)), g.enrichment), groupby(ex.data, :enclosure))
    @test ex.truth.ide ≈ 0.42
    @test ex.truth.iime ≈ 0.129
    @test ex.truth.isme ≈ 0.05375
    @test ex.truth.iie ≈ 0.18275
    @test ex.truth.stochastic_total ≈ ex.truth.te ≈ 0.60275
    @test ex.result.diagnostics.inference_status === :asymptotic
    for row in eachrow(ex.result.table)
        @test isfinite(row.lower) && row.lower < row.estimate < row.upper && isfinite(row.upper)
    end
    e = ex.result.estimates
    @test e[:iie] ≈ e[:iime] + e[:isme]
    @test e[:stochastic_total] ≈ e[:ide] + e[:iie]
end
