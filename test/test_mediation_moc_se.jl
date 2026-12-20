using Test
using CausalMediation
using CausalTargeted: discrete_recode_policy, DiscreteTreatmentPolicy
using DataFrames
using StableRNGs
using Statistics

function _sim_binary_moc_dgp(
    n::Int;
    rng = StableRNG(101),
    factor_a::Bool = false,
    three_level::Bool = false,
)
    W = randn(rng, n)
    if three_level
        scores = hcat(zeros(n), -0.2 .+ 0.5 .* W, -0.3 .- 0.4 .* W)
        ex = exp.(scores .- maximum(scores; dims = 2))
        pr = ex ./ sum(ex; dims = 2)
        labels = ("0", "1", "2")
        A_str = Vector{String}(undef, n)
        @inbounds for i in 1:n
            u = rand(rng)
            c = 0.0
            A_str[i] = labels[end]
            for k in eachindex(labels)
                c += pr[i, k]
                if u <= c
                    A_str[i] = labels[k]
                    break
                end
            end
        end
        A_num = parse.(Float64, A_str)
        L = 0.5 .* A_num .+ 0.4 .* W .+ 0.5 .* randn(rng, n)
        M = 0.4 .* A_num .+ 0.6 .* L .+ 0.3 .* W .+ 0.5 .* randn(rng, n)
        Y = 0.3 .* A_num .+ 0.6 .* M .+ 0.4 .* L .+ 0.3 .* W .+ 0.5 .* randn(rng, n)
        df = DataFrame(W = W, A = A_str, L = L, M = M, Y = Y)
        # Contrast "0" -> "2" has Δa = 2:
        # NDE = (0.3 + 0.4 * 0.5) * 2 = 1.0
        # NIE = 0.6 * (0.4 + 0.6 * 0.5) * 2 = 0.84
        truth = (nde = 1.0, nie = 0.84, te = 1.84)
        return df, truth
    end
    p = 1.0 ./ (1.0 .+ exp.(-(-0.2 .+ 0.5 .* W)))
    A_num = Float64.(rand(rng, n) .< p)
    L = 0.5 .* A_num .+ 0.4 .* W .+ 0.5 .* randn(rng, n)
    M = 0.4 .* A_num .+ 0.6 .* L .+ 0.3 .* W .+ 0.5 .* randn(rng, n)
    Y = 0.3 .* A_num .+ 0.6 .* M .+ 0.4 .* L .+ 0.3 .* W .+ 0.5 .* randn(rng, n)
    A_col = factor_a ? string.(Int.(A_num)) : A_num
    df = DataFrame(W = W, A = A_col, L = L, M = M, Y = Y)
    # NDE = 0.3 + 0.4 * 0.5 = 0.50
    # NIE = 0.6 * (0.4 + 0.6 * 0.5) = 0.42
    # TE  = 0.92
    truth = (nde = 0.50, nie = 0.42, te = 0.92)
    return df, truth
end

@testset "moc EIF inference, DiscreteTreatmentPolicy+moc, and sensitivity" begin
    @testset "4-term moc EIF and marginal density ratio analytic oracle" begin
        Qbar = [0.5, 1.0, 1.5, 2.0]
        Qym = [0.7, 0.9, 1.8, 1.7]
        Qz = [0.4, 1.2, 1.3, 2.2]
        Qobs = [0.3, 0.8, 1.2, 1.9]
        y = [1.0, 0.6, 2.1, 1.5]
        H_at = [2.0, 0.0, 2.0, 0.0]
        H_am = [0.0, 2.0, 0.0, 2.0]
        rho = [1.4, 0.8, 1.2, 0.9]
        obs = CausalMediation.eif_psi_interventional(Qbar, Qym, Qz, Qobs, y, H_at, H_am, rho)
        exp_val = H_at .* rho .* (y .- Qobs) .+ H_at .* (Qym .- Qbar) .+ H_am .* (Qz .- Qbar) .+ Qbar
        @test obs ≈ exp_val

        # Empty-moc limit: Qym == Qbar reduces identically to 7-arg EIF
        @test CausalMediation.eif_psi_interventional(Qbar, Qbar, Qz, Qobs, y, H_at, H_am, rho) ≈
            CausalMediation.eif_psi_interventional(Qbar, Qz, Qobs, y, H_at, H_am, rho)

        m_obs = reshape([0.2, -0.4], 2, 1)
        mu_obs = reshape([0.1, -0.2], 2, 1)
        mu_draws = [reshape([0.3, -0.1], 2, 1), reshape([0.5, -0.3], 2, 1)]
        r_marg = CausalMediation.mediator_marginal_density_ratio_vs_obs(
            m_obs, mu_draws, mu_obs, [0.5]; trunc = nothing,
        )
        r1 = CausalMediation.mediator_density_ratio_vs_obs(m_obs, mu_draws[1], mu_obs, [0.5]; trunc = nothing)
        r2 = CausalMediation.mediator_density_ratio_vs_obs(m_obs, mu_draws[2], mu_obs, [0.5]; trunc = nothing)
        @test r_marg ≈ 0.5 .* (r1 .+ r2)
    end

    @testset "binary numeric A with nonempty moc and untruncated EIF SE" begin
        df, truth = _sim_binary_moc_dgp(800; rng = StableRNG(701), factor_a = false)
        untrunc = run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M], moc = [:L],
            estimator = :onestep, learners = (:glm, :mean),
            folds = 3, n_mc = 32, rng = StableRNG(702),
            weight_truncation = false,
        )
        @test all(untrunc.inference_status .== "available")
        @test all(isfinite, untrunc.se)
        @test all(untrunc.se .> 0)
        @test all(isfinite, untrunc.lower) && all(isfinite, untrunc.upper)
        @test all(untrunc.lower .< untrunc.estimate .< untrunc.upper)

        nde = only(untrunc[untrunc.effect .== "NDE", :estimate])
        nie = only(untrunc[untrunc.effect .== "NIE", :estimate])
        te = only(untrunc[untrunc.effect .== "TE", :estimate])
        @test abs(nde - truth.nde) < 0.15
        @test abs(nie - truth.nie) < 0.15
        @test abs(te - truth.te) < 0.20

        trunc_def = run_mediation_scalar(
            df, :A, :Y;
            covar = [:W], mediators = [:M], moc = [:L],
            estimator = :onestep, learners = (:glm, :mean),
            folds = 3, n_mc = 32, rng = StableRNG(702),
            weight_truncation = true,
        )
        @test all(trunc_def.inference_status .== "truncated_weights")
        @test all(isnan, trunc_def.se)
        @test all(isfinite, trunc_def.estimate)
    end

    @testset "DiscreteTreatmentPolicy with nonempty moc (binary & 3-level factor)" begin
        df2, truth2 = _sim_binary_moc_dgp(700; rng = StableRNG(711), factor_a = true)
        always_0 = discrete_recode_policy(Dict("1" => "0"))
        always_1 = discrete_recode_policy(Dict("0" => "1"))
        spec2 = MediationSpec(
            :A, :Y;
            mediators = [:M], covariates = [:W], moc = [:L],
            policy_d0 = always_0, policy_d1 = always_1,
        )
        res2 = run_mediation(
            spec2, df2;
            estimator = :onestep, learners = (:glm, :mean),
            folds = 3, n_mc = 32, parallel = false, rng = StableRNG(712),
            weight_truncation = false,
        )
        @test res2.diagnostics.inference_status === :available
        @test res2.se.inference_status === :available
        @test all(isfinite, (res2.se.nde, res2.se.nie, res2.se.te))
        @test all(s -> s > 0, (res2.se.nde, res2.se.nie, res2.se.te))
        @test all(isfinite, res2.table.lwr) && all(isfinite, res2.table.upr)
        @test abs(res2.estimates.nde - truth2.nde) < 0.18
        @test abs(res2.estimates.nie - truth2.nie) < 0.15

        # 3-level factor A with static contrast "0" -> "2" and moc
        df3, truth3 = _sim_binary_moc_dgp(800; rng = StableRNG(721), three_level = true)
        pol0 = discrete_recode_policy(Dict("1" => "0", "2" => "0"))
        pol2 = discrete_recode_policy(Dict("0" => "2", "1" => "2"))
        spec3 = MediationSpec(
            :A, :Y;
            mediators = [:M], covariates = [:W], moc = [:L],
            policy_d0 = pol0, policy_d1 = pol2,
        )
        res3 = run_mediation(
            spec3, df3;
            estimator = :onestep, learners = (:glm, :mean),
            folds = 3, n_mc = 32, parallel = false, rng = StableRNG(722),
            weight_truncation = false,
        )
        @test res3.diagnostics.inference_status === :available
        @test all(s -> isfinite(s) && s > 0, (res3.se.nde, res3.se.nie, res3.se.te))
        @test abs(res3.estimates.nde - truth3.nde) < 0.25
        @test abs(res3.estimates.nie - truth3.nie) < 0.20

        # Non-static DiscreteTreatmentPolicy with moc retains point estimates and withholds SEs
        nonstatic = discrete_recode_policy(Dict("2" => "1"))
        ident = discrete_recode_policy(Dict{String, String}())
        spec_ns = MediationSpec(
            :A, :Y;
            mediators = [:M], covariates = [:W], moc = [:L],
            policy_d0 = ident, policy_d1 = nonstatic,
        )
        res_ns = run_mediation(
            spec_ns, df3;
            estimator = :onestep, learners = (:glm, :mean),
            folds = 2, n_mc = 16, parallel = false, rng = StableRNG(723),
        )
        @test all(isfinite, (res_ns.estimates.nde, res_ns.estimates.nie, res_ns.estimates.te))
        @test res_ns.diagnostics.inference_status === :unsupported_moc
        @test all(isnan, (res_ns.se.nde, res_ns.se.nie, res_ns.se.te))
    end

    if get(ENV, "UNIT_STRESS", "0") == "1"
        @testset "30-rep Monte Carlo 95% CI coverage with nonempty moc and DiscreteTreatmentPolicy" begin
            n_reps = 30
            n_obs = 450
            always_0 = discrete_recode_policy(Dict("1" => "0"))
            always_1 = discrete_recode_policy(Dict("0" => "1"))
            spec = MediationSpec(
                :A, :Y;
                mediators = [:M], covariates = [:W], moc = [:L],
                policy_d0 = always_0, policy_d1 = always_1,
            )
            cov_nde = 0
            cov_nie = 0
            cov_te = 0
            z95 = 1.959963984540054
            for rep in 1:n_reps
                df_r, truth_r = _sim_binary_moc_dgp(n_obs; rng = StableRNG(8000 + rep), factor_a = true)
                res_r = run_mediation(
                    spec, df_r;
                    estimator = :onestep, learners = (:glm, :mean),
                    folds = 3, n_mc = 32, parallel = false,
                    rng = StableRNG(9000 + rep), weight_truncation = false,
                )
                @test res_r.diagnostics.inference_status === :available
                cov_nde += abs(res_r.estimates.nde - truth_r.nde) <= z95 * res_r.se.nde
                cov_nie += abs(res_r.estimates.nie - truth_r.nie) <= z95 * res_r.se.nie
                cov_te += abs(res_r.estimates.te - truth_r.te) <= z95 * res_r.se.te
            end
            @test 0.85 <= cov_nde / n_reps <= 1.0
            @test 0.85 <= cov_nie / n_reps <= 1.0
            @test 0.85 <= cov_te / n_reps <= 1.0
        end
    end

    @testset "mediation_sensitivity (Imai, Keele & Yamamoto 2010)" begin
        df, _ = _sim_binary_moc_dgp(600; rng = StableRNG(751), factor_a = true)
        always_0 = discrete_recode_policy(Dict("1" => "0"))
        always_1 = discrete_recode_policy(Dict("0" => "1"))
        spec = MediationSpec(
            :A, :Y;
            mediators = [:M], covariates = [:W], moc = [:L],
            policy_d0 = always_0, policy_d1 = always_1,
        )
        res = run_mediation(
            spec, df;
            estimator = :onestep, learners = (:glm, :mean),
            folds = 2, n_mc = 16, parallel = false, rng = StableRNG(752),
            weight_truncation = false,
        )

        sens = mediation_sensitivity(res; rhos = -0.5:0.1:0.5)
        @test sens.rho == collect(-0.5:0.1:0.5)
        idx0 = findfirst(==(0.0), sens.rho)
        @test idx0 !== nothing
        # Exact collapse at rho == 0.0
        @test sens.nie_adjusted[idx0] == res.estimates.nie
        @test sens.nde_adjusted[idx0] == res.estimates.nde
        # Monotonic shift and TE conservation
        @test issorted(sens.nie_adjusted; rev = true)
        @test issorted(sens.nde_adjusted)
        @test all(isapprox.(sens.nie_adjusted .+ sens.nde_adjusted, res.estimates.te; atol = 1e-12))

        # Tipping point detection on a small-NIE regime that crosses zero inside [-0.5, 0.5]
        res_tip = MediationResult(
            spec,
            (nde = 0.50, nie = 0.15, te = 0.65),
            res.se,
            res.influence,
            (n_mc = 16, estimator = :onestep, n_rows = 3, inference_status = :available),
            res.table,
        )
        sens_tip = mediation_sensitivity(
            res_tip; rhos = -0.5:0.05:0.5, sd_m = 0.5, sd_y = 0.5, delta_m = 0.7,
        )
        @test 0.0 < sens_tip.tipping_rho < 0.5
        k = 0.15 / (0.7 * (0.5 / 0.5))
        @test sens_tip.tipping_rho ≈ k / sqrt(1 + k^2)
        # Verify NIE actually vanishes at tipping_rho_signed
        r_star = sens_tip.tipping_rho_signed
        @test isapprox(
            0.15 - 0.7 * (0.5 / 0.5) * (r_star / sqrt(1 - r_star^2)),
            0.0;
            atol = 1e-12,
        )
        @test any(<(0.0), sens_tip.nie_adjusted) && any(>(0.0), sens_tip.nie_adjusted)

        # Data-extracted scales match diagnostics scales
        sens_data = mediation_sensitivity(res; rhos = -0.4:0.2:0.4, data = df)
        @test sens_data.sd_m ≈ sens.sd_m
        @test sens_data.sd_y ≈ sens.sd_y
        @test sens_data.delta_m ≈ sens.delta_m

        # Boundary validation
        @test_throws ArgumentError mediation_sensitivity(res; rhos = [-1.0, 0.0, 1.0])
    end
end

@testset "One sensitivity curve per treatment contrast" begin
    grid = DataFrame(delta = repeat([0.0, 0.5, -0.5], inner = 3),
                     estimand = repeat(["nde", "nie", "te"], 3),
                     est = [0., 0., 0., 0.2, 0.3, 0.5, -0.2, -0.3, -0.5])
    @test only(mediation_sensitivity(grid; rhos = [0.0]).nie_adjusted) == -0.3
    s = mediation_sensitivity(grid; delta = 0.5, delta_m = -0.4)
    @test s.tipping_rho_signed ≈ -0.6
    @test all(s.nie_adjusted .+ s.nde_adjusted .≈ s.te)
    @test_throws ArgumentError mediation_sensitivity(grid; delta = 2.0)
    @test_throws ArgumentError mediation_sensitivity(vcat(grid, grid))
    t = DataFrame(effect = [:TE, :NDE, :NIE], estimate = [0.5, 0.2, 0.3])
    @test mediation_sensitivity(t; delta_m = 1e-200).tipping_rho == 1.0
    @test_throws ArgumentError mediation_sensitivity(t[1:2, :])
    @test_throws ArgumentError mediation_sensitivity(t; delta = 1.0)
    t.estimate[3] = NaN
    @test_throws ArgumentError mediation_sensitivity(t)
end

@testset "Intermediate-confounder score and mixture safeguards" begin
    v = ones(3)
    @test_throws DimensionMismatch CausalMediation.eif_psi_interventional(v, v, v, v, v, v, v, ones(2))
    ratio = CausalMediation.mediator_marginal_density_ratio_vs_obs
    m = zeros(3, 1)
    @test ratio(m, [m, ones(3, 1)], m, [1.0]; trunc = nothing) ≈ fill((1 + exp(-0.5)) / 2, 3)
    @test_throws DimensionMismatch ratio(m, [zeros(2, 1)], m, [1.0])
    @test_throws DomainError ratio(m, [m], m, [NaN])
    @test_throws DomainError ratio(m, [fill(NaN, 3, 1)], m, [1.0])
    @test_throws ArgumentError ratio(m, [m], m, [1.0]; trunc = 0.5)
end

@testset "Sensitivity uses the signed, bounded treatment contrast" begin
    a = collect(1.0:10.0)
    # The quadratic residual is orthogonal to centred A, so the OLS slope is 2.
    df = DataFrame(A = a, M = 2a + (a .- 5.5).^2, Y = sin.(a))
    spec = MediationSpec(:A, :Y; mediators = [:M],
        policy_d0 = TrialShiftPolicy(0.0; lower_q = 0.0, upper_q = 1.0))
    grid = DataFrame(delta = [1.0, 0.0, -1.0])
    scales = CausalMediation._sensitivity_scales(spec, df, grid)
    @test scales.delta_m ≈ -1.8 # nine units move down one step
    @test CausalMediation._sensitivity_scales(spec, df, grid[2:2, :]).delta_m == 0
    grid.stratum = ["a", "b", "a"]
    @test isnothing(CausalMediation._sensitivity_scales(spec, df, grid))
end
