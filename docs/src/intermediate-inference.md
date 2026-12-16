# When treatment changes a mediator–outcome confounder

Suppose an assigned treatment changes inflammation (`L`). Inflammation then
affects both an antibody measurement (`M`) and subsequent parasite burden
(`Y`). Ignoring inflammation leaves a common cause of the mediator and outcome
unaccounted for. Holding it constant would also remove part of the treatment
response. What contrast can we estimate?

## Draw the mediator under a specified treatment

For a host with baseline record `W`, generate inflammation under treatment
``a_t``. Independently draw a mediator from its distribution under ``a_m``
given that baseline record, averaging over the inflammation distribution
under ``a_m``. Let ``ψ(a_t,a_m)`` be the resulting mean burden. The indirect
contrast changes the mediator distribution while keeping treatment at one,
``ψ(1,1)-ψ(1,0)``. The direct contrast is ``ψ(1,0)-ψ(0,0)``.

Drawing the mediator independently breaks its within-host association with
inflammation conditional on baseline. Even the sum of these contrasts need
not equal the ordinary total treatment effect when the outcome depends on
their interaction. The fields `nde`, `nie` and `te` here refer to this
**interventional** decomposition.

```@example inflammation
using CausalMediation, DataFrames, StableRNGs
import CausalTargeted as CT

rng = StableRNG(31)
n = 600
W = randn(rng, n)
A = rand(rng, 0:1, n)
L = 0.5A + 0.4W + randn(rng, n)
M = 0.4A + 0.6L + 0.3W + randn(rng, n)
Y = 0.3A + 0.6M + 0.4L + 0.3W + randn(rng, n)
data = DataFrame(; W, A = string.(A), L, M, Y)

arm(a) = CT.discrete_static_policy(a; levels = ["0", "1"])
spec = MediationSpec(:A, :Y; covariates = [:W], mediators = [:M],
                      moc = [:L], policy_d0 = arm("0"), policy_d1 = arm("1"))
fit = run_mediation(spec, data; folds = 3, learners = (:glm, :mean),
    estimator = :onestep, weight_truncation = false, parallel = false,
    n_mc = 32, rng = StableRNG(32))
@assert fit.diagnostics.inference_status === :available
@assert fit.estimates.nde + fit.estimates.nie ≈ fit.estimates.te
fit.table
```

The mediator mean changes by ``0.4+0.6(0.5)=0.7``. Its coefficient in the
outcome equation is 0.6, so the population indirect contrast is 0.42.
The direct contrast is ``0.3+0.4(0.5)=0.5``. Compare those values with
the estimates before looking at their intervals.

The one-step correction uses the outcome residual, two conditional
expectation contrasts and the baseline prediction. See
[Díaz et al. (2021), Theorem 1](https://doi.org/10.1093/biomet/asaa085)
and the [correction](https://academic.oup.com/biomet/article/111/2/723/7641554).
The package uses nested Monte Carlo with Gaussian conditional draws for the
continuous mediator and intermediate variables. Check support for both arms,
mediator overlap, the conditional models and stability as `n_mc` increases.
Cross-fitting does not eliminate integration error or unmeasured confounding.

The static-arm score requires uniform observation weights. The default
capped route reports `:truncated_weights` for an otherwise eligible fit.
Choosing uncapped weights exposes poor overlap. Inspect the weights before
using the resulting asymptotic intervals. Here the treatment is a factor and the mediator is continuous.
For a [categorical mediator](methods.md#Categorical-mediator), the package
fits level probabilities and sums over the levels. With intermediate
confounders that route currently provides plug-in estimates only.

## How large a departure would reverse a contrast?

For a single continuous mediator in a linear structural model,
[Imai, Keele and Yamamoto (2010), Theorem 4](https://doi.org/10.1214/10-STS321)
relates an assumed residual correlation to the indirect effect. Use a separate
linear example with a mediator shift of 0.7 and unit residual scales.

```@example inflammation
effects = DataFrame(effect = [:NDE, :NIE, :TE], estimate = [0.50, 0.42, 0.92])
curve = mediation_sensitivity(effects; rhos = [-0.3, 0.0, 0.3],
                              sd_m = 1.0, sd_y = 1.0, delta_m = 0.7)
@assert curve.nie_adjusted[2] == 0.42
@assert all(curve.nde_adjusted .+ curve.nie_adjusted .≈ curve.te)
(curve.table, curve.tipping_rho_signed)
```

A positive correlation of about 0.51 would bring this indirect contrast to
zero. The crossing is solved analytically, so it can lie outside the plotted
grid. The data do not identify the correlation. Applying this shift to the
inflammation example is a scenario analysis, since the theorem concerns
natural effects under linear structural equations. For a fitted result,
supply the data or explicit scales. Unspecified scales fall back to recorded
diagnostics and then to one. For grid tables select a single stratum and
specify `delta` to make the treatment contrast explicit.

For a fitted numeric grid, the scalar summary takes the smallest non-zero
`delta` in numerical order. Thus a grid of `[-1, 0, 1]` selects `-1`. The
mediator contrast uses both bounded treatment arms, including any baseline
shift. Suppose exposures run from 1 to 10, the bounds are 1 and 10 and the
fitted mediator slope is 2. A shift of −1 moves nine exposures and leaves
the lowest unchanged. The mean change in the mediator is then −1.8.
Using +2 here would reverse the direction of the sensitivity curve.

For a stratified grid, select the relevant rows of `result.table` and pass
`sd_m`, `sd_y` and `delta_m` for that stratum. The table alone contains no
fitted residual scales.
