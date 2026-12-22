# Methods and literature

This page maps **CausalMediation** APIs to the papers that define the estimands,
identification conditions, and estimators implemented in Julia. Closest R
companions include `crumble` and `medoutcon`. Full bibliographic entries are in
[References](references.md). Keys such as `diaz2020mediation` match
`references.bib` in the CDCS book. Engine naming (`:interventional`, not
`"RI"`) is summarised in [Naming](naming.md).

## Interventional (randomised intermediate) effects

The [two-arm tutorial](tutorial-mediation.md) defines three intervention means
and shows how to estimate their contrasts. For fixed treatment levels and a
single continuous mediator with no post-treatment confounder, the identification
formula for each mean is

```math
\mu_{ab} = \mathbb{E}_{W}\left[\int \mathbb{E}[Y\mid A=a,M=m,W]\,dF_{M\mid A=b,W}(m)\right].
```

Here ``a`` sets treatment for the outcome, and ``b`` indexes the law from which
the mediator is drawn. Given consistency, conditional exchangeability and
positivity for those interventions, the direct contrast is
``\mu_{10}-\mu_{00}`` and the indirect contrast is ``\mu_{11}-\mu_{10}``.
Their sum is ``\mu_{11}-\mu_{00}``. These definitions apply to the tutorial’s
single-mediator setting. [Vansteelandt & Daniel (2017), single-mediator
decomposition](https://pmc.ncbi.nlm.nih.gov/articles/PMC5289540/)

**Scientific problem.** Natural direct and indirect effects require cross-world
independence assumptions that fail when a post-treatment variable confounds the
mediator–outcome relation (*intermediate confounding*). *Interventional*
(randomised interventional) effects replace the natural mediator law with a
random draw from an interventional mediator distribution, recovering TE / NDE /
NIE decompositions under weaker conditions
(Vansteelandt & Daniel, 2017; Díaz & Hejazi, 2020; Liu et al., 2024).

| Topic | Primary sources | CausalMediation surface |
|-------|-----------------|-------------------------|
| Interventional effects, multiple mediators | Vansteelandt & Daniel (2017), *Epidemiology* ([doi](https://doi.org/10.1097/EDE.0000000000000596)) | `InterventionalMediation`, TE/NDE/NIE |
| Stochastic intervention mediation | Díaz & Hejazi (2020), *JRSS-B* ([doi](https://doi.org/10.1111/rssb.12362)) | Target definitions; continuous-A nested MC currently has unavailable EIF uncertainty |
| Intermediate confounding | Hejazi et al. (2023), *Biostatistics* ([doi](https://doi.org/10.1093/biostatistics/kxac002)) | `moc` on `MediationSpec` |
| Unified targeted mediation + MTP | Liu et al. (2024), [arXiv:2408.14620](https://arxiv.org/abs/2408.14620) | `run_mediation` / `run_mediation_grid` |
| Software companion (R) | Liu et al. (2025), [arXiv:2604.09902](https://arxiv.org/abs/2604.09902) (`crumble`) | Estimand catalogue; Julia uses mediation names |

**Continuous MTP.** Treatment shifts follow CausalTargeted `ShiftPolicy` (z-scale
or natural scale, quantile clamps). Nested Monte Carlo draws mediators under
shifted treatment; outcome regressions are cross-fitted Super Learners.

**Factor treatment.** Interventional TE / NDE / NIE also admit a recode MTP on a
finite `A` (`DiscreteTreatmentPolicy` on both `MediationSpec` arms; default
identity versus recode). Outcome and mediator regressions dummy-code `A`;
treatment density ratios reuse CausalTargeted Díaz–Williams classifiers. Nested
Monte Carlo for continuous `M` is unchanged. Natural / organic /
controlled-direct families and `run_mediation_grid` remain
numeric-`A` only. Mixed `ShiftPolicy` / discrete arms throw. The reserved
`RecantingTwinMediation` compatibility type always errors; it has no estimator.

**Uncertainty contract.** With empty `moc`, constant discrete treatment arms,
uniform weights and `estimator=:onestep` use both outcome and mediator-stage
residual corrections. The mediator correction is part of the two-stage EIF;
an identity density ratio does not justify dropping it. Check overlap and
nuisance-model assumptions before interpreting the resulting intervals.
Static numeric-binary and factor-arm routes preserve exact zero propensity
weights off the assigned arm; numeric-binary positive weights retain their
existing truncation. Remaining finite-sample undercoverage in the
synthetic calibration is documented in the CDCS uncertainty report; these
intervals are asymptotic and have not demonstrated nominal coverage throughout
the tested small-sample settings.

`weight_truncation::Bool=true` is the compatibility default capped route. For
otherwise eligible static-arm one-step inference, point estimates are preserved
while inferential SEs, confidence limits and influence curves are unavailable
with `inference_status = :truncated_weights`, even if no observed weight reaches
the cap. This status follows the configured route; it is not an empirical
cap-activation test. Prior unsupported or trivial statuses take precedence. Set
`weight_truncation=false` only for
genuinely static binary or factor arms to request the untruncated EIF. Numerical
and Super Learner guards still apply; opting out of weight truncation does not
remove the usual positivity/overlap, nuisance-model or moment assumptions and
does not guarantee finite-sample coverage. Non-static or continuous policies
reject this opt-out. In particular, continuous `ShiftPolicy` grids and
row-dependent identity-versus-recode policies are not static-arm targets.

Other routes retain point estimates but return `NaN` inferential SEs and
limits, with an `inference_status` explaining the restriction. These include
plug-in fits, the current outcome-only `:tmle` fluctuation, factual-treatment
dependent recodes, continuous clamped shifts and IPCW fits without a matching
joint score. Continuous clamping creates boundary masses. With nonempty
`moc`, the [four-term score](intermediate-inference.md) supports static binary
or factor treatments under the same one-step and weighting restrictions. No estimator or target is silently
substituted to supply an interval. Identical arms give an exact zero contrast.
`mediation_n_mc_sweep` diagnoses integration error; it does not measure
sampling uncertainty. The existing antithetic draws are retained.

Minimal DAG (no intermediate confounder):

```@example methods-ri
using CausalDynamics, DAGMakie
nothing # hide
```

```@example methods-ri
g = @dag begin
    W → A
    W → M
    W → Y
    A → M → Y
    A → Y
    exposure = A
    outcome = Y
end
id = identify(g, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional))
(id.strategy, id.adjustment, id.mediators, id.moc)
```

With intermediate confounding, CausalDynamics can populate `id.moc`; estimation
must pass those symbols into `MediationSpec`.

### Categorical mediator

A single categorical mediator uses the same interventional contrasts.
Without intermediate confounding, each intervention mean is a finite sum.
[Vansteelandt & Daniel (2017)](https://doi.org/10.1097/EDE.0000000000000596)

```math
\mu_{ab}=\mathbb E_W\!\left[\sum_m
  \mathbb E[Y\mid A=a,M=m,W]\,
  \Pr(M=m\mid A=b,W)\right].
```

The fit dummy-codes mediator levels for the outcome regression and fits
their probabilities with CausalTargeted's multinomial Super Learner. Supply
labels as strings or use an explicitly categorical column. Boolean, character
and symbol labels also work. Convert plain integer codes to strings if they
represent categories. Each observed category must occur in every training fold.

Plug-in estimation is the default. It supports the binary contrast in
`run_mediation_scalar`, shift grids, and factor-treatment policies in
`run_mediation`. With intermediate confounders `Z` in `moc`, the outcome
regression and mediator probabilities are averaged over the confounder
laws at their respective treatment arms before taking the sum over mediator
levels. With `moc`, the reported TE is the sum of the interventional direct
and indirect contrasts and can differ from the ordinary total effect.
`n_mc` controls antithetic Gaussian integration over numeric
confounders, using their conditional means when `n_mc=1`. With empty
`moc`, there is no numerical integration over a simulated variable.
[Díaz et al. (2021), definition of the intervention means](https://doi.org/10.1093/biomet/asaa085)

For static binary or factor arms with empty `moc` and uniform observation
weights, `estimator=:onestep` uses the two-stage score with mediator
**probability** ratios. The default cap withholds interval estimates. Set
`weight_truncation=false` to request the uncapped influence-function
standard errors. These require overlap and sufficiently accurate nuisance
fits. [Díaz et al. (2021), Theorem 1](https://doi.org/10.1093/biomet/asaa085)

Both capped and uncapped categorical one-step fits screen the whole decomposition
for weak overlap before returning estimates. The training part of each fold must
contain at least three observations in every requested treatment arm by observed
mediator level cell. The screen then pools the uncapped correction weights over
held-out observations. It checks the two inverse treatment probabilities
weighted by their respective arm indicators, and the active-arm weight multiplied
by the reference-to-active mediator probability ratio. Each vector must have an
effective sample size of at least ten, computed as the square of the sum of the
weights divided by the sum of their squares. Each mean weight must lie between
two-thirds and three. Finally, no single row may contribute more than half of the
sum of squared centred influence scores for any effect in the fitted
decomposition. These thresholds are screening heuristics. Conditional positivity
and the quality of the nuisance fits remain scientific and statistical assumptions.
[Petersen et al. (2012)](https://doi.org/10.1177/0962280210386207)

A failure returns `insufficient_overlap` and withholds NDE, NIE and TE estimates,
standard errors, intervals and influence values. For a non-null one-step contrast,
read the diagnostics with `DataFrames.metadata(table, "categorical_overlap")`.
For a factor-treatment `MediationResult` they are also available as
`result.diagnostics.categorical_overlap`. The `training_counts` matrices have
rows in `arms` order and columns in `mediator_levels` order. `weights` reports
`effective_sample_size` and `mean_weight` for the `reference`, `active` and
`cross_arm` vectors. `squared_influence_share` reports the largest share for each
effect. `reason` gives the first failed screen (`:sparse_training_cells`,
`:unstable_weights` or `:concentrated_influence`) or `:none`. Weight and influence
diagnostics are `nothing` when a sparse training cell prevents nuisance fitting.

Inspect the training counts for **both** arms. With three folds and five
observations in an arm-by-level cell, the only held-out allocation that leaves
at least three in every training set is two, two and one, in any order.
A different partition of the same subjects can therefore change whether
inference is available. Even if the counts pass, the weights or the influence
scores can still fail their checks.

Prespecify the partition for the main analysis. To assess sensitivity, repeat
the fit with separate seeds on the same subjects and retain every refusal
and its reason. Choosing the first successful partition changes which fits
enter the analysis. When reporting simulation coverage, give both the fraction
of available intervals covering the target and the number covering it per
attempt. Report variation across partitions separately from variation across
independent datasets.

A well-populated table can still conceal weak conditional overlap when
treatment depends strongly on covariates. Even when all training counts and
hard refusal checks pass (`inference_status = :available`), `categorical_overlap`
also records `weak_conditional_overlap` (`Bool`) and `warning_reason`
(`Union{Nothing, String}`), flagging borderline conditional overlap when
``\max(\text{squared\_influence\_share}) > 0.20``, ``\max(\text{weight}) > 15``,
or the `reference` or `active` arm weight effective-sample-size fraction
(``\mathrm{ESS} / n_{\mathrm{arm}}``) falls below ``0.50``. Inspect the direct
and indirect effects separately, since changes in opposite directions can leave
the total effect nearly unchanged.

Categorical mediation with `moc` provides plug-in point estimates.
Cross-fitting and missing-data handling use a single row per observation
with no time-indexed censoring histories. `mediation_sensitivity` applies to
continuous mediators.

## Natural, organic, and controlled direct effects

| Topic | Primary sources | CausalMediation surface |
|-------|-----------------|-------------------------|
| Natural direct/indirect | Pearl (2001); Robins & Greenland (1992); VanderWeele (2015) | `NaturalMediation` (empty `moc` only) |
| Organic effects | Lok (2015) | `OrganicMediation` |
| Controlled direct effect | VanderWeele (2015) | `ControlledDirect(:M => …)` |

Natural effects share the identification gate with CausalDynamics: nonempty `moc`
throws. Organic and controlled-direct paths are available for specialised
contrasts; interpret them against the cited definitions, not as drop-in
replacements for interventional TE/NDE/NIE.

`ControlledDirect` holds a continuous mediator at the specified value and
averages cross-fitted outcome-regression contrasts. Omitting `estimator` selects
`:plugin` for this effect; explicit `:onestep` and `:tmle` throw. A fixed value
of a continuous mediator has no ordinary nonparametric influence function, so
the treatment-only residual correction is invalid. The returned point estimate
depends on the outcome model. Standard errors and confidence limits are `NaN`
until a suitable inference method is implemented. Nonempty `moc` is refused:
its post-treatment distribution would also need to be integrated under each
treatment arm.

## Nested units versus clustered mediation

When observations nest in clusters, CausalDynamics owns **generative** nested
``U`` (`RandomEffectSpec`, `unroll_hierarchical_dag`). CausalTargeted owns
**sampling** hierarchy via `cluster=` on repeated-outcome / parametric MSM
(cluster-robust IF sandwich). Sampling dependence and causal interference are
distinct: changing an ordinary mediation estimator's covariance does not identify
a joint mediator intervention. Hierarchical longitudinal mediation (``A_t``,
``M_t``) remains deferred
([BOUNDARIES](https://github.com/SimonAB/CausalMediation.jl/blob/main/BOUNDARIES.md)).

## Clustered mediation

This package provides a Julia-native implementation of the static clustered
interventional mediation reference of Ham, Cheng & Li (2026,
[arXiv:2611.11903](https://arxiv.org/abs/2611.11903)). The public surface is
`ClusterMediationSpec` / `run_cluster_mediation`.

| Topic | Primary sources | CausalMediation surface |
|-------|-----------------|-------------------------|
| Cluster-randomised mediation with post-treatment confounding | Ham, Cheng & Li (2026), [arXiv:2611.11903](https://arxiv.org/abs/2611.11903) | `ClusterMediationSpec`, `run_cluster_mediation` |

The estimator targets joint-mediator stochastic interventions with intermediate
confounding and within-cluster interference under a restricted Gaussian backend
and cluster-level cross-fitting. It is a different estimand from the
`MediationSpec` nested-MC path, does not extend that path's uncertainty
contract, and does not consume an automatic `MediationQuery` certificate
(`identification=:user_assumed`).

This route retains its experimental status. Even when asymptotic intervals are
returned (`inference_status = :asymptotic`), `diagnostics.restriction_diagnostics`
(alongside `diagnostics.unstable_ratio_warning` and `diagnostics.warning_reason`)
flags fits whenever ``\max |\log \omega| > \log(20)`` before capping or when
`stabilise = true` is used under unstable ratios or unequal cluster sizes,
recording that EIF sandwich intervals remain uncalibrated in those regimes while
`ratio_cap` continues to withhold all uncertainty (`:truncated_weights`).

For the same clustered targets, `fit_bayesian_cluster_mediation` and
`bayesian_mediation_effects` provide a separate experimental **parametric
hierarchical Bayesian** route (reusing `ClusterMediationSpec` with structured
variational inference and optional `correction = :psis`), trading density-ratio
instability for explicit Gaussian random-intercept mechanisms and priors. Full
targets, equations, diagnostics, and limits:
[Clustered mediation](cluster-mediation.md).

## Recanting twins and path-specific effects

Recanting-twin constructions can define path-specific effects in settings
where natural effects are not identified (Vo–Díaz and related work). The
current `RecantingTwinMediation` type is retained as a reserved compatibility
name, but every estimation entry point throws an explanatory `ArgumentError`.
Its former implementation only relabelled an interventional decomposition and
therefore did not estimate the requested path-specific target. When an
interventional estimand is intended, request `InterventionalMediation()`
explicitly; its own identification and inference conditions still apply. The
`simulate_recanting_twin_mediation` helper remains available to generate
synthetic data for graph and model demonstrations, not to imply that the
path-specific estimator is implemented.

| Topic | Primary sources | CausalMediation surface |
|-------|-----------------|-------------------------|
| Recanting twins / path-specific | Vo & Díaz (and related) | No estimator; reserved compatibility type |
| Target-trial mediation framing | Hernán & Robins (2020) spirit | `TargetTrialMediation`, `target_trial_mediation` |

## Cross-fitting, Super Learner, and diagnostics

Nuisances reuse CausalTargeted profiles (`DEFAULT_SL_LEARNERS`,
`SMALL_N_SL_LEARNERS`, …). Fold caches (`MediationFoldCache`) fit a single
CausalTargeted covariate schema on the cleaned analysis frame so string and
categorical columns encode consistently across folds.

### Missing outcomes and covariates

Mediation runners forward incompleteness to CausalTargeted
[`handle_missing_data`](https://simonab.github.io/CausalTargeted.jl/dev/missingness/).
`run_mediation_grid`, `run_mediation_scalar`, and
`conjugate_mediation_bootstrap` (via `run_mediation_scalar_ppl`) accept
`handle_missing` (`:drop` default; `:ipcw` reweights supported interventional,
natural, and organic influence summaries and the controlled direct plug-in
contrast; for the conjugate bootstrap it draws rows with IPCW
probabilities; `:impute` /
`:ipcw_impute` for covariate gaps). Missing mediators are treated as covariates
for that policy (complete-case or mean-impute with indicators), not as a
separate mediation-specific missingness estimand. Structural MAR/MNAR claims
remain CausalDynamics certificates; this package does not invent fills inside
the EIF. Full policy catalogue:
[CausalTargeted Missingness](https://simonab.github.io/CausalTargeted.jl/dev/missingness/).

`run_tmle3_nde` is retained as a fail-fast migration entry point and throws
without fitting. Numeric static-arm users should migrate to
`run_mediation_scalar(...; estimator = :onestep, weight_truncation = false)`;
static discrete-arm users should use `run_mediation` with static policies. The
function does not silently switch to the package's one-step or targeted route.

Do not pass `learners=(:mean,)` alone for treatment contrasts.

| Topic | Primary sources | Surface |
|-------|-----------------|---------|
| TMLE / one-step | van der Laan & Rubin (2006); van der Laan & Rose | `estimator=:tmle` / `:onestep` |
| Super Learner | van der Laan, Polley & Hubbard (2007) | CausalTargeted learners |
| Nested-MC stability | Practical (Liu et al. / crumble spirit) | `mediation_n_mc_sweep`, `mediation_stability_*` |
| Missing data (IPCW / impute) | van der Laan & Rose; Little & Rubin | `handle_missing` |

Use `validate_mediation_sweep` before archiving a nested-MC stability table. It
checks the result-table contract (required columns, positive `n_mc`, finite
estimates and non-negative standard errors); it does not test exchangeability,
positivity or other causal assumptions, which remain part of the certificate.

Optional Lux Riesz representers load via weakdep (`fit_riesz_representer` after
`using Lux`, fitting a single-hidden-layer `Lux.Chain` random-feature map with
a closed-form ridge readout); `riesz_available()` reports whether the extension
is loaded. Riesz nuisances are separate from **representation** (encoder → codes).

## High-dimensional mediators via codes

Raw spectra or images are not `MediationSpec` mediators. Compress them first
with CausalDynamics [`RepresentationSpec`](https://simonab.github.io/CausalDynamics.jl/dev/api/mechanisms_contracts/#CausalDynamics.RepresentationSpec)
and `encode_to_panel`, then treat the code columns as mediators:

```julia
using CausalDynamics, CausalMediation, CausalTargeted, DataFrames

# S::Matrix (n × p), df has :A, :W, :Y
spec_rep = RepresentationSpec(
    :spectrum, [:z1, :z2], encode;  # encode: n×p → n×2 (Lux CNN/MLP or linear map)
    role = :definitional,           # or :measurement
)
cert = representation_certificate(spec_rep)
wide = encode_to_panel(df, S, spec_rep)

med = MediationSpec(:A, :Y; mediators = [:z1, :z2], covariates = [:W])
# Fit / freeze the encoder on training folds before cross-fitted EIF (DeepMed habit).
# res = run_mediation(med, wide; …)
```

- **`:definitional`**: the estimand is about the codes themselves (`M := g_θ(S)`).
- **`:measurement`**: codes are noisy observations of a latent biological mediator;
  state that in run metadata via `cert`.
- Do not expand the Lux Riesz scaffold into a full CNN here; keep Riesz as an
  optional nuisance for high-dim `moc` / features already in tabular form.

Executable sketch: CausalDynamics `examples/representation_bridge.jl`.
Application stress (codes → mediation / LMTP):
[CausalTargeted deep_scm_estimation_stress.qmd](https://github.com/SimonAB/CausalTargeted.jl/blob/main/docs/stress/deep_scm_estimation_stress.qmd).
Additive generative L3 on codes (abduction) lives in CausalDynamics Phase 2b,
not in the mediation EIF path.

## What we deliberately do not claim

- Full option parity with R `crumble` / `medoutcon` / `medRCT`
- Survival or competing-risks mediation (document as future scope)
- Replacing CausalTargeted for non-mediated LMTP

See [Comparison](comparison.md) and [BOUNDARIES.md](https://github.com/SimonAB/CausalMediation.jl/blob/main/BOUNDARIES.md).

## Counterfactual data and mediation

Counterfactual-data designs can provide information beyond ordinary observational
and interventional distributions for some nested or path-specific queries. That
possibility is relevant to natural direct effects, but identification of the
counterfactual query belongs upstream in CausalDynamics. This package currently
estimates the mediation functionals supported by its `MediationSpec` and does not
claim a general counterfactual-data identification algorithm. A future bridge
should consume an explicit identification certificate rather than infer
cross-world information from the mediator data frame.

## How much do the two components vary together?

For a discrete fit with aligned scores, call `joint_decomposition(fit)`.
The order is `(:nde, :nie, :te)`. If the direct and indirect contributions
move in opposite directions, their total can be much more precise than either
component. The sampling variance of the total equals the sum of the first
two diagonal entries plus twice the off-diagonal covariance. The three
coordinates are linearly dependent, so do not invert this matrix.

The calculation uses the sample covariance of independent-unit scores
divided by the number of units. It checks additivity and agreement with
all three reported standard errors. If any component is withheld,
`covariance` is `nothing` and `status` records the reason (checked before
score retention, so unsupported continuous-policy grids report
`:unsupported_policy` or `:mixed`). An otherwise eligible grid summary
with no retained unit scores (such as a zero-shift grid) returns
`:no_joint_scores`. The original point estimates remain in `point`.
Clustered fits have a separate cluster-level covariance calculation.

To pass the decomposition into CausalDynamics uncertainty propagation, call
`CausalDynamics.joint_uncertainty(fit; context=..., retain=false)`. When
`joint_decomposition(fit)` is `:available`, `retain=false` forwards the
``3 \times 3`` analytical covariance (`source=:analytic`), whereas `retain=true`
forwards the aligned unit influence rows (`source=:influence`) so linear
contrasts such as ``\mathrm{NDE} - \mathrm{NIE}`` can be evaluated with
`CausalDynamics.contrast_uncertainty`. Withheld or unavailable fits retain
their refusal `status`, point estimates and coordinate labels with
`covariance=nothing`.
