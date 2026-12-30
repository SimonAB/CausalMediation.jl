# Changelog

All notable changes to CausalMediation.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.2] - 2026-12-30

### Changed

- Tag clean `v0.4.2` release including `cluster_mediation_priors`, `JointUncertainty`, factorised PSIS diagnostics, and optional Turing NUTS extension.

## [0.4.1] - 2026-12-30

- Record PSIS backend, provider version and tail rule for accepted and rejected cluster mediation corrections. Preserve the requested backend when non-convergence prevents smoothing.

- Add a worked enclosure experiment with analytic individual and peer pathways. Retain the unequal-site design as a stress test for unstable inference.
- Integrate mixed mediator interventions only for the focal member and reuse the design pseudoinverse for the two Gaussian regressions.
- Correct the cluster mediation signature in the documentation to show the existing log-ratio threshold of 15.

## [0.4.0] - 2026-12-25

### Added

- Export `ClusterMediationResult` returned by `run_cluster_mediation`.
- Add `CausalDynamics.joint_uncertainty(::ClusterMediationResult)` bridge, propagating `:unavailable` and `:truncated_weights` statuses cleanly when asymptotic inference is withheld or non-finite.

### Changed

- Add an overlap / density-ratio gate (`max_log_ratio_gate = 15.0`) to uncapped `run_cluster_mediation` fits, downgrading `inference_status` to `:inadequate_overlap` and withholding SEs, joint covariance, influence curves, and Wald intervals (`NaN`) under extreme density ratios or non-finite/explosive estimates.

## [0.3.9] - 2026-12-22

### Added

- `joint_decomposition` reports joint sampling covariance for additive direct, indirect and total effects when aligned unit scores support inference, and `CausalDynamics.joint_uncertainty(::MediationResult; context, retain)` converts mediation fits directly into `JointUncertainty`.
- Categorical mediation diagnostics include `weak_conditional_overlap` and `warning_reason` to flag borderline propensity/mediator weight concentration even when training-fold counts pass.
- `run_cluster_mediation` diagnostics include `restriction_diagnostics`, `unstable_ratio_warning`, and `warning_reason` to document retained experimental restrictions under unstable density ratios or stabilised unequal-size fits.

### Documentation

- Explain why sparse arm-by-level counts make availability sensitive to
  cross-fitting partitions and how to report refusals alongside coverage.

## [0.3.8] - 2026-12-20

### Changed

- The single categorical mediator one-step estimator checks training-fold
  counts by arm and level, correction weights and influence concentration.
  When support is inadequate, `insufficient_overlap` withholds the direct,
  indirect and total effects together. Large opposing errors can cancel in
  the total. Inspect `DataFrames.metadata(table, "categorical_overlap")` for
  the scalar fit or `diagnostics.categorical_overlap` for the grid.
  These are empirical safeguards. Plug-in estimates are unchanged.
- Discrete-treatment propensity ratio fits now use `metalearner = :invmse`
  (matching continuous/binary treatment fits) to avoid `NNloglik` convergence
  failures under collinear candidate learners.

## [0.3.7] - 2026-12-16

### Added

- EIF standard errors with nonempty mediator–outcome confounders (`moc`), including `DiscreteTreatmentPolicy` recodes.
- Interventional mediation effects through a single categorical mediator, summing plug-in estimates over observed levels with one-step EIF inference for eligible static arms.
- Continuous-mediator sensitivity analysis (`mediation_sensitivity`) matched to the signed, bounded treatment contrast selected by the scalar summary.
- Documenter guide for intermediate-confounder and categorical-mediator inference (`docs/src/intermediate-inference.md`).

## [0.3.6] - 2026-12-14

### Changed

- Allow CausalDynamics 0.10 alongside 0.9. The estimators and their defaults are unchanged.

## [0.3.5] - 2026-12-12

### Changed

- Require Julia 1.13+, CausalDynamics 0.9, and CausalTargeted 0.9.
- Run Lux Riesz extension tests in CI; keep a core-only job that verifies
  the extension remains unloaded.

## [0.3.4] - 2026-12-08

### Changed

- Allow CausalDynamics 0.8 and CausalTargeted 0.9 alongside the previously supported companion versions.

## [0.3.3] - 2026-12-05

### Changed

- Widened `CausalDynamics` compat to `0.6, 0.7` so docs and dependents can
  resolve against the `@scm` / `Do` release tip.
- Docs: mediation tutorial and manual polish; CI paths-ignore / cancel-in-progress.

## [0.3.2] - 2026-12-03

### Performance & compatibility

- Eliminated `Core.Box` in `run_mediation_grid`, optimised conjugate bootstrap,
  adopted `MediationSPI.complement_indices`, and added a `PrecompileTools`
  workload.
- Updated `CausalDynamics` and `CausalTargeted` compat to `0.6`.

## [0.3.1] - 2026-11-28

### Added

- Exported `TrialShiftPolicy` for explicit target-trial arm shifts in
  `target_trial_mediation` and `MediationSpec(::TargetTrialMediation)`.
- `Aqua.jl` quality test suite (`test/test_aqua.jl`), Julia `1.12` in the CI
  matrix, and a core-only (extensions-unloaded) CI job (`test/run_core_tests.jl`).

### Changed

- Migrated all internal `CausalTargeted._*` helper calls to the documented
  `CausalTargeted.MediationSPI` submodule (requires `CausalTargeted` `0.5.3+`).
- Replaced `GLM.coef(lm(...))` in `conjugate_mediation_bootstrap` with
  `LinearAlgebra`'s `\` solver and removed `GLM` from hard dependencies.
- Documented the `0.3.0` Bayesian cluster mediation route in `DESIGN.md` and
  `BOUNDARIES.md`, and removed stale `run_crumble_*` façade and recanting-twin
  metadata claims.

### Fixed

- `target_trial_mediation` now wires `intervention_d0` and `intervention_d1`
  into distinct `policy_d0` and `policy_d1` (`TrialShiftPolicy`) and propagates
  `baseline_shift` through `run_mediation` / `run_mediation_grid`.
- `CausalMediationLuxExt` now implements a genuine single-hidden-layer
  `Lux.Chain(Lux.Dense(p => hidden, tanh), Lux.Dense(hidden => 1))` using
  `Lux.setup` / `Lux.apply` with a closed-form ridge readout.
- `spec_from_identification` now accepts `relation_kinds` and enforces the
  `semantic_fingerprint !== nothing` refusal gate matching `plan_mediation`.

## [0.3.0] - 2026-11-20

### Added

- Experimental parametric hierarchical Bayesian clustered stochastic mediation:
  `BayesianClusterMediationFit`, `cluster_mediation_design_dimensions`,
  `fit_bayesian_cluster_mediation`, and `bayesian_mediation_effects` (with
  optional `correction = :psis` via `CausalTargetedPSISExt` after `using PSIS`).
  Reuses `ClusterMediationSpec` (`weighting` and `π` metadata) and fits
  factorised one-level random-intercept Gaussian mechanisms via
  `CausalTargeted`'s structured variational engine
  `q(β, b) q(σ_ε⁻²) q(σ_b⁻²)`, followed by exact $O(1)$ exchangeable-covariance
  Gaussian integration over random intercepts and `(Z, M)` across shared
  posterior draws. This is a parametric Bayesian alternative rather than a
  semiparametric EIF estimator: it trades density-ratio instability for explicit
  parametric mechanism and prior assumptions.
- Independent experimental canonical cluster-mediation reference from Ham,
  Cheng & Li (2026): `ClusterMediationSpec` / `run_cluster_mediation`, Gaussian
  process laws, quadratic outcome regression and exact Gaussian integration.
  Whole-cluster folds, cluster/individual weighting and joint EIF covariance
  preserve the intervention target. Ordinary treatment `te` is separate from
  `stochastic_total`. Capped fits withhold uncertainty. Includes analytic tests
  and a synthetic example. Active log-ratio diagnostics accompany fits. Initial
  400-replication calibration at each of 100 and 300 clusters shows extreme
  uncapped estimates and undercoverage; routine inferential use is not advised.
  Optional `stabilise=true` implements Appendix I.2's weighted intercept
  fluctuation. Score-level agreement with the authors' R routines is checked;
  point stability improves in the synthetic ablation but interval undercoverage
  persists. Flexible learners and end-to-end fitted R concordance remain deferred.

### Fixed

- Centre and scale outcome inputs before forming quadratic monomials; transform
  their Gaussian moments consistently. This preserves exact integration and
  prevents numerical rank loss after changing a confounder's measurement origin.

## [0.2.0] - 2026-11-08

### Added

- Static binary and factor-arm one-step inference now exposes
  `weight_truncation::Bool=true`. The compatibility default preserves point fits
  but marks otherwise eligible uncertainty unavailable with `:truncated_weights`
  for the capped route, even if no observed weight reaches the cap; `false`
  requests the untruncated static-arm EIF, subject to the usual overlap,
  nuisance-model and moment assumptions.

### Changed

- `RecantingTwinMediation` is now a reserved unsupported compatibility entry.
  Public estimation routes fail with an explanatory error instead of relabelling
  an interventional decomposition as path-specific effects.
- `run_tmle3_nde` is retained as a fail-fast migration entry point. It now
  throws an informative error rather than fitting or silently changing to a
  different estimator.

### Fixed

- Numeric binary static-arm mediation restores exact off-arm zero propensity
  weights after truncation, while retaining the existing truncation of positive
  weights.
- Static discrete-arm, empty-`moc`, unweighted one-step mediation includes the
  mediator-stage residual in its full two-stage EIF.
- Unsupported score contracts keep point fits but expose `NaN` inferential
  SEs/limits and an explicit `inference_status`: plug-in/outcome-only TMLE,
  clamped continuous policies, factual-treatment dependent recodes, intermediate
  confounding and unmatched IPCW scores. Identical arms give exact zero effects.

- Controlled direct effects now use cross-fitted plug-in estimation by default.
  Explicit one-step / TMLE and nonempty `moc` are refused because the previous
  residual correction was not a valid continuous-mediator point-intervention
  EIF. SEs and confidence limits are `NaN` until suitable inference is added.
- Forward IPCW weights through natural, organic, and controlled direct
  estimators, including their scalar, grid, and spec entry points.

### Changed

- Unit tests: share MAR missing-Y helper across scalar / bootstrap / TMLE3
  IPCW blocks; keep one full truth check on the scalar path.
- Expanded `moc` gloss on `MediationSpec`; documented `grid.jl` vs
  `mediation_grid.jl` file roles in DESIGN.md. CausalTargeted no longer exports
  mediation façades — this package is the primary surface.
- Consume CausalDynamics orthogonal temporal declarations (`temporal_support`,
  `value_representation`, `referent_id`, `graph_kind`). Mediator semantics and
  constitutive-path rejection remain gated on Dynamics certificates; natural
  effects are never silently relabelled as interventional.

### Added

- `assert_causal_mediator_paths!` and optional `relation_kinds` on
  `plan_mediation` refuse constitutive / participation / measurement mediators
  as ordinary NDE/NIE routes. `relation_kinds` (`MediationRelationKinds`) may be
  a per-edge `(source, target) => kind` Dict, a per-mediator Dict, or a
  CausalDynamics `TemporalDAGSpec` / `TemporalUnrolling`; every treatment →
  mediator → outcome edge must be declared — undeclared route edges are refused,
  never defaulted to `:causal_influence`. `plan_mediation` requires
  `relation_kinds` when the certificate carries a `semantic_fingerprint`.
- Getting started documents the mediator-relation gate alongside
  `assert_natural_admissible!`.

## [0.1.2] - 2026-08-25

### Added

- Methods + BOUNDARIES: nested units hand-off (CausalDynamics generative nest;
  CausalTargeted `cluster=` sandwich; hierarchical longitudinal mediation deferred).
- Document high-dim mediators via CausalDynamics `RepresentationSpec` /
  `encode_to_panel` (codes as `MediationSpec` mediators); BOUNDARIES and methods
  docs. Integration test: `test/test_representation_bridge.jl`.
- Point methods docs at CausalTargeted Deep SCM estimation stress; clarify
  Phase 2a/2b vs deferred non-additive DeepSCM / Flux / MIRS in BOUNDARIES.
- Missingness parity: mediation grids / scalar attach CausalTargeted
  `missingness_metadata`; all four `handle_missing` strategies exercised in
  Targeted `test_missing_strategies_matrix.jl`.
- Methods docs: dedicated missing-outcomes subsection pointing at CausalTargeted
  Missingness catalogue (IPCW / impute; mediators as covariates under policy).

## [0.1.1] - 2026-08-18

### Added

- Interventional TE / NDE / NIE under a factor recode of `A` (continuous `M`):
  `MediationSpec` accepts `DiscreteTreatmentPolicy` on both arms, dummy-coded Q,
  Díaz–Williams classification ratios from CausalTargeted, and
  `simulate_categorical_a_mediation`. Natural / organic / RT / CDE and nonempty
  `moc` remain numeric-`A` only. Mixed `ShiftPolicy` / discrete arms throw.
  Getting-started and README show the recode `MediationSpec`.

### Fixed

- `run_tmle3_nde` applies `handle_missing` IPCW via `weighted_influence_summary`
  ([#6](https://github.com/SimonAB/CausalMediation.jl/issues/6)).
- `_predict_sl` / `_fit_sl_outcome` reject schema covariate mismatch; conjugate
  bootstrap error names `handle_missing`
  ([#7](https://github.com/SimonAB/CausalMediation.jl/issues/7)).

### Changed

- Fold caches fit CausalTargeted `CovariateSchema` once on the cleaned frame
  ([#3](https://github.com/SimonAB/CausalMediation.jl/issues/3)).
- `handle_missing` on grid / scalar / TMLE3 applies IPCW weights to the
  interventional EIF; `conjugate_mediation_bootstrap` no longer silent
  `dropmissing` ([#4](https://github.com/SimonAB/CausalMediation.jl/issues/4)).

## [0.1.0] - 2026-08-08

### Added

- Initial General registration: interventional / natural / organic / controlled /
  recanting-twin mediation on CausalDynamics certificates and CausalTargeted
  Super Learner nuisances.
