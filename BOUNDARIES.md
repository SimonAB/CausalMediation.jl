# Package boundaries

**Design principles:** [DESIGN.md](DESIGN.md) · [shared](https://github.com/SimonAB/causal-dynamics-book/blob/main/packages/DESIGN_PRINCIPLES.md)

## CausalMediation.jl (this package)

- Mediation estimands: interventional (RI), natural, organic, and controlled direct. `RecantingTwinMediation` is a reserved compatibility type; path-specific estimation is unsupported.
- Cross-fitted EIF / one-step / TMLE / plugin nested-MC
- Numeric MTP (`ShiftPolicy`) and factor recodes (`DiscreteTreatmentPolicy`) for interventional TE/NDE/NIE (continuous `M`, with or without intermediate confounders)
- Single categorical mediator for interventional effects, summing over levels.
  Plug-in estimation supports numeric and factor policies, with optional
  numeric intermediate confounders. Static binary and factor arms with empty
  `moc` have an unweighted one-step route.
- `moc` intermediate confounding; δ-grids; target-trial constructors
- Optional Lux Riesz-representer extension
- Experimental static clustered stochastic mediation:
  - Frequentist Theorem 2 reference: `ClusterMediationSpec` /
    `run_cluster_mediation`, Gaussian random-intercept laws and quadratic outcome
    regression, exact integration and canonical cluster scores. Ordinary `te` and
    `stochastic_total` remain distinct; no automatic graph certificate.
  - Parametric hierarchical Bayesian route (`0.3.0`):
    `fit_bayesian_cluster_mediation` / `bayesian_mediation_effects`
    (`BayesianClusterMediationFit`, `cluster_mediation_design_dimensions`),
    fitting one-level random-intercept Gaussian mechanisms via `CausalTargeted`'s
    structured VI engine with exact Gaussian integration and optional
    `correction = :psis` via `CausalTargetedPSISExt`.

## CausalTargeted.jl

- LMTP, sequential LMTP, Super Learner, `ShiftPolicy`, DiD, g-computation
- `DiscreteTreatmentPolicy` / sequential factor recodes (LMTP; mediation EIF stays in CausalMediation)
- Internal `CausalTargeted.MediationSPI` helpers consumed by this package; CausalTargeted no longer exports mediation façades

## CausalDynamics.jl

- Graphs, `MediationQuery` / `identify`, certificates (`moc`, effect kind)

## DAGMakie.jl / CausalWorkbench.jl

- `DAGMakie.jl` owns static causal diagram figures, editable `DAGState`, and the base Bonito studio (`dag_studio`)
- `CausalWorkbench.jl` extends `dag_studio(...)` with temporal unrolling, shared-`U` simulation, data falsification, certified LMTP, Quarto widgets, Tailscale rooms, and MCP; mediation estimation algorithms remain here

## Missingness

- Reuse CausalTargeted `handle_missing_data` on grids / scalar / PPL bootstrap;
  keep strategy parity with Targeted where scientifically valid
- The retired `run_tmle3_nde` entry point throws before fitting or applying a
  missingness strategy; use the documented static-arm migration path.
- Same stratum × rung rule: no silent `Missing` → `Float64`; survival/censoring
  semantics stay in Targeted

## Out of scope (for now)

- Joint categorical mediator laws and mixed categorical and continuous mediators
- Hierarchical longitudinal mediation (``A_t``, ``M_t`` under nested units),
  flexible/classification-based clustered mediation and arbitrary cluster
  covariance. The new static Gaussian reference is narrower than these targets.
- Raw high-dimensional tensors as mediators (spectra, images): compress first via
  CausalDynamics `RepresentationSpec` / `encode_to_panel`, then pass **code**
  columns to `MediationSpec`; see [Methods](docs/src/methods.md#high-dimensional-mediators-via-codes)
- Survival / competing-risks mediation
- One-step / TMLE for a fixed continuous mediator value, and controlled direct
  effects with post-treatment mediator-outcome confounders (`moc`)
- Sequential / longitudinal mediation (`A_t`, `M_t`)
- Default GPU deep Riesz nets
- Biological pathway registries
- Deep generative mechanisms with non-additive (encoder) abduction on raw
  image/tensor nodes; prefer Phase 1 codes + CausalDynamics Phase 2b
  `:generative` additive L3 on those codes
- UniversalDiffEq / Flux hard wiring in CausalDynamics (Lux mechanisms + user
  encoders only; Flux remains MLJFlux / AgeSCM)
- Full MIRS cohort fixtures in-package (synthetic spectra in Targeted stress)
- MixedModels / lme4-style fitting (application layer)
