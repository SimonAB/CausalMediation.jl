# Getting started

```@meta
CurrentModule = CausalMediation
```

CausalMediation estimates interventional TE / NDE / NIE (and related families) once
[CausalDynamics.jl](https://simonab.github.io/CausalDynamics.jl/dev/) has supplied a
`MediationQuery` and adjustment set. [CausalTargeted.jl](https://simonab.github.io/CausalTargeted.jl/dev/)
provides Super Learner profiles and MTP nuisances.

DAG figures follow Cinelli, Forney & Pearl (2024,
[SMR](https://doi.org/10.1177/00491241221099552)) for good/bad controls, and
Hong et al. (2024, [HSORM](https://doi.org/10.1007/s10742-024-00327-4)) /
Vansteelandt & Daniel (2017, [Epidemiology](https://doi.org/10.1097/EDE.0000000000000596))
for multiple mediators and post-treatment confounding. Plotting uses DAGMakie
directly (`dagplot`, `dagplot_mediation`, `structural_edge_labels`, `edge_routing`,
[`CurvedEdge`](https://simonab.github.io/DAGMakie.jl/dev/api/)).

Papers implemented in each section are named at the section opening; the full
map is in [Methods](methods.md) and [References](references.md).

```julia
using Pkg
Pkg.add("CausalMediation")
```

Load plotting backends when you want figures:

```julia
using CausalMediation, CausalTargeted, CausalDynamics, DAGMakie, CairoMakie
```

In these interventional examples, the historical result fields `nde` and `nie`
mean interventional direct and indirect contrasts. They do not imply natural
effects. Aggregate contrast labels on the slimmer diagrams summarise the
chosen decomposition; they are not structural coefficients for individual edges.

Each walk-through uses a **full mediation DAG** for identification (adjust baseline
confounders only; never treat the mediator as a good control), then a slimmer
**estimand diagram** for path labels. Use [`edge_routing`](https://simonab.github.io/DAGMakie.jl/dev/api/)
/ [`CurvedEdge`](https://simonab.github.io/DAGMakie.jl/dev/api/) when a fork or skip
chord needs a bow (spine edges stay straight); skip chords on the baseline usually
bow downward (`side = :right`), elevated forks upward.

## Reading these examples

For one analysis developed from the scientific question to its interpretation,
begin with the [two-arm mediation contrast](tutorial-mediation.md). This page is a collection
of worked examples for consulting as the design or estimand changes. Each named
example starts a separate analysis; variables reused between examples do not
represent one continuing cohort.

```@contents
Pages = ["getting-started.md"]
Depth = 2
```

## 1. Interventional mediation (NDE / NIE)

The field names below refer to interventional direct and indirect effects, as
defined in the [three-mean tutorial](tutorial-mediation.md).

Implements interventional TE / NDE / NIE under MTP shifts following
Vansteelandt & Daniel (2017,
[Epidemiology](https://doi.org/10.1097/EDE.0000000000000596)), Díaz & Hejazi
(2020, [JRSS-B](https://doi.org/10.1111/rssb.12362)), and Liu et al. (2024,
[arXiv:2408.14620](https://arxiv.org/abs/2408.14620)).

**Graph.** Baseline confounding with mediator `M` on `A → Y`.

```@example mediation-walk
using CausalMediation, CausalTargeted, CausalDynamics, DAGMakie, CairoMakie, StableRNGs
nothing # hide
```

```@example mediation-walk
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
spec = spec_from_identification(id)
spec.mediators, spec.covariates, spec.moc
```

**Graph (identification).** Full mediation DAG; adjust `W` only (`M` is a mediator, not a good control).

```@example mediation-walk
for (name, pos) in zip(("W", "A", "M", "Y"), ((0.0, 0.0), (1.2, 0.0), (2.4, 1.0), (3.6, 0.0)))
    apply_command!(g, MoveNode(NodeID(name), pos))
end
fig, _, _ = dagplot(g;
    color_by = :adjustment,
    adjustment = Set([1]),
    edge_routing = Dict(
        (1, 4) => CurvedEdge(bow = 0.18, side = :right),
        (1, 3) => CurvedEdge(bow = 0.12),
    ),
    title = "Good control W (mediation DAG)",
)
fig
```

**Estimate.** One-step interventional decomposition at δ = 0.5.

```@example mediation-walk
df, _truth = simulate_continuous_mtp_mediation(200; rng = StableRNG(7))
res = run_mediation(
    spec, df;
    deltas = [0.5],
    folds = 2,
    n_mc = 16,
    estimator = :onestep,
    learners = DEFAULT_SL_LEARNERS,
    parallel = false,
    rng = StableRNG(8),
)
d = CausalMediation.decompose(res)
d
```

This clamped continuous-policy example retains point estimates. Its table's
`inference_status` explains the unavailable SEs and confidence limits. Static
discrete treatment arms with or without `moc` have a separate supported one-step
score; see [Methods](methods.md) for the assumptions and observed calibration limits.

The default `weight_truncation=true` selects the capped route and preserves
static-arm point estimates, while marking otherwise eligible inference as
`:truncated_weights` even if no observed weight reaches the cap. This status
follows the configured route; it is not an empirical cap-activation test. The
untruncated option is for genuinely static binary or factor arms;
it is not valid for this continuous shift or the row-dependent identity/recode
example below.

For a static binary contrast, the two intervention arms are constant across
subjects. Setting `weight_truncation=false` requests the untruncated two-stage
EIF; ordinary overlap, nuisance-model and moment assumptions still apply, and
this does not guarantee nominal finite-sample coverage.

```@example static-walk
using CausalMediation, CausalTargeted, StableRNGs

df_static, _ = simulate_mediation(200; rng = StableRNG(11))
df_static.A = string.(Int.(df_static.A))
spec_static = MediationSpec(
    :A, :Y;
    mediators = [:M],
    covariates = [:W],
    policy_d0 = discrete_static_policy("0"; levels = ["0", "1"]),
    policy_d1 = discrete_static_policy("1"; levels = ["0", "1"]),
)
static_res = run_mediation(
    spec_static, df_static;
    estimator = :onestep,
    learners = (:glm, :mean),
    folds = 2,
    weight_truncation = false,
    parallel = false,
    rng = StableRNG(12),
)
(static_res.estimates, static_res.se, static_res.diagnostics.inference_status)
```

**Graph (mediation paths).** Direct and indirect routes with `W` omitted (already adjusted).

```@example mediation-walk
fig, _, _ = dagplot_mediation(["A", "M", "Y"];
    title = "Mediation paths (A → M → Y, A → Y)",
)
fig
```

**Graph (NDE / NIE).** NDE on the direct path `A → Y`; NIE via the mediator arm `A → M` (δ = 0.5).

```@example mediation-walk
using Graphs: edges, src, dst

g_med, _ = mediation_graph(["A", "M", "Y"])
elookup = Dict(
    (1, 3) => "Direct\n$(round(d.nde; digits = 2))",
    (1, 2) => "Indirect\n$(round(d.nie; digits = 2))",
)
fig, _, _ = dagplot_mediation(["A", "M", "Y"];
    elabels = structural_edge_labels(g_med, [
        get(elookup, (src(e), dst(e)), "") for e in edges(g_med)
    ]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Interventional mediation (δ = 0.5)",
)
fig
```

Without a graph, construct `MediationSpec` by hand (same estimation path):

```julia
spec = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W])
```

## 2. Factor treatment (recode MTP)

Implements the same interventional mediation targets on a finite treatment
recode (Díaz–Williams classification density ratios via CausalTargeted; Liu et
al., 2024). Interventional TE / NDE / NIE under a finite recode of categorical
`A` (continuous `M`). Both arms must be `DiscreteTreatmentPolicy`.

```@example factor-walk
using CausalMediation, CausalTargeted, CausalDynamics, DAGMakie, CairoMakie, StableRNGs

df, truth = simulate_categorical_a_mediation(280; rng = StableRNG(9))
identity = discrete_recode_policy(Dict{String, String}())
recode = discrete_recode_policy(truth.recode)
spec = MediationSpec(
    :A, :Y;
    mediators = [:M],
    covariates = [:W],
    policy_d0 = identity,
    policy_d1 = recode,
)
res = run_mediation(
    spec, df;
    folds = 2, n_mc = 16, estimator = :onestep,
    learners = DEFAULT_SL_LEARNERS,
    rng = StableRNG(10),
)
CausalMediation.decompose(res)
```

**Graph (identification).** Same confounded mediation DAG as §1 (`W` good control; `M` on causal paths).

```@example factor-walk
g_id = @dag begin
    W → A
    W → M
    W → Y
    A → M → Y
    A → Y
    exposure = A
    outcome = Y
end
id_factor = identify(g_id, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional))
for (name, pos) in zip(("W", "A", "M", "Y"), ((0.0, 0.0), (1.2, 0.0), (2.4, 1.0), (3.6, 0.0)))
    apply_command!(g_id, MoveNode(NodeID(name), pos))
end
fig, _, _ = dagplot(g_id;
    color_by = :adjustment,
    adjustment = Set([1]),
    edge_routing = Dict(
        (1, 4) => CurvedEdge(bow = 0.18, side = :right),
        (1, 3) => CurvedEdge(bow = 0.12),
    ),
    title = "Factor A — mediation DAG (good control W)",
)
fig
```

A factor treatment can also have [intermediate confounders](intermediate-inference.md).
Natural, organic and controlled-direct families require numeric treatment. `RecantingTwinMediation` is reserved and unsupported.

### A categorical mediator

For a binary treatment, supply a mediator column whose values are labels.
The plug-in estimate uses an outcome prediction for each level and weights
it by the fitted mediator probability under the reference or active arm.
Here the mediator's second level is more common under active treatment,
and changing its probability from 0.2 to 0.7 increases the mean outcome
by 1 on the modelled scale. See the [method and inference conditions](methods.md#categorical-mediator).

```@example categorical-mediator
using CausalMediation, DataFrames, Random

rng = MersenneTwister(2033)
A = rand(rng, 0:1, 600)
M = ifelse.(rand(rng, 600) .< 0.2 .+ 0.5 .* A, "present", "absent")
Y = 0.5 .* A .+ 2 .* (M .== "present") .+ randn(rng, 600)
data = DataFrame(; A, M, Y)

run_mediation_scalar(
    data, :A, :Y; covar = Symbol[], mediators = [:M],
    folds = 3, estimator = :plugin, learners = (:glm,), rng,
)
```

## 3. Intermediate confounding (`moc`)

Implements intermediate-confounder mediation of Hejazi et al. (2023,
[Biostatistics](https://doi.org/10.1093/biostatistics/kxac002)). When a
post-treatment confounder `L` sits on the `A → M → Y` pathway, natural effects
are not admissible. Pass `moc = [:L]` and select an interventional effect kind.

```@example moc-walk
using CausalMediation, CausalTargeted, CausalDynamics, DAGMakie, CairoMakie, StableRNGs

df, _ = simulate_intermediate_confounding_mediation(200; rng = StableRNG(3))
spec = MediationSpec(
    :A, :Y;
    mediators = [:M],
    covariates = [:W],
    moc = [:L],
    effect = InterventionalMediation(),
)
res = run_mediation(
    spec, df;
    deltas = [0.5],
    folds = 2,
    n_mc = 12,
    parallel = false,
    rng = StableRNG(4),
)
d = CausalMediation.decompose(res)
assumptions(spec)
```

**Graph (structure).** `L` is a **mediator-outcome confounder** (`moc`): it sits on `A → L → M` and opens bias if ignored.

```@example moc-walk
g_moc = @dag begin
    W → A
    W → L
    W → M
    W → Y
    A → L
    A → M
    A → Y
    L → M
    L → Y
    M → Y
    exposure = A
    outcome = Y
end
id_moc = identify(g_moc, MediationQuery(:A, :Y, [:M]; effect_kind = :interventional))
for (name, pos) in zip(("W", "A", "L", "M", "Y"), ((0.0, 0.0), (1.2, 0.0), (2.4, 1.0), (3.6, 0.0), (4.8, 0.0)))
    apply_command!(g_moc, MoveNode(NodeID(name), pos))
end
fig, _, _ = dagplot(g_moc;
    color_by = :adjustment,
    adjustment = Set([1]),
    edge_routing = Dict(
        (1, 5) => CurvedEdge(bow = 0.18, side = :right),
        (2, 5) => CurvedEdge(bow = 0.18, side = :right),
        (3, 5) => CurvedEdge(bow = 0.14, side = :right),
        (1, 4) => CurvedEdge(bow = 0.10, side = :right),
        (1, 3) => CurvedEdge(bow = 0.10),
    ),
    title = "Intermediate confounding (moc = L)",
)
fig
```

**Graph (interventional effects).** Post-treatment confounder `L` on the `A → M` arm; estimation conditions on `L` via `moc = [:L]` (Coffman-style partial paths; see Hong et al. 2024, Fig. 4).

```@example moc-walk
using Graphs: edges, src, dst

g_eff_state = @dag begin
    A → L → M → Y
    A → M
    A → Y
end
g_eff = derive_graph(g_eff_state).graph
for (name, pos) in zip(("A", "L", "M", "Y"), ((0.0, 0.0), (1.2, 1.0), (2.4, 0.0), (3.6, 0.0)))
    apply_command!(g_eff_state, MoveNode(NodeID(name), pos))
end
elookup = Dict(
    (1, 4) => "Direct\n$(round(d.nde; digits = 2))",
    (1, 3) => "Indirect\n$(round(d.nie; digits = 2))",
)
fig, _, _ = dagplot(g_eff_state;
    edge_routing = Dict((1, 4) => CurvedEdge(bow = 0.14, side = :right)),
    elabels = structural_edge_labels(g_eff, [
        get(elookup, (src(e), dst(e)), "") for e in edges(g_eff)
    ]),
    elabels_fontsize = 13,
    elabels_distance = 14,
    elabels_rotation = 0,
    title = "Interventional effects (moc = [L])",
)
fig
```

`assert_natural_admissible!` throws if you request `NaturalMediation` with nonempty
`moc` (the same gate as CausalDynamics `identify`).
`assert_causal_mediator_paths!` (and `plan_mediation(...; relation_kinds=…)`)
refuse constitutive, participation, or measurement relations as ordinary
NDE/NIE mediator routes — those are not causal-influence paths. Relation kind
is declared, never inferred: pass `(source, target) => kind` for every edge on
each treatment → mediator → outcome route, or the CausalDynamics
`TemporalDAGSpec` whose `LaggedEdge.relation_kind` values carry the
declarations. A route edge with no declaration is refused rather than assumed
causal, and `plan_mediation` insists on `relation_kinds` whenever the
certificate carries a `semantic_fingerprint` (i.e. came from a semantically
typed graph).

## 4. Multiple ordered mediators

Applied work often has **causally ordered** mediators (`M₁ → M₂`) with direct arms
from `A` to each (Hong et al. 2024, Fig. 3; Vansteelandt & Daniel 2017). Interventional
TE / NDE / NIE treat the mediator vector jointly. A path-specific target needs
an estimator that matches its identification assumptions; the reserved
`RecantingTwinMediation` compatibility type currently errors (§5).

```@example multi-walk
using CausalMediation, CausalTargeted, CausalDynamics, DAGMakie, CairoMakie, StableRNGs

df, _ = simulate_recanting_twin_mediation(220; rng = StableRNG(13))
spec = MediationSpec(
    :A, :Y;
    mediators = [:M1, :M2],
    covariates = [:W],
    effect = InterventionalMediation(),
)
res = run_mediation(
    spec, df;
    deltas = [1.0],
    folds = 2,
    n_mc = 12,
    parallel = false,
    learners = DEFAULT_SL_LEARNERS,
    rng = StableRNG(14),
)
CausalMediation.decompose(res)
```

**Graph (identification).** Baseline `W`; ordered chain `A → M₁ → M₂ → Y` plus direct `A → M₂` and `A → Y`.

```@example multi-walk
g_multi = @dag begin
    W → A
    W → M1
    W → M2
    W → Y
    A → M1
    A → M2
    A → Y
    M1 → M2
    M1 → Y
    M2 → Y
    exposure = A
    outcome = Y
end
id_multi = identify(g_multi, MediationQuery(:A, :Y, [:M1, :M2]; effect_kind = :interventional))
for (name, pos) in zip(("W", "A", "M1", "M2", "Y"), ((0.0, 0.0), (1.2, 0.0), (2.4, 1.0), (3.6, 0.0), (4.8, 0.0)))
    apply_command!(g_multi, MoveNode(NodeID(name), pos))
end
fig, _, _ = dagplot(g_multi;
    labels = ["W", "A", "M₁", "M₂", "Y"],
    color_by = :adjustment,
    adjustment = Set([1]),
    edge_routing = Dict(
        (1, 5) => CurvedEdge(bow = 0.18, side = :right),
        (2, 5) => CurvedEdge(bow = 0.18, side = :right),
        (3, 5) => CurvedEdge(bow = 0.14, side = :right),
        (1, 4) => CurvedEdge(bow = 0.10, side = :right),
        (1, 3) => CurvedEdge(bow = 0.10),
    ),
    title = "Ordered mediators (good control W)",
)
fig
```

## 5. Recanting structures and supported targets

When mediators share a **recanting** structure (`A → M₁ → M₂`, `A → M₂`),
natural path-specific effects require identification conditions beyond the
ordinary interventional decomposition (Vo & Díaz; see
[Methods — recanting twins](methods.md)). `RecantingTwinMediation` is retained
as a reserved compatibility type, but estimation throws: its former
implementation only relabelled interventional effects and did not estimate a
path-specific target. If the interventional target is intended, select
`InterventionalMediation()` explicitly and interpret it under its own
assumptions. `simulate_recanting_twin_mediation` remains a synthetic-data helper
for demonstrating graph structure.

**Graph (path structure).** Highlight the `M₁` arm (via `M₂`) versus the direct `A → M₂` shortcut.

```@example rt-walk
using DAGMakie, CairoMakie
nothing # hide
```

```@example rt-walk
g_rt = @dag begin
    A → M1
    A → M2
    A → Y
    M1 → M2
    M1 → Y
    M2 → Y
end
for (name, pos) in zip(("A", "M1", "M2", "Y"), ((0.0, 0.0), (1.2, 1.0), (2.4, 0.0), (3.6, 0.0)))
    apply_command!(g_rt, MoveNode(NodeID(name), pos))
end
fig, _, _ = dagplot(g_rt;
    labels = ["A", "M₁", "M₂", "Y"],
    edge_routing = Dict(
        (1, 2) => CurvedEdge(bow = 0.18),
        (1, 4) => CurvedEdge(bow = 0.20, side = :right),
    ),
    title = "Recanting structure (A → M₁ → M₂ → Y, A → M₂)",
)
fig
```

## 6. Clustered mediation

Implements the static clustered interventional mediation reference of Ham, Cheng
& Li (2026, [arXiv:2611.11903](https://arxiv.org/abs/2611.11903)). This path is
separate from `MediationSpec` / `run_mediation`: it uses
`ClusterMediationSpec` with either `run_cluster_mediation` (a restricted
Gaussian EIF backend with cluster-level cross-fitting) or the experimental
parametric hierarchical Bayesian route (`fit_bayesian_cluster_mediation` /
`bayesian_mediation_effects`).

Targets, runnable examples, assumptions, diagnostics, and inference limits are
documented on the dedicated page: [Clustered mediation](cluster-mediation.md).
See also [Methods — Clustered mediation](methods.md).

## 7. Natural, organic, and controlled direct effects (no `moc`)

When there is **no** exposure-induced mediator–outcome confounder (`moc` is
empty), natural direct and indirect effects (`NaturalMediation`; Robins &
Greenland, 1992; Pearl, 2001) and organic effects (`OrganicMediation`; Lok,
2015) pass the package’s intermediate-confounding gate alongside interventional
effects. An empty `moc` is not sufficient for causal identification: natural
effects additionally require their cross-world assumptions, and organic effects
require the assumptions of the specified organic intervention. Absence of a
recorded confounder does not establish absence of confounding. When you can set the
mediator to a specific constant value (for example, holding a hormone level at
`0.0`), `ControlledDirect` estimates the controlled direct effect (VanderWeele,
2015).

```@example effects-walk
using CausalMediation, CausalTargeted, StableRNGs

df_nomoc, _ = simulate_continuous_mtp_mediation(200; rng = StableRNG(71))

spec_nat = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], effect = NaturalMediation())
spec_org = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], effect = OrganicMediation())
spec_cde = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], effect = ControlledDirect(Dict(:M => 0.0)))

res_nat = run_mediation(spec_nat, df_nomoc; deltas = [0.5], folds = 2, n_mc = 12,
    learners = SMALL_N_SL_LEARNERS, parallel = false, rng = StableRNG(72))
res_org = run_mediation(spec_org, df_nomoc; deltas = [0.5], folds = 2, n_mc = 12,
    learners = SMALL_N_SL_LEARNERS, parallel = false, rng = StableRNG(72))
res_cde = run_mediation(spec_cde, df_nomoc; deltas = [0.5], folds = 2, n_mc = 12,
    learners = SMALL_N_SL_LEARNERS, parallel = false, rng = StableRNG(72))

# Adding moc refuses NaturalMediation via assert_natural_admissible!
spec_bad = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W], moc = [:L], effect = NaturalMediation())
natural_refused = try
    assert_natural_admissible!(spec_bad)
    false
catch e
    e isa ArgumentError
end

(
    natural_te = round(res_nat.table.est[findfirst(==("TE"), string.(res_nat.table.estimand))]; digits = 3),
    organic_te = round(res_org.table.est[findfirst(==("TE"), string.(res_org.table.estimand))]; digits = 3),
    cde_est = round(res_cde.table.est[1]; digits = 3),
    natural_refused_with_moc = natural_refused,
)
```

## 8. Nested Monte Carlo stability audit

Under continuous shift policies, interventional mediation integrates over
mediator draws (`n_mc`). At small *n*, sweep `n_mc` with
`mediation_n_mc_sweep` and inspect `mediation_stability_summary` to confirm that
Monte Carlo error does not dominate the estimate (Díaz & Hejazi, 2020; Liu et
al., 2024).

```@example nmc-walk
using CausalMediation, CausalTargeted, StableRNGs

df_mc, _ = simulate_continuous_mtp_mediation(200; rng = StableRNG(81))
sweep = mediation_n_mc_sweep(
    df_mc, :A, :Y;
    covar = [:W],
    mediators = [:M],
    n_mc_values = [8, 16, 32],
    delta = 0.5,
    folds = 2,
    learners = SMALL_N_SL_LEARNERS,
    rng = StableRNG(82),
)
summary = mediation_stability_summary(sweep)
(n_rows = size(sweep, 1), sign_stable = summary.sign_stable, markdown = mediation_stability_markdown(sweep))
```

## 9. Target-trial mediation (`target_trial_mediation`)

`target_trial_mediation` constructs an interventional `MediationSpec` using
target-trial contrast terminology (Hernán & Robins, 2020; Vansteelandt & Daniel,
2017):

```@example trial-walk
using CausalMediation, CausalTargeted, StableRNGs

df_tt, _ = simulate_intermediate_confounding_mediation(200; rng = StableRNG(91))
spec_tt = target_trial_mediation(
    :A, :Y;
    mediators = [:M],
    covariates = [:W],
    moc = [:L],
    intervention_d0 = 0.0,
    intervention_d1 = 0.5,
)
res_tt = run_mediation(
    spec_tt, df_tt;
    deltas = [0.5],
    folds = 2,
    n_mc = 12,
    learners = SMALL_N_SL_LEARNERS,
    parallel = false,
    rng = StableRNG(92),
)
res_tt.table[:, [:estimand, :est, :se]]
```

## Estimators and nested Monte Carlo

| `estimator` | Role |
|-------------|------|
| `:plugin` | Nested-MC plug-in contrasts |
| `:onestep` | Plugin plus EIF correction (default except for `ControlledDirect`) |
| `:tmle` | Targeting step on the same nuisances |

`n_mc` controls nested mediator draws. At small *n*, sweep it with
`mediation_n_mc_sweep` and format the check with `mediation_stability_markdown`,
as in [§8](#8.-Nested-Monte-Carlo-stability-audit).

## Effect families

| Construct | Typical use |
|-----------|-------------|
| `InterventionalMediation()` | Default RI / randomised intermediate under `moc` |
| `NaturalMediation()` | Classical NDE/NIE when `moc` is empty |
| `OrganicMediation()` | Lok organic effects |
| `RecantingTwinMediation()` | Reserved compatibility type; estimation throws |
| `ControlledDirect(:M => …)` | Fix mediators at specified levels; defaults to `:plugin`, with unavailable SE and confidence limits |

See [Methods](methods.md) and [Naming](naming.md).

## Package ownership

CausalTargeted no longer exports legacy `run_crumble_*` mediation façades.
Use `using CausalMediation` and `run_mediation` directly in new code.
