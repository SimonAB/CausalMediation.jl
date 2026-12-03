# Decompose an effect through a mediator

```@meta
CurrentModule = CausalMediation
```

Suppose supplemental feed might change body-mass gain partly by changing food
intake. This tutorial defines a direct and an indirect contrast, uses a causal
graph to decide what needs adjustment, and fits both contrasts in Julia using
synthetic data. The quantities below illustrate the method in arbitrary units.

## Define the three intervention means

Let ``A=0`` denote standard feed and ``A=1`` supplemental feed. The mediator
``M`` is food intake during follow-up, ``Y`` is subsequent body-mass gain and
``W`` is baseline condition. For each animal, set the feed used to evaluate the
outcome to ``a`` and draw intake at random from the population distribution
under feed ``b`` for animals with the same baseline condition.

| Mean | Feed for outcome | Population intake distribution |
|---|---|---|
| ``\mu_{00}`` | Standard | Standard feed |
| ``\mu_{10}`` | Supplemental | Standard feed |
| ``\mu_{11}`` | Supplemental | Supplemental feed |

The direct contrast moves from ``\mu_{00}`` to ``\mu_{10}``. The indirect
contrast moves from ``\mu_{10}`` to ``\mu_{11}``. Both refer to population
distributions of intake. The [methods guide](methods.md) gives the
observed-data formula. [Vansteelandt & Daniel (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5289540/)

## Identify the adjustment variables

In the proposed graph, baseline condition affects feed assignment, intake and
mass gain. Feed can affect mass gain both directly and through intake. All
required baseline confounding is assumed measured, with no exposure-induced
mediator–outcome confounder. A causal interpretation further requires
well-defined interventions, conditional exchangeability, and treatment and
mediator support for the contrasts. [Vansteelandt & Daniel (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5289540/)

```@example tutorial-mediation
using CausalDynamics, CausalMediation, CausalTargeted, Graphs, StableRNGs

W, A, M, Y = 1:4
g = DiGraph(4)
for (source, target) in ((W, A), (W, M), (W, Y), (A, M), (A, Y), (M, Y))
    add_edge!(g, source, target)
end
query = MediationQuery(:A, :Y, [:M]; effect_kind = :interventional)
id = identify(g, query; node_names = [:W, :A, :M, :Y])
@assert id.identifiable && id.adjustment == [:W] && isempty(id.moc)
(adjustment = id.adjustment, mediators = id.mediators, moc = id.moc)
```

```@example tutorial-mediation
using DAGMakie, CairoMakie # hide
fig, _, _ = dagplot(g; # hide
    layout = Point2f[(1.7, 2), (0, 0), (1.7, 0.65), (3.4, 0)], # hide
    labels = ["W", "A", "M", "Y"], label_position = :inner, # hide
    color_by = :adjustment, exposure = A, outcome = Y, adjustment = Set([W]), # hide
    figure_size = (490, 300), node_size = 30, arrow_size = 9, # hide
) # hide
fig # hide
```

The certificate names baseline condition as an adjustment variable and intake
as the mediator. Check whether the graph and measurements warrant those roles.
The [CausalDynamics adjustment exercise](https://simonab.github.io/CausalDynamics.jl/dev/tutorial-adjustment/#Explore-what-conditioning-changes)
shows what happens to a causal path when you condition on its mediator. For
designing comparisons between causal diagrams, see the
[DAGMakie side-by-side example](https://simonab.github.io/DAGMakie.jl/dev/tutorial-causal-diagrams/#Plot-both-graphs-at-the-same-coordinates).

## Fit the interventional contrasts

The simulator uses a linear mechanism in which supplemental feed raises mean
intake by ``0.5`` units. One additional unit of intake raises mean mass gain by
``0.6`` units, and supplemental feed contributes ``0.4`` units directly. The
known indirect contrast is ``0.5 \times 0.6 = 0.3`` and the total is ``0.7``.

Build a specification with two constant treatment arms. The synthetic treatment
values are converted to strings to use the factor-arm estimator. Request the
untruncated one-step route for this example with complete data and empty `moc`.

```@example tutorial-mediation
data, truth = simulate_mediation(200; rng = StableRNG(11))
data.A = string.(Int.(data.A))
levels = ["0", "1"]
spec = spec_from_identification(
    id;
    policy_d0 = discrete_static_policy("0"; levels),
    policy_d1 = discrete_static_policy("1"; levels),
)

result = run_mediation(
    spec, data;
    estimator = :onestep, learners = (:glm, :mean), folds = 2,
    weight_truncation = false, parallel = false, rng = StableRNG(12),
)
fitted = CausalMediation.decompose(result)
@assert all(isfinite, values(fitted))
@assert fitted.te ≈ fitted.nde + fitted.nie
(estimates = fitted, inference_status = result.diagnostics.inference_status)
```

## Interpret the result

Select a contrast to compare the fitted difference with the known difference
under the simulator. Sampling variation makes the two differ. The returned
`nde` and `nie` names denote interventional direct and indirect effects in
this example.

```@setup tutorial-mediation
contrast_rows = (
    ("Direct", "Supplemental feed replaces standard feed with the intake distribution kept at standard feed.", fitted.nde, truth.nde),
    ("Indirect", "The intake distribution changes from standard to supplemental feed with feed for the outcome set to supplemental.", fitted.nie, truth.nie),
    ("Total", "Feed and the intake distribution both change from standard to supplemental.", fitted.te, truth.te),
)
contrast_options = join(("""
<option data-comparison="$description" data-estimate="$(round(estimate; digits = 3))" data-known="$(round(known; digits = 3))">$name</option>
""" for (name, description, estimate, known) in contrast_rows))
contrast_widget = """
<div id="mediation-contrast-explorer">
  <label hidden>Contrast <select>$contrast_options</select></label>
  <p role="status" hidden></p>
  <noscript><p>The fitted contrasts are shown above. The known direct, indirect and total differences are 0.4, 0.3 and 0.7 units respectively.</p></noscript>
</div>
<script>
(() => {
  const widget = document.getElementById('mediation-contrast-explorer');
  const selector = widget.querySelector('select');
  const readout = widget.querySelector('[role="status"]');
  function render() {
    const choice = selector.selectedOptions[0].dataset;
    readout.textContent = choice.comparison + ' Fitted: ' + choice.estimate +
      ' units. Known: ' + choice.known + ' units.';
  }
  render();
  widget.querySelectorAll('[hidden]').forEach(element => { element.hidden = false; });
  selector.addEventListener('change', render);
})();
</script>
"""
```

```@example tutorial-mediation
Base.HTML(contrast_widget) # hide
```

For a real dataset, check `result.table` and `result.diagnostics.inference_status`
before interpreting uncertainty. An available interval is asymptotic. It cannot
account for failures of the causal assumptions or guarantee small-sample coverage.
For the supported inference conditions and status codes, see the
[estimation contract](api.md#Estimation). For a policy contrast where the question
concerns the whole effect and no decomposition is required, see the
[CausalTargeted policy tutorial](https://simonab.github.io/CausalTargeted.jl/dev/tutorial-policy/#Define-the-exposure-policies).
