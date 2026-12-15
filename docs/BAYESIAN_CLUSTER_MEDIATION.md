# Bayesian Clustered Stochastic Mediation Contract

This document records the mathematical and software contract for
`fit_bayesian_cluster_mediation` and `bayesian_mediation_effects` in
`CausalMediation.jl` (Milestone 3 of `plans/cluster-effects-bayesian-inference.md`).

## 1. Relationship to `run_cluster_mediation` and `MediationSpec`

- Reuses `ClusterMediationSpec` (same columns, `weighting`, and `π` metadata).
- Remains completely separate from the frequentist `run_cluster_mediation`
  canonical-score route and does not modify `MediationSpec` or its `moc`
  sampler.
- Records causal identification assumptions (cluster randomisation, no
  cross-cluster interference, consistency, measured confounder control,
  positivity) as `:user_assumed`.

## 2. Factorised hierarchical Gaussian model

For cluster $k = 1, \dots, K$ of size $N_k$ and member $j \in \{1, \dots, N_k\}$,
let $B_{kj} = [N_k,\; C_{kj},\; \bar{C}_k]$ denote baseline features (size,
member covariates, cluster-mean covariates), and let $\bar{Z}_{k,-j}$ and
$\bar{M}_{k,-j}$ denote leave-one-out peer averages (defined as $0$ for
singleton clusters $N_k = 1$).

Three separate one-level random-intercept Gaussian mechanisms are fitted via
`CausalTargeted`'s structured variational engine
$q(\beta, b)\,q(\sigma_\varepsilon^{-2})\,q(\sigma_b^{-2})$:

1. **Post-treatment confounder** $p(Z \mid A, C, N)$:
   $$Z_{kj} = [1,\; A_k,\; B_{kj}] \beta_Z + b_{Z,k} + \varepsilon_{Z,kj}, \qquad b_{Z,k} \sim \mathcal{N}(0, \sigma_{b,Z}^2), \quad \varepsilon_{Z,kj} \sim \mathcal{N}(0, \sigma_{\varepsilon,Z}^2).$$
2. **Mediator** $p(M \mid A, Z, C, N)$:
   $$M_{kj} = [1,\; A_k,\; B_{kj},\; Z_{kj},\; \bar{Z}_{k,-j}] \beta_M + b_{M,k} + \varepsilon_{M,kj}, \qquad b_{M,k} \sim \mathcal{N}(0, \sigma_{b,M}^2), \quad \varepsilon_{M,kj} \sim \mathcal{N}(0, \sigma_{\varepsilon,M}^2).$$
3. **Outcome** $p(Y \mid A, Z, M, C, N)$:
   $$Y_{kj} = \bigl[\phi_d(x_{kj}),\; A_k \phi_d(x_{kj})\bigr] \beta_Y + b_{Y,k} + \varepsilon_{Y,kj}, \qquad x_{kj} = [B_{kj},\; Z_{kj},\; \bar{Z}_{k,-j},\; M_{kj},\; \bar{M}_{k,-j}],$$
   where $\phi_d$ is the degree-$d$ polynomial basis (`outcome_degree = 1`
   linear or `outcome_degree = 2` quadratic, matching `_cluster_polynomial`).
   The treatment-interacted block $A_k \phi_d(x_{kj})$ allows arm-specific
   interactions (including $A_k Z_{kj} M_{kj}$, so `te` and `stochastic_total`
   can differ) and supports explicit prior shrinkage on treatment interactions.

Residual innovations and cluster random intercepts are independent across the
three mechanisms conditional on their declared parents. Explicit
`ClusterGaussianPrior` objects must be supplied for `:confounder`, `:mediator`,
and `:outcome`; no outcome-dependent prior scaling is performed.

## 3. Exact Gaussian integration per posterior draw

For each joint posterior draw $\theta^{(s)} = (\beta_Z, \sigma_{\varepsilon,Z}^2, \sigma_{b,Z}^2, \beta_M, \sigma_{\varepsilon,M}^2, \sigma_{b,M}^2, \beta_Y)$
and each target cluster $k$ of size $N$:

- Confounder law under arm $a \in \{0, 1\}$:
  $\mu_Z(a) = X_Z(a)\beta_Z$, $\Sigma_Z = \sigma_{\varepsilon,Z}^2 I_N + \sigma_{b,Z}^2 J_N$.
- Conditional mediator operator $G_M$: $G_M = \gamma_{\text{own}} I_N$ for $N = 1$,
  and $G_M = \gamma_{\text{own}} I_N + \frac{\gamma_{\text{peer}}}{N - 1}(J_N - I_N)$
  for $N > 1$.
- Marginal mediator law integrating out $Z_k$:
  $$\mu_M(a) = \alpha_M(a) + G_M \mu_Z(a), \qquad \Sigma_{ZM} = \Sigma_Z G_M^\top, \qquad \Sigma_M = \Sigma_{M|Z} + G_M \Sigma_Z G_M^\top.$$
- Integrating over $b_{Y,k} \sim \mathcal{N}(0, \sigma_{b,Y}^2)$ ($\mathbb{E}[b_{Y,k}] = 0$)
  and over $(Z_k, M_k)$ analytically via exact quadratic Gaussian moments yields:
  - $\theta(a, a')$: outcome arm $a$, confounder $(\mu_Z(a), \Sigma_Z)$, independent mediator $(\mu_M(a'), \Sigma_M)$ with $\Sigma_{ZM} = 0$.
  - $\tau$: outcome arm $1$, confounder $(\mu_Z(1), \Sigma_Z)$, independent own mediator from arm $1$ and peer mediators from arm $0$ (with zero own–peer covariance).
  - $\mu_{\text{nat}}(a)$: outcome arm $a$, natural joint law $(\mu_Z(a), \Sigma_Z, \mu_M(a), \Sigma_M, \Sigma_{ZM})$.

Target averaging over clusters uses either `:cluster` weighting
($\frac{1}{K}\sum_k \frac{1}{N_k}\sum_{j=1}^{N_k} \cdot$) or `:individual`
weighting ($\frac{1}{N}\sum_k \sum_{j=1}^{N_k} \cdot$).

## 4. Draw-by-draw decomposition and failure contract

For every draw $s$:

- `ide` $= \theta(1, 0) - \theta(0, 0)$
- `iie` $= \theta(1, 1) - \theta(1, 0)$
- `stochastic_total` $= \theta(1, 1) - \theta(0, 0) = \text{ide} + \text{iie}$
- `iime` $= \tau - \theta(1, 0)$
- `isme` $= \theta(1, 1) - \tau$, with `iime + isme` $= \text{iie}$
- `te` $= \mu_{\text{nat}}(1) - \mu_{\text{nat}}(0)$

If any of the three mechanism fits fails to converge (`status !== :converged`),
`bayesian_mediation_effects` withholds credible intervals and joint covariance
(`NaN` / `intervals_available = false`).

## 5. Attribution

Causal targets follow Ham, Cheng & Li (2026), *Semiparametric causal mediation
analysis in cluster-randomized trials with post-treatment confounding*,
[arXiv:2611.11903](https://arxiv.org/abs/2611.11903). Structured Gaussian VI
follows Nolan, Menictas & Wand (2020), *JMLR* 21(18).

## 6. Calibration and nonlinear-limit evidence

Reproducible Monte Carlo calibration via
[`scripts/stress_harness/run_bayesian_calibration_suite.jl`](../../../scripts/stress_harness/run_bayesian_calibration_suite.jl)
(`n_reps = 20`, `n_draws = 4000`, `seed = 20261215`, $K = 40$ clusters with
$N_k \in \{4, 5, 6\}$, `weighting = :cluster`, `correction = :none`, explicit
`ClusterGaussianPrior` with `covariance = 10I`, `residual_shape = 2.0`,
`residual_scale = 0.5`, `cluster_shape = 2.0`, `cluster_scale = 0.25`):

```bash
julia --project=. --threads=auto scripts/stress_harness/run_bayesian_calibration_suite.jl
```

| Scenario (all $K = 40$, $100\%$ VI convergence) | Effect | Bias | RMSE | 95% Cov | Mean width |
| --- | --- | ---: | ---: | ---: | ---: |
| M1: Well-specified linear Gaussian (`outcome_degree = 1`) | `ide` | $-0.0086$ | $0.2367$ | $95.0\%$ ($20/20$) | $1.0625$ |
| M1: Well-specified linear Gaussian (`outcome_degree = 1`) | `iie` | $+0.0543$ | $0.3199$ | $90.0\%$ ($20/20$) | $1.1084$ |
| M1: Well-specified linear Gaussian (`outcome_degree = 1`) | `iime` | $+0.0013$ | $0.1534$ | $95.0\%$ ($20/20$) | $0.5423$ |
| M1: Well-specified linear Gaussian (`outcome_degree = 1`) | `isme` | $+0.0530$ | $0.2035$ | $95.0\%$ ($20/20$) | $0.8133$ |
| M1: Well-specified linear Gaussian (`outcome_degree = 1`) | `stochastic_total` / `te` | $+0.0457$ | $0.2032$ | $100.0\%$ ($20/20$) | $0.8442$ |
| M2: Misspecified quadratic $M$ in $Y$ (working `outcome_degree = 1`) | `ide` | $-0.8961$ | $0.9776$ | $35.0\%$ ($20/20$) | $1.5852$ |
| M2: Misspecified quadratic $M$ in $Y$ (working `outcome_degree = 1`) | `iie` | $+0.7947$ | $1.0197$ | $65.0\%$ ($20/20$) | $2.0486$ |
| M2: Misspecified quadratic $M$ in $Y$ (working `outcome_degree = 1`) | `iime` | $+0.7389$ | $0.8893$ | $45.0\%$ ($20/20$) | $1.3907$ |
| M2: Misspecified quadratic $M$ in $Y$ (working `outcome_degree = 1`) | `isme` | $+0.0557$ | $0.2280$ | $100.0\%$ ($20/20$) | $1.1362$ |
| M2: Misspecified quadratic $M$ in $Y$ (working `outcome_degree = 1`) | `stochastic_total` / `te` | $-0.1015$ | $0.3258$ | $90.0\%$ ($20/20$) | $1.4399$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `ide` | $+0.3475$ | $0.7083$ | $100.0\%$ ($20/20$) | $3.2730$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `iie` | $-0.2444$ | $0.6160$ | $100.0\%$ ($20/20$) | $3.0927$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `iime` | $-0.1532$ | $0.4211$ | $95.0\%$ ($20/20$) | $1.7668$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `isme` | $-0.0912$ | $0.4064$ | $95.0\%$ ($20/20$) | $2.0705$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `stochastic_total` | $+0.1031$ | $0.3636$ | $100.0\%$ ($20/20$) | $1.5696$ |
| M3: Quadratic $M$ in $Y$ with matching basis (`outcome_degree = 2`) | `te` | $+0.0954$ | $0.3497$ | $100.0\%$ ($20/20$) | $1.5008$ |

### Failure-regime guidance

- **Quadratic mediator–outcome misspecification breaks path decomposition:**
  In M2, omitting $0.45 M_{kj}^2 + 0.35 A_k M_{kj}^2 + 0.20 M_{kj}\bar M_{k,-j}$
  from the working `outcome_degree = 1` model leaves total-effect coverage at
  $90.0\%$ (`bias = -0.1015`), yet severely misallocates direct vs indirect
  effects (`ide` bias $-0.8961$, coverage $35.0\%$; `iie` bias $+0.7947$,
  coverage $65.0\%$; `iime` bias $+0.7389$, coverage $45.0\%$). Because
  $\mathbb{E}[M_{kj}^2] = \mu_{M,kj}^2 + \operatorname{Var}(M_{kj})$, total-effect
  calibration alone does not protect direct/indirect path inference.
- **High-dimensional variance–shrinkage trade-off in `outcome_degree = 2`:**
  Switching to `outcome_degree = 2` (M3) restores $95\%$–$100\%$ empirical
  coverage across all six effects, but expands the outcome design to $p_y = 72$
  parameters at $K = 40$ ($N \approx 200$). With diffuse `10I` priors, interval
  widths roughly double to triple ($3.2730$ for `ide`, $3.0927$ for `iie`) and
  regularisation bias persists ($+0.3475$ for `ide`, $-0.2444$ for `iie`); use
  explicit shrinkage priors on the treatment-interaction block when $K$ is modest.
- **Residual parametric limits:** Both `outcome_degree = 1` and `2` assume
  additive homoskedastic Gaussian errors in $Z$, $M$, and $Y$ and at most
  quadratic polynomial structure in $Y$; higher-order mediator nonlinearities
  or heteroskedastic post-treatment confounding are outside the model contract.
