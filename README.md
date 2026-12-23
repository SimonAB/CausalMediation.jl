# CausalMediation.jl

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21812342.svg)](https://doi.org/10.5281/zenodo.21812342)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://simonab.github.io/CausalMediation.jl/dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Part of the [Causal Dynamics of Complex Systems (CDCS)](https://simonab.github.io/cdcs/) Julia package ecosystem. An early draft of [*Causal Dynamics of Complex Systems*](https://simonab.github.io/causal-dynamics-book/) uses the packages as a pedagogical implementation.

CausalMediation decomposes a total causal effect into direct and indirect pathways, including under continuous exposure shifts and intermediate confounding. The estimators are Julia-native implementations of selected published methods. Identification uses [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl); nuisance models use [CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl). Method scope, worked examples, and the API live in the [documentation](https://simonab.github.io/CausalMediation.jl/dev/).

> On the Julia **General** registry (`Pkg.add("CausalMediation")`). Requires Julia **1.13+**.

## Installation

```julia
using Pkg
Pkg.add("CausalMediation")
```

Development tip of `main`:

```julia
Pkg.add([
    PackageSpec(url="https://github.com/SimonAB/CausalDynamics.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalTargeted.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalMediation.jl.git"),
])
```

API changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Quick start

```julia
using CausalMediation, CausalTargeted, StableRNGs

df, truth = simulate_continuous_mtp_mediation(200; rng = StableRNG(1))
spec = MediationSpec(:A, :Y; mediators = [:M], covariates = [:W])
res = run_mediation(spec, df; deltas = [1.0], folds = 2, n_mc = 16, parallel = false)
decompose(res)
```

Further walk-throughs are in [Getting started](https://simonab.github.io/CausalMediation.jl/dev/getting-started/).

## Documentation

- [Documenter site](https://simonab.github.io/CausalMediation.jl/dev/)
- [Getting started](https://simonab.github.io/CausalMediation.jl/dev/getting-started/)
- [Methods](https://simonab.github.io/CausalMediation.jl/dev/methods/)
- [Clustered mediation](https://simonab.github.io/CausalMediation.jl/dev/cluster-mediation/)
- [References](https://simonab.github.io/CausalMediation.jl/dev/references/)
- [CDCS book](https://simonab.github.io/causal-dynamics-book/)

## Acknowledgements

Developed in the [CDCS Julia package set](https://github.com/SimonAB/causal-dynamics-book/tree/main/packages). Maintainer: [Simon A. Babayan](https://orcid.org/0000-0002-4949-1117).

The estimands and estimators follow Díaz, Hejazi, Rudolph, Williams, Liu, Vansteelandt, Daniel, and collaborators, with targeted-learning foundations from van der Laan, Rose, and co-authors. Closest R companions are [`crumble`](https://cran.r-project.org/package=crumble), [`medoutcon`](https://cran.r-project.org/package=medoutcon), and [`lmtp`](https://cran.r-project.org/package=lmtp).

## Related literature

Selected papers implemented here are listed below. The full list is in [References](https://simonab.github.io/CausalMediation.jl/dev/references/).

- Vansteelandt & Daniel (2017). Interventional effects for mediation analysis with multiple mediators. *Epidemiology*. [doi:10.1097/EDE.0000000000000596](https://doi.org/10.1097/EDE.0000000000000596)
- Díaz & Hejazi (2020). Causal mediation analysis for stochastic interventions. *JRSS-B*. [doi:10.1111/rssb.12362](https://doi.org/10.1111/rssb.12362)
- Hejazi, Rudolph, van der Laan & Díaz (2023). Stochastic interventional (in)direct effects. *Biostatistics*. [doi:10.1093/biostatistics/kxac002](https://doi.org/10.1093/biostatistics/kxac002)
- Liu, Williams, Rudolph & Díaz (2024). General targeted machine learning for modern causal mediation analysis. [arXiv:2408.14620](https://arxiv.org/abs/2408.14620)
- Ham, Cheng & Li (2026). Semiparametric causal mediation analysis in cluster-randomized trials. [arXiv:2611.11903](https://doi.org/10.48550/arXiv.2611.11903)

## License

MIT License — see [LICENSE](LICENSE).

## Citation

See [CITATION.cff](CITATION.cff). For the experimental clustered route, also cite Ham, Cheng & Li (2026), [doi:10.48550/arXiv.2611.11903](https://doi.org/10.48550/arXiv.2611.11903). The [clustered mediation manual](https://simonab.github.io/CausalMediation.jl/dev/cluster-mediation/) records the scope of that implementation.

```bibtex
@software{Babayan2026_CausalMediation,
  author  = {Babayan, Simon A.},
  title   = {CausalMediation.jl},
  year    = {2026},
  doi     = {10.5281/zenodo.21812342},
  url     = {https://github.com/SimonAB/CausalMediation.jl}
}
```

Concept DOI (all versions): [10.5281/zenodo.21812341](https://doi.org/10.5281/zenodo.21812341).
