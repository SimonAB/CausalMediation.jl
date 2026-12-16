# References

Bibliographic keys match the CDCS book file `references.bib` where possible, so
chapters and package docs stay aligned. Prefer DOIs when citing externally.

## Mediation (natural, interventional, stochastic)

- Robins, J. M., & Greenland, S. (1992). Identifiability and exchangeability for direct and indirect effects. *Epidemiology*, *3*(2), 143–155. — key `robins1992estimation`

- Pearl, J. (2001). Direct and indirect effects. In *UAI*. — key `pearl2001direct`

- VanderWeele, T. J., Vansteelandt, S., & Robins, J. M. (2014). Effect decomposition in the presence of an exposure-induced mediator-outcome confounder. *Epidemiology*, *25*(2), 300–306. [doi:10.1097/EDE.0000000000000034](https://doi.org/10.1097/EDE.0000000000000034) — key `vanderweele2014effect`

- VanderWeele, T. J. (2015). *Explanation in Causal Inference: Methods for Mediation and Interaction*. Oxford University Press. — key `vanderweele2015explanation`

- Vansteelandt, S., & Daniel, R. M. (2017). Interventional effects for mediation analysis with multiple mediators. *Epidemiology*, *28*(2), 258–265. [doi:10.1097/EDE.0000000000000596](https://doi.org/10.1097/EDE.0000000000000596) — key `vansteelandt2017interventional`

- Díaz, I., & Hejazi, N. S. (2020). Causal mediation analysis for stochastic interventions. *Journal of the Royal Statistical Society: Series B*, *82*(3), 661–683. [doi:10.1111/rssb.12362](https://doi.org/10.1111/rssb.12362) — key `diaz2020mediation`

- Hejazi, N. S., Rudolph, K. E., van der Laan, M. J., & Díaz, I. (2023). Nonparametric causal mediation analysis for stochastic interventional (in)direct effects. *Biostatistics*, *24*(3), 686–707. [doi:10.1093/biostatistics/kxac002](https://doi.org/10.1093/biostatistics/kxac002) — key `hejazi2023stochastic`

- Liu, R., Williams, N. T., Rudolph, K. E., & Díaz, I. (2024). General targeted machine learning for modern causal mediation analysis. arXiv:2408.14620. [doi:10.48550/arXiv.2408.14620](https://doi.org/10.48550/arXiv.2408.14620) — key `liu2024mediation`

- Liu, R., Williams, N. T., Rudolph, K. E., & Díaz, I. (2026). crumble: A comprehensive framework for modern causal mediation analysis with intermediate confounding. arXiv:2604.09902. [doi:10.48550/arXiv.2604.09902](https://doi.org/10.48550/arXiv.2604.09902) — key `liu2026crumble`

- Ham, D., Cheng, C., & Li, F. (2026). *Semiparametric causal mediation analysis in cluster-randomized trials with post-treatment confounding*. arXiv:2611.11903v1 (9 November 2026). [Paper](https://arxiv.org/abs/2611.11903); [doi:10.48550/arXiv.2611.11903](https://doi.org/10.48550/arXiv.2611.11903). Targets: equations (1)--(4); canonical scores: Theorem 2, equations (5)--(7); weighted intercept fluctuation: Appendix I.2. Preprint; key `ham2026cluster`.

- Díaz, I., Hejazi, N. S., Rudolph, K. E., & van der Laan, M. J. (2021). [Nonparametric efficient causal mediation with intermediate confounders](https://doi.org/10.1093/biomet/asaa085). *Biometrika*, 108, 627–641. See the [2024 correction](https://academic.oup.com/biomet/article/111/2/723/7641554).

- Petersen, M. L., Porter, K. E., Gruber, S., Wang, Y., & van der Laan, M. J. (2012). Diagnosing and responding to violations in the positivity assumption. *Statistical Methods in Medical Research*, *21*(1), 31–54. [doi:10.1177/0962280210386207](https://doi.org/10.1177/0962280210386207) — key `petersen2012positivity`

- Imai, K., Keele, L., & Yamamoto, T. (2010). [Identification, inference and sensitivity analysis for causal mediation effects](https://doi.org/10.1214/10-STS321). *Statistical Science*, 25, 51–71. Key `imai2010identification`.

## Organic effects and recanting twins

- Lok, J. J. (2015). Organic direct and indirect effects with multiple mediators. *Statistics in Medicine* (and related Lok papers). — cite via book bibliography when key is present

- Vo, T. T., & Díaz, I. (and related Vo–Díaz work on recanting twins / path-specific effects). — see CDCS `references.bib` for the keyed entry used in the book

## Modified treatment policies (shared with CausalTargeted)

- Díaz Muñoz, I., & van der Laan, M. J. (2012). Population intervention causal effects based on stochastic interventions. *Biometrics*, *68*(2), 541–549. [doi:10.1111/j.1541-0420.2011.01685.x](https://doi.org/10.1111/j.1541-0420.2011.01685.x) — key `diaz2012stochastic`

- Díaz, I., Williams, N., Hoffman, K. L., & Schenck, E. J. (2023). Nonparametric causal effects based on longitudinal modified treatment policies. *Journal of the American Statistical Association*, *118*(542), 846–857. [doi:10.1080/01621459.2021.1955691](https://doi.org/10.1080/01621459.2021.1955691) — key `diaz2023lmtp`

## Targeted learning and Super Learner

- van der Laan, M. J., & Rubin, D. (2006). Targeted maximum likelihood learning. *The International Journal of Biostatistics*, *2*(1). — key `vanderlaan2006targeted`

- van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007). Super learner. *Statistical Applications in Genetics and Molecular Biology*, *6*(1). — key `vanderlaan2007super`

- van der Laan, M. J., & Rose, S. (2011). *Targeted Learning*. Springer. — key `vanderlaan2011targeted`

- Zheng, W., & van der Laan, M. J. (2011). Cross-validated targeted minimum-loss-based estimation. In van der Laan & Rose (2011). — key `zheng2011crossfitting`

## Identification and target trials (upstream)

- Pearl, J. (2009). *Causality* (2nd ed.). Cambridge University Press. — key `pearl2009causality`

- Hernán, M. A., & Robins, J. M. (2020). *Causal Inference: What If*. Chapman & Hall/CRC. — key `hernan2020causal`

## Related software

- R packages [`crumble`](https://cran.r-project.org/package=crumble), [`medoutcon`](https://cran.r-project.org/package=medoutcon), [`medRCT`](https://cran.r-project.org/package=medRCT), [`lmtp`](https://cran.r-project.org/package=lmtp)

- Python: [Ananke](https://github.com/UH-CAnD3/ananke)

- Julia stack: [CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl), [CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl), [DAGMakie.jl](https://github.com/SimonAB/DAGMakie.jl)
