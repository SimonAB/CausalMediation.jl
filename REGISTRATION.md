## Registration status

Version **0.3.2** is prepared on `main` for General registration (compat with
`CausalDynamics 0.6` and `CausalTargeted 0.6`, plus `PrecompileTools` and
`MediationSPI.complement_indices` optimisations).

Version **0.3.1** is on [General](https://github.com/JuliaRegistries/General/blob/master/C/CausalMediation/Versions.toml) ([#178155](https://github.com/JuliaRegistries/General/pull/178155)). Version **0.3.0** is on General and identified by tag [`v0.3.0`](https://github.com/SimonAB/CausalMediation.jl/releases/tag/v0.3.0).

CausalMediation.jl is on the Julia **General** registry.

Install: `Pkg.add("CausalMediation")`. Requires Julia **1.12+**,
[CausalDynamics.jl](https://github.com/SimonAB/CausalDynamics.jl) **0.6.x**, and
[CausalTargeted.jl](https://github.com/SimonAB/CausalTargeted.jl) **0.6.x** for `0.3.2`.

| Version | Status |
|---------|--------|
| **0.3.2** | Prepared on `main` (pending General registration) |
| **0.3.1** | On General ([#178155](https://github.com/JuliaRegistries/General/pull/178155)) |
| **0.3.0** | On General, tagged `v0.3.0` |
| **0.2.0** | On General ([#175643](https://github.com/JuliaRegistries/General/pull/175643), merged 2026-11-10); TagBot tagged `v0.2.0` |
| **0.1.0** | On General ([#163653](https://github.com/JuliaRegistries/General/pull/163653), merged 2026-08-08); TagBot tagged `v0.1.0` |
| **0.1.1** | On General (tree `b873813`); TagBot `v0.1.1` — categorical-`A` interventional mediation |
| **0.1.2** | On General (tree `92f7d287bfc12127c6ad19d3fc5b4cdc0c900d73`) — missingness metadata on grids/scalar; nested-units BOUNDARIES; representation-bridge docs |

Tracking: [issue #1](https://github.com/SimonAB/CausalMediation.jl/issues/1).

## 0.1.2 registration

Registration is complete; the General registry contains version **0.1.2**.

Release **0.2.0** includes the controlled-direct-effect, static-arm EIF,
unsupported-estimator and IPCW contracts documented in [CHANGELOG.md](CHANGELOG.md).
It requires CausalDynamics 0.5 and CausalTargeted 0.4.

## Register 0.1.1 (done)

1. Drop `[sources]` from package `Project.toml` — done
2. Push `0.1.1` on `main` — done
3. `@JuliaRegistrator register` — done
4. TagBot `v0.1.1` — done

## Sequence (completed through 0.1.0)

1. CausalDynamics **0.4.0** on General — done
2. CausalTargeted **0.3.3** (CD 0.4) on General — done ([General#163657](https://github.com/JuliaRegistries/General/pull/163657))
3. Retrigger CM Registrator — done
4. New-package AutoMerge — **merged** ([#163653](https://github.com/JuliaRegistries/General/pull/163653))
5. TagBot `v0.1.0` — done
6. CausalTargeted **0.3.4** restored the CausalMediation weakdep — done ([#163904](https://github.com/JuliaRegistries/General/pull/163904))
7. CausalTargeted **0.3.10** on General — done ([#165016](https://github.com/JuliaRegistries/General/pull/165016); 0.3.7–0.3.9 skipped)

## Install

```julia
Pkg.add("CausalMediation")
```

Development tip of `main` (before a new version hits General):

```julia
Pkg.add([
    PackageSpec(url="https://github.com/SimonAB/CausalDynamics.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalTargeted.jl.git"),
    PackageSpec(url="https://github.com/SimonAB/CausalMediation.jl.git"),
])
```
