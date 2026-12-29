"""
    CausalMediation

Cross-fitted mediation estimation for the CDCS stack: interventional (RI),
natural, organic, and controlled direct effects. `RecantingTwinMediation` is
reserved for compatibility and fails explicitly because path-specific
estimation is unsupported.

Depends on CausalDynamics for identification certificates and CausalTargeted
for Super Learner, `ShiftPolicy` / `DiscreteTreatmentPolicy`, fold helpers, and density ratios.

# Entry points

- `MediationSpec` / `run_mediation` — typed estimate
- `run_mediation_grid` — δ-grid `DataFrame` API
- `ClusterMediationSpec` / `run_cluster_mediation` — experimental static-cluster reference
- `plan_mediation` / `spec_from_identification` — ID bridge
- `decompose` — TE / NDE / NIE (or path) extraction

# Documentation

- Documenter site: <https://simonab.github.io/CausalMediation.jl/dev/>
- Design: `DESIGN.md` · Boundaries: `BOUNDARIES.md` · Naming: `NAMING.md`
"""
module CausalMediation

using DataFrames
using CausalDynamics
using CausalTargeted
using Graphs
using LinearAlgebra
using Logging
using Random
using StableRNGs
using Statistics
using StatsBase
using Distributions

include("effects.jl")
include("identify_bridge.jl")
include("nuisance.jl")
include("mediation_eif.jl")
include("eif_interventional.jl")
include("cluster_mediation.jl")
include("bayesian_cluster_mediation.jl")
include("mediation_fold_cache.jl")
include("estimators.jl")
include("eif_natural.jl")
include("eif_organic.jl")
include("eif_recanting.jl")
include("eif_controlled.jl")
include("mediation_grid.jl")
include("estimators_discrete_a.jl")
include("estimators_categorical_m.jl")
include("grid.jl")
include("sensitivity.jl")
include("diagnostics.jl")
include("synthetic.jl")
include("tmle3_mediation.jl")
include("ppl_mediation.jl")
include("target_trial.jl")
include("riesz.jl")

export MediationEffect
export InterventionalMediation, NaturalMediation, OrganicMediation
export RecantingTwinMediation, ControlledDirect
export MediationSpec, MediationResult
export ClusterMediationSpec, ClusterMediationResult, run_cluster_mediation
export BayesianClusterMediationFit, cluster_mediation_design_dimensions, cluster_mediation_priors
export fit_bayesian_cluster_mediation, bayesian_mediation_effects
export assumptions, assert_natural_admissible!, assert_moc_for_ri!
export assert_causal_mediator_paths!, MediationRelationKinds
export plan_mediation, spec_from_identification
export run_mediation, run_mediation_grid, run_mediation_scalar
export run_mediation_scalar_ppl, run_tmle3_nde
export decompose, decompose_mediation_eif, joint_decomposition
export eif_psi_interventional, mediator_density_ratio_vs_obs
export MediationFoldCache, build_mediation_fold_cache
export prepare_ppl_mediation_spec, conjugate_mediation_bootstrap
export mediation_n_mc_sweep, mediation_stability_summary, mediation_stability_markdown
export validate_mediation_sweep
export simulate_mediation, simulate_continuous_mtp_mediation
export simulate_intermediate_confounding_mediation
export simulate_recanting_twin_mediation
export simulate_categorical_a_mediation
export TargetTrialMediation, TrialShiftPolicy, target_trial_mediation
export fit_riesz_representer, riesz_available
export mediation_sensitivity

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    _df_pc, _ = simulate_mediation(30; rng = StableRNG(2026))
    @compile_workload begin
        run_mediation_scalar(
            _df_pc, :A, :Y;
            mediators = [:M], covar = [:W],
            folds = 2, n_mc = 4, estimator = :onestep, rng = StableRNG(1),
        )
    end
end

end
