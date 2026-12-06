"""PARES-CLUST public package facade.

Exposes the standalone Perturbation-Aware, Reliability-Guided, Dependency-Safe
Adaptive Ensemble Clustering algorithm (`fit_pares_clust`, `FittedPARESModel`),
its 5 architectural sub-modules (`DeGSA-FS`, `SR-K`, `PF-Views`, `SR-ABGC`,
`Stage-B Router`), bundled 5-dataset loaders, and evaluation helpers.
"""

from __future__ import annotations

from nacc_nextgen.algorithm.k_estimator import KSelectionResult, estimate_stable_k
from nacc_nextgen.algorithm.pares_clust import (
    FittedPARESModel,
    PARESObjectiveEvaluator,
    fit_pares_clust,
)
from nacc_nextgen.algorithm.router import RoutingDecision, route_single_vs_ensemble_stage_b
from nacc_nextgen.algorithm.views import ViewEnsembleOutput, generate_domain_safe_views
from nacc_nextgen.consensus.sr_abgc import SRABGCModel, run_sr_abgc
from nacc_nextgen.data.loader import (
    UnsupervisedDatasetView,
    load_ground_truth_labels,
    load_unsupervised_dataset,
)
from nacc_nextgen.evaluation.metrics import compute_external_metrics, compute_internal_metrics
from nacc_nextgen.feature_analysis.dependency_groups import (
    DependencyGroupProfile,
    build_dependency_groups,
    compute_mixed_feature_gates,
    decode_group_mask,
)
from nacc_nextgen.reliability.profiler import (
    SampleReliabilityProfile,
    build_perturbation_fingerprint,
    compute_sample_reliability,
)
from nacc_nextgen.utils.io import get_project_root, load_dataset_config, load_global_config

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FittedPARESModel",
    "PARESObjectiveEvaluator",
    "fit_pares_clust",
    "DependencyGroupProfile",
    "build_dependency_groups",
    "compute_mixed_feature_gates",
    "decode_group_mask",
    "KSelectionResult",
    "estimate_stable_k",
    "ViewEnsembleOutput",
    "generate_domain_safe_views",
    "SampleReliabilityProfile",
    "compute_sample_reliability",
    "build_perturbation_fingerprint",
    "SRABGCModel",
    "run_sr_abgc",
    "RoutingDecision",
    "route_single_vs_ensemble_stage_b",
    "UnsupervisedDatasetView",
    "load_unsupervised_dataset",
    "load_ground_truth_labels",
    "compute_internal_metrics",
    "compute_external_metrics",
    "get_project_root",
    "load_global_config",
    "load_dataset_config",
]
