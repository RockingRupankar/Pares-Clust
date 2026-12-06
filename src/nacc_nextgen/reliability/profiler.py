"""Module 5 (Reliability Profiler): Sample Core/Border/Uncertain tiers & perturbation fingerprints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sklearn.metrics import adjusted_rand_score

from baselines.consensus.methods import align_partition


@dataclass
class SampleReliabilityProfile:
    sample_scores: np.ndarray
    tier_labels: np.ndarray   # 2=Core, 1=Border, 0=Uncertain
    core_fraction: float
    border_fraction: float
    uncertain_fraction: float
    aligned_partitions: list[np.ndarray]


def compute_sample_reliability(
    partitions: Sequence[np.ndarray],
    view_weights: np.ndarray,
    ref_index: int | None = None,
    core_threshold: float = 0.80,
    border_threshold: float = 0.50,
) -> SampleReliabilityProfile:
    """Compute sample-level weighted support score s_i in [0, 1] and Core/Border/Uncertain breakdown."""
    m = len(partitions)
    n = len(partitions[0])
    if m == 1:
        ones = np.ones(n, dtype=np.float32)
        return SampleReliabilityProfile(ones, np.full(n, 2, dtype=np.int8), 1.0, 0.0, 0.0, [partitions[0]])

    w = np.asarray(view_weights, dtype=np.float64)
    w = w / max(1e-8, float(np.sum(w)))
    ref_idx = int(np.argmax(w)) if ref_index is None else ref_index
    ref = partitions[ref_idx]

    aligned = [align_partition(ref, p) for p in partitions]
    all_c = np.unique(np.concatenate([p[p >= 0] for p in aligned]))
    if len(all_c) == 0:
        ones = np.ones(n, dtype=np.float32)
        return SampleReliabilityProfile(ones, np.full(n, 2, dtype=np.int8), 1.0, 0.0, 0.0, aligned)

    c_map = {int(c): i for i, c in enumerate(all_c)}
    sup = np.zeros((n, len(all_c)), dtype=np.float64)
    for vi, p in enumerate(aligned):
        valid = p >= 0
        if valid.any():
            rows = np.where(valid)[0]
            cols = np.array([c_map[int(v)] for v in p[valid]], dtype=np.int64)
            sup[rows, cols] += w[vi]

    s_scores = np.max(sup, axis=1).astype(np.float32)
    tiers = np.zeros(n, dtype=np.int8)
    tiers[s_scores >= border_threshold] = 1
    tiers[s_scores >= core_threshold] = 2

    return SampleReliabilityProfile(
        sample_scores=s_scores,
        tier_labels=tiers,
        core_fraction=float(np.mean(tiers == 2)),
        border_fraction=float(np.mean(tiers == 1)),
        uncertain_fraction=float(np.mean(tiers == 0)),
        aligned_partitions=aligned,
    )


def build_perturbation_fingerprint(
    clean_labels: np.ndarray,
    perturbed_results: Mapping[str, Sequence[tuple[np.ndarray, np.ndarray]]],
) -> dict[str, dict]:
    """Compute per-cluster retention fingerprint across known + unseen perturbation conditions.

    perturbed_results maps condition_name -> list of (row_indices_into_clean, pred_labels) across seeds.
    """
    clusters = sorted(int(c) for c in np.unique(clean_labels) if c >= 0)
    fp: dict[str, dict] = {}
    for c in clusters:
        c_mask_clean = clean_labels == c
        cond_ret = {}
        for cond, trials in perturbed_results.items():
            scores = []
            for row_idx, plbl in trials:
                ref_sub = clean_labels[row_idx]
                c_ref = ref_sub == c
                if not c_ref.any():
                    continue
                # Best Jaccard overlap between cluster c in clean partition and any cluster in perturbed partition
                best_j = 0.0
                for pc in np.unique(plbl[plbl >= 0]):
                    c_p = plbl == pc
                    inter = float(np.logical_and(c_ref, c_p).sum())
                    union = float(np.logical_or(c_ref, c_p).sum())
                    if union > 0 and (inter / union) > best_j:
                        best_j = inter / union
                scores.append(best_j)
            cond_ret[cond] = float(np.mean(scores)) if scores else 0.0
        vals = list(cond_ret.values())
        mean_ret = float(np.mean(vals)) if vals else 0.0
        worst_ret = float(np.min(vals)) if vals else 0.0
        if worst_ret >= 0.80:
            cls_tag = "Globally_Reliable"
        elif mean_ret >= 0.60:
            cls_tag = "Conditionally_Reliable"
        else:
            cls_tag = "Perturbation_Sensitive"
        fp[str(c)] = {
            "conditions": cond_ret,
            "mean_retention": mean_ret,
            "worst_case_retention": worst_ret,
            "reliability_class": cls_tag,
        }
    return fp
