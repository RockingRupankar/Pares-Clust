"""Strictly unsupervised dataset loading + separated post-hoc label loading."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nacc_nextgen.utils.io import get_project_root, load_dataset_config, load_global_config


@dataclass(frozen=True)
class UnsupervisedDatasetView:
    dataset_id: str
    representation: str
    eval_scope: str
    X: np.ndarray
    sample_indices: np.ndarray
    continuous_indices: list[int]
    categorical_groups: list[list[int]]
    feature_names: list[str]
    total_rows: int
    metadata: dict[str, Any]


def _resolve_processed_dir(dataset_id: str) -> Path:
    gcfg = load_global_config()
    root = get_project_root()
    p = (root / gcfg["project"]["data_root"] / dataset_id).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Processed dataset directory not found: {p}")
    return p


def _resolve_embeddings_dir() -> Path:
    gcfg = load_global_config()
    root = get_project_root()
    emb_rel = gcfg["project"].get("nextgen_embeddings_root", "data/embeddings")
    p = (root / emb_rel).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Embeddings directory not found: {p}")
    return p


def _select_indices(n_total: int, max_rows: int | None, seed: int, role: str = "subset") -> np.ndarray:
    """Select deterministic sample indices without accessing ground-truth labels."""
    if max_rows is None or max_rows >= n_total:
        return np.arange(n_total, dtype=np.int64)
    role_offsets = {"stage_a_dev": 11, "stage_b_val": 29, "subset": 42, "full": 0}
    rng = np.random.default_rng(seed + role_offsets.get(role, 99))
    # Disjoint partitioning across stage_a_dev and stage_b_val when feasible (N >= 20000)
    if role in {"stage_a_dev", "stage_b_val"} and n_total >= 2 * max_rows:
        perm = rng.permutation(n_total) if role == "stage_a_dev" else np.random.default_rng(seed + 11).permutation(n_total)
        if role == "stage_a_dev":
            idx = np.sort(perm[:max_rows])
        else:
            idx = np.sort(perm[max_rows : 2 * max_rows])
        return idx.astype(np.int64)
    idx = np.sort(rng.choice(n_total, size=max_rows, replace=False))
    return idx.astype(np.int64)


def load_unsupervised_dataset(
    dataset_id: str,
    representation: str | None = None,
    role: str = "subset",
    max_rows: int | None = None,
    seed: int = 42,
) -> UnsupervisedDatasetView:
    """Load feature matrix X strictly WITHOUT touching ground-truth labels y.npy / y_attack.npy."""
    dcfg = load_dataset_config(dataset_id)
    rep = representation or dcfg.get("primary_representation", "X")
    pdir = _resolve_processed_dir(dataset_id)

    with open(pdir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    if rep in {"X", "X_pca50", "X_standard", "X_raw_pca128", "X_raw_scaled", "X_emb512"}:
        fpath = pdir / f"{rep}.npy"
    elif rep == "X_dinov2_384":
        fpath = _resolve_embeddings_dir() / "cifar10_dinov2_vits14_384.npy"
    elif rep == "X_dinov2_l2":
        fpath = _resolve_embeddings_dir() / "cifar10_dinov2_l2_384.npy"
    elif rep == "X_dinov2_pca64":
        fpath = _resolve_embeddings_dir() / "cifar10_dinov2_l2_pca64.npy"
    else:
        raise ValueError(f"Unsupported representation {rep!r} for dataset {dataset_id!r}")

    if not fpath.exists():
        raise FileNotFoundError(f"Representation file missing: {fpath}")

    arr_mmap = np.load(fpath, mmap_mode="r")
    n_total, d_rep = arr_mmap.shape

    if max_rows is None:
        if role == "stage_a_dev":
            max_rows = int(dcfg.get("dev_limit", n_total))
        elif role == "stage_b_val":
            max_rows = int(dcfg.get("val_limit", n_total))
        elif role == "subset":
            max_rows = int(dcfg.get("subset_limit", n_total))
        elif role == "full":
            max_rows = n_total

    idx = _select_indices(n_total, max_rows, seed=seed, role=role)
    X = np.asarray(arr_mmap[idx], dtype=np.float32)

    if role == "full" and len(idx) == n_total:
        eval_scope = str(dcfg.get("eval_scope_full", f"full_{n_total}"))
    elif len(idx) == n_total:
        eval_scope = f"full_{n_total}"
    else:
        eval_scope = f"{role}_{len(idx)}"

    if rep == "X":
        cont_idx = [int(i) for i in meta.get("continuous_indices", list(range(d_rep)))]
        cat_grps = [[int(c) for c in grp] for grp in meta.get("categorical_groups", [])]
        fnames = [str(n) for n in meta.get("feature_names", [f"f_{i}" for i in range(d_rep)])]
    else:
        cont_idx = list(range(d_rep))
        cat_grps = []
        fnames = [f"{rep}_{i}" for i in range(d_rep)]

    return UnsupervisedDatasetView(
        dataset_id=dataset_id,
        representation=rep,
        eval_scope=eval_scope,
        X=X,
        sample_indices=idx,
        continuous_indices=cont_idx,
        categorical_groups=cat_grps,
        feature_names=fnames,
        total_rows=int(n_total),
        metadata=meta,
    )


def load_ground_truth_labels(
    dataset_id: str,
    sample_indices: np.ndarray | None = None,
    secondary: bool = False,
) -> np.ndarray:
    """Strictly post-hoc external evaluation loader. Never call before clustering finishes."""
    pdir = _resolve_processed_dir(dataset_id)
    fname = "y_attack.npy" if secondary else "y.npy"
    fpath = pdir / fname
    if not fpath.exists():
        raise FileNotFoundError(f"Label file {fpath} does not exist for {dataset_id}")
    y_mm = np.load(fpath, mmap_mode="r")
    if sample_indices is None:
        return np.asarray(y_mm, dtype=np.int64)
    return np.asarray(y_mm[sample_indices], dtype=np.int64)
