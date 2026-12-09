"""End-to-end 60-dataset external clustering benchmark (47 real cohorts + 13 synthetic).

Executes all 7 NACC competition algorithms plus 5 conventional workspace baselines
under both `fixed_k` (n_clusters=k_true) and `unknown_k` (label-free K selection)
with strict zero-label-leakage, dynamic hardware telemetry worker sizing,
single-threaded BLAS pinning, incremental checkpointing, and failure logging.
"""

from __future__ import annotations

import os
import sys

# Pin single-threaded BLAS before importing numpy/scipy/sklearn/torch
for _env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import argparse
import gc
import json
import subprocess
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans, MiniBatchKMeans, SpectralClustering
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, normalize

ROOT = Path(__file__).resolve().parents[1]
COMP_SRC = ROOT / "NACC-ALGORITHM-COMPETITION" / "src"
for _p in (str(ROOT), str(COMP_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from competition.methods import PRIMARY_ALGORITHMS, PRIMARY_METHOD_ORDER  # noqa: E402
from competition.utils.io import ensure_external_repo_paths  # noqa: E402
from data.loader import get_manifest, list_datasets, load_dataset  # noqa: E402

ensure_external_repo_paths()
torch.set_num_threads(1)

BASELINE_METHODS = ["KMEANS_PP", "GMM_DIAG", "WARD", "SPECTRAL_RBF", "HDBSCAN"]
ALL_METHODS = list(PRIMARY_METHOD_ORDER) + BASELINE_METHODS

DEFAULT_SEEDS_STANDARD = [42, 43, 44]
DEFAULT_SEEDS_LARGE = [42, 43]
LARGE_N_THRESHOLD = 50000
HVG_CAP = 2000


def collect_hardware_telemetry() -> dict[str, Any]:
    """Capture live CPU, RAM, and thermal telemetry for worker budgeting."""
    vm = psutil.virtual_memory()
    phys_cores = psutil.cpu_count(logical=False) or 4
    log_cores = psutil.cpu_count(logical=True) or phys_cores
    cpu_pct = float(psutil.cpu_percent(interval=0.4))
    avail_gb = float(vm.available / (1024.0 ** 3))
    total_gb = float(vm.total / (1024.0 ** 3))

    cpu_temp_status = "unavailable"
    cpu_temp_val = None
    try:
        if hasattr(psutil, "sensors_temperatures"):
            t = psutil.sensors_temperatures()
            if t:
                cpu_temp_status = "psutil"
                cpu_temp_val = {k: [float(x.current) for x in v] for k, v in t.items()}
    except Exception as exc:
        cpu_temp_status = f"unavailable ({type(exc).__name__})"

    if cpu_temp_val is None:
        try:
            res = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance -Namespace root/wmi -ClassName MSAcpi_ThermalZoneTemperature | Select-Object -ExpandProperty CurrentTemperature",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if res.returncode == 0 and res.stdout.strip():
                vals = [(float(line.strip()) / 10.0) - 273.15 for line in res.stdout.splitlines() if line.strip()]
                cpu_temp_status = "wmi_acpi"
                cpu_temp_val = vals
        except Exception:
            pass

    gpu_info: dict[str, Any] = {"available": False}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,memory.total,memory.free", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=4,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_info = {
                "available": True,
                "name": parts[0],
                "temp_c": float(parts[1]),
                "vram_total": parts[2],
                "vram_free": parts[3],
            }
    except Exception:
        pass

    # Cap workers strictly by >= 2 GB available RAM/worker and leave >= 2 physical cores headroom
    workers_ram = max(1, int(avail_gb // 2.0))
    workers_cpu = max(1, int(phys_cores) - 2)
    safe_workers = int(min(workers_ram, workers_cpu, 6))
    if cpu_pct > 75.0:
        safe_workers = max(1, safe_workers // 2)

    return {
        "cpu_physical": int(phys_cores),
        "cpu_logical": int(log_cores),
        "cpu_util_pct": cpu_pct,
        "ram_total_gb": round(total_gb, 2),
        "ram_available_gb": round(avail_gb, 2),
        "ram_used_pct": float(vm.percent),
        "cpu_temp_status": cpu_temp_status,
        "cpu_temp_c": cpu_temp_val,
        "gpu": gpu_info,
        "blas_threads": 1,
        "safe_workers_standard": safe_workers,
        "safe_workers_large_n": 1,
    }


def _detect_mixed_schema(X_sample: np.ndarray) -> tuple[list[int], list[list[int]]]:
    """Infer continuous vs binary columns strictly from feature distributions (zero labels)."""
    cont_idx: list[int] = []
    bin_cols: list[int] = []
    for j in range(X_sample.shape[1]):
        col = X_sample[:, j]
        u = np.unique(col)
        if len(u) <= 2 and np.all(np.isin(u, [0.0, 1.0])):
            bin_cols.append(j)
        else:
            cont_idx.append(j)
    cat_groups = [bin_cols] if bin_cols else []
    if not cont_idx:
        cont_idx = list(range(X_sample.shape[1]))
        cat_groups = []
    return cont_idx, cat_groups


def _prepare_unlabeled_data(
    dataset_id: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Load and preprocess X strictly without exposing labels y_true anywhere in fitting."""
    X_raw, y_true, meta = load_dataset(dataset_id)
    n_total, p_raw = X_raw.shape
    src = str(meta.get("source", "unknown"))
    k_true = int(len(np.unique(y_true)))

    is_large = n_total > 8000
    rng = np.random.default_rng(42)

    # Disjoint dev/val row selection when N > 8000; full X otherwise
    if is_large:
        dev_lim = 4000 if n_total >= 50000 else min(3000, n_total // 3)
        perm = rng.permutation(n_total)
        dev_idx = np.sort(perm[:dev_lim])
        val_idx = np.sort(perm[dev_lim : 2 * dev_lim])
    else:
        dev_idx = np.arange(n_total, dtype=np.int64)
        val_idx = dev_idx

    # Impute NaNs using strictly fit-split medians when needed
    has_nan = bool(np.isnan(X_raw[: min(2000, n_total)]).any() or np.isnan(X_raw).any()) if n_total <= 100000 else bool(np.isnan(X_raw[dev_idx]).any())
    if has_nan:
        imp = SimpleImputer(strategy="median")
        imp.fit(X_raw[dev_idx])
        if n_total <= 100000:
            X_work = imp.transform(X_raw).astype(np.float32)
        else:
            meds = imp.statistics_.astype(np.float32)
            X_work = X_raw.astype(np.float32, copy=True)
            for j in range(p_raw):
                m = np.isnan(X_work[:, j])
                if m.any():
                    X_work[m, j] = meds[j]
    else:
        X_work = X_raw.astype(np.float32, copy=False)

    # Drop strictly zero-variance columns fitted on dev_idx
    stds_dev = np.std(X_work[dev_idx], axis=0)
    keep_cols = np.where(stds_dev > 1e-8)[0]
    if len(keep_cols) == 0:
        keep_cols = np.arange(p_raw)

    # Unsupervised Variance HVG screen for ultra-high-D omics cohorts (p > HVG_CAP)
    # Applied strictly without labels so all algorithms operate cleanly on p <= 2000
    if len(keep_cols) > HVG_CAP:
        vars_dev = np.var(X_work[dev_idx][:, keep_cols], axis=0)
        top_local = np.argsort(vars_dev)[::-1][:HVG_CAP]
        keep_cols = np.sort(keep_cols[top_local])

    is_dinov2 = src == "cifar10_dinov2_vits14"
    use_cosine = bool(is_dinov2)

    if len(keep_cols) < p_raw:
        X_sub = X_work[:, keep_cols]
    else:
        X_sub = X_work

    # Detect continuous vs binary schema before StandardScaler
    cont_idx, cat_groups = _detect_mixed_schema(X_sub[dev_idx])

    if not use_cosine:
        scaler = StandardScaler()
        scaler.fit(X_sub[dev_idx])
        mean_v = scaler.mean_.astype(np.float32)
        scale_v = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0).astype(np.float32)
        if n_total <= 100000:
            X_proc = ((X_sub - mean_v) / scale_v).astype(np.float32)
        else:
            # Chunked in-place scaling for 581k / 2.28M rows to guard peak RAM
            X_proc = np.empty(X_sub.shape, dtype=np.float32)
            bs = 100000
            for s in range(0, n_total, bs):
                e = min(n_total, s + bs)
                X_proc[s:e] = (X_sub[s:e] - mean_v) / scale_v
    else:
        X_proc = normalize(X_sub, norm="l2").astype(np.float32)

    subgroup = "large_n" if n_total >= 10000 else ("omics_p_gt_n" if p_raw > n_total else "tabular_clinical")
    return {
        "dataset_id": dataset_id,
        "origin": "synthetic" if src.startswith("synthetic") else "real_cohort",
        "subgroup": subgroup,
        "source": src,
        "n_samples": int(n_total),
        "p_raw": int(p_raw),
        "p_used": int(X_proc.shape[1]),
        "k_true": int(k_true),
        "use_cosine": use_cosine,
        "is_large": is_large,
        "X_proc": X_proc,
        "X_dev": X_proc[dev_idx],
        "X_val": X_proc[val_idx],
        "cont_idx": cont_idx,
        "cat_groups": cat_groups,
        "y_true": y_true,  # Held strictly aside for post-hoc ARI / NMI scoring ONLY
    }


def _select_k_conventional(
    alg: str,
    X_sub: np.ndarray,
    k_range: tuple[int, int],
    use_cosine: bool,
    seed: int,
) -> int:
    """Strictly unsupervised K selection for conventional fixed-K baselines."""
    n = len(X_sub)
    Xs = X_sub if n <= 1500 else X_sub[np.random.default_rng(seed).choice(n, 1500, replace=False)]
    k_lo, k_hi = int(k_range[0]), min(int(k_range[1]), max(int(k_range[0]), len(Xs) - 2))
    best_k = k_lo
    best_sc = -1e18

    if alg == "GMM_DIAG":
        X_g = (Xs[:, : min(64, Xs.shape[1])] if Xs.shape[1] > 128 else Xs).astype(np.float64)
        for k in range(k_lo, k_hi + 1):
            try:
                gm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-3, max_iter=80, random_state=seed).fit(X_g)
                bic = float(gm.bic(X_g))
                sc = -bic
                if sc > best_sc:
                    best_sc, best_k = sc, k
            except Exception:
                continue
        return best_k

    for k in range(k_lo, k_hi + 1):
        try:
            if alg == "KMEANS_PP":
                lbl = KMeans(n_clusters=k, init="k-means++", n_init=4, max_iter=80, random_state=seed).fit_predict(Xs)
            elif alg == "WARD":
                lbl = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
            elif alg == "SPECTRAL_RBF":
                lbl = SpectralClustering(
                    n_clusters=k, affinity="nearest_neighbors", n_neighbors=min(15, max(2, len(Xs) - 1)), random_state=seed, assign_labels="kmeans"
                ).fit_predict(Xs)
            else:
                continue
            if len(np.unique(lbl)) < 2:
                continue
            sc = float(silhouette_score(Xs[: min(800, len(Xs))], lbl[: min(800, len(lbl))]))
            if sc > best_sc:
                best_sc, best_k = sc, k
        except Exception:
            continue
    return best_k


def _run_conventional_method(
    alg: str,
    X_dev: np.ndarray,
    X_eval: np.ndarray,
    k_range: tuple[int, int],
    fixed_k: int | None,
    use_cosine: bool,
    seed: int,
) -> tuple[np.ndarray, int]:
    """Run conventional clustering baseline cleanly under fixed_k or unknown_k."""
    n_eval, d = X_eval.shape
    Xin_dev = normalize(X_dev, norm="l2").astype(np.float32) if use_cosine else X_dev
    Xin_eval = normalize(X_eval, norm="l2").astype(np.float32) if use_cosine else X_eval
    rng = np.random.default_rng(seed)

    if alg == "HDBSCAN":
        if fixed_k is not None:
            raise NotImplementedError("HDBSCAN does not accept fixed n_clusters=k_true")
        cap = 2500
        sub_idx = np.arange(len(Xin_dev)) if len(Xin_dev) <= cap else np.sort(rng.choice(len(Xin_dev), cap, replace=False))
        X_fit = Xin_dev[sub_idx]
        min_cs = max(5, min(30, int(0.02 * len(X_fit))))
        lbl_fit = HDBSCAN(min_cluster_size=min_cs, min_samples=max(3, min(5, min_cs // 2))).fit_predict(X_fit)
        uniq = [u for u in np.unique(lbl_fit) if u >= 0]
        if n_eval <= cap and len(Xin_dev) == n_eval and np.shares_memory(X_dev, X_eval):
            return lbl_fit.astype(np.int64), len(uniq)
        if not uniq:
            return np.full(n_eval, -1, dtype=np.int64), 0
        cents = np.vstack([X_fit[lbl_fit == u].mean(axis=0) for u in uniq]).astype(np.float32)
        out = np.empty(n_eval, dtype=np.int64)
        for s in range(0, n_eval, 32768):
            e = min(n_eval, s + 32768)
            out[s:e] = np.array(uniq, dtype=np.int64)[np.argmin(cdist(Xin_eval[s:e], cents), axis=1)]
        return out, len(uniq)

    k_use = int(fixed_k) if fixed_k is not None else _select_k_conventional(alg, Xin_dev, k_range, use_cosine, seed)

    if alg == "KMEANS_PP":
        if n_eval <= 20000:
            lbl = KMeans(n_clusters=k_use, init="k-means++", n_init=8, max_iter=150, random_state=seed).fit_predict(Xin_eval)
            return lbl.astype(np.int64), int(len(np.unique(lbl)))
        km = MiniBatchKMeans(n_clusters=k_use, init="k-means++", n_init=5, max_iter=120, batch_size=2048, random_state=seed).fit(Xin_dev)
        cents = km.cluster_centers_.astype(np.float32)
        out = np.empty(n_eval, dtype=np.int64)
        for s in range(0, n_eval, 32768):
            e = min(n_eval, s + 32768)
            out[s:e] = np.argmin(cdist(Xin_eval[s:e], cents), axis=1)
        return out, int(len(np.unique(out)))

    if alg == "GMM_DIAG":
        cols = np.arange(min(d, 64))
        Xd_g = Xin_dev[:, cols].astype(np.float64)
        gm = None
        for reg in (1e-4, 1e-2, 1e-1):
            try:
                gm = GaussianMixture(n_components=k_use, covariance_type="diag", reg_covar=reg, max_iter=100, random_state=seed).fit(Xd_g)
                break
            except ValueError:
                gm = None
        if gm is None:
            km = MiniBatchKMeans(n_clusters=k_use, n_init=3, random_state=seed).fit(Xd_g)
            cents = km.cluster_centers_.astype(np.float32)
            out = np.empty(n_eval, dtype=np.int64)
            for s in range(0, n_eval, 32768):
                e = min(n_eval, s + 32768)
                out[s:e] = np.argmin(cdist(Xin_eval[s:e][:, cols], cents), axis=1)
            return out, int(len(np.unique(out)))
        if n_eval <= 50000:
            lbl = gm.predict(Xin_eval[:, cols].astype(np.float64)).astype(np.int64)
            return lbl, int(len(np.unique(lbl)))
        out = np.empty(n_eval, dtype=np.int64)
        for s in range(0, n_eval, 50000):
            e = min(n_eval, s + 50000)
            out[s:e] = gm.predict(Xin_eval[s:e][:, cols].astype(np.float64))
        return out, int(len(np.unique(out)))

    if alg == "WARD":
        if n_eval <= 2500:
            lbl = AgglomerativeClustering(n_clusters=k_use, linkage="ward").fit_predict(Xin_eval).astype(np.int64)
            return lbl, int(len(np.unique(lbl)))
        sub_i = np.arange(len(Xin_dev)) if len(Xin_dev) <= 2500 else np.sort(rng.choice(len(Xin_dev), 2500, replace=False))
        lbl_f = AgglomerativeClustering(n_clusters=k_use, linkage="ward").fit_predict(Xin_dev[sub_i])
        cents = np.vstack([Xin_dev[sub_i][lbl_f == c].mean(axis=0) for c in np.unique(lbl_f)]).astype(np.float32)
        out = np.empty(n_eval, dtype=np.int64)
        for s in range(0, n_eval, 32768):
            e = min(n_eval, s + 32768)
            out[s:e] = np.argmin(cdist(Xin_eval[s:e], cents), axis=1)
        return out, int(len(np.unique(out)))

    if alg == "SPECTRAL_RBF":
        if n_eval <= 2500:
            lbl = SpectralClustering(
                n_clusters=k_use, affinity="nearest_neighbors", n_neighbors=min(15, max(2, n_eval - 1)), random_state=seed, assign_labels="kmeans"
            ).fit_predict(Xin_eval).astype(np.int64)
            return lbl, int(len(np.unique(lbl)))
        sub_i = np.arange(len(Xin_dev)) if len(Xin_dev) <= 2500 else np.sort(rng.choice(len(Xin_dev), 2500, replace=False))
        lbl_f = SpectralClustering(
            n_clusters=k_use, affinity="nearest_neighbors", n_neighbors=15, random_state=seed, assign_labels="kmeans"
        ).fit_predict(Xin_dev[sub_i])
        cents = np.vstack([Xin_dev[sub_i][lbl_f == c].mean(axis=0) for c in np.unique(lbl_f)]).astype(np.float32)
        out = np.empty(n_eval, dtype=np.int64)
        for s in range(0, n_eval, 32768):
            e = min(n_eval, s + 32768)
            out[s:e] = np.argmin(cdist(Xin_eval[s:e], cents), axis=1)
        return out, int(len(np.unique(out)))

    raise ValueError(f"Unknown baseline: {alg}")


def _worker_init(root_str: str) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    comp_src = str(Path(root_str) / "NACC-ALGORITHM-COMPETITION" / "src")
    if comp_src not in sys.path:
        sys.path.insert(0, comp_src)
    ensure_external_repo_paths()
    torch.set_num_threads(1)


def _run_single_track_seed(
    ds: dict[str, Any],
    track_mode: str,
    seed: int,
    budget: int = 60,
) -> list[dict[str, Any]]:
    """Run all 12 methods on one preprocessed dataset x track_mode x seed."""
    dataset_id = ds["dataset_id"]
    X_dev, X_val, X_eval = ds["X_dev"], ds["X_val"], ds["X_proc"]
    y_true = ds["y_true"]
    k_true = ds["k_true"]
    use_cosine = ds["use_cosine"]
    n_samples = ds["n_samples"]

    k_hi = min(15, max(5, n_samples // 8))
    k_range = (2, k_hi)
    fixed_k_val = int(k_true) if track_mode == "fixed_k" else None
    k_rng_use = (max(2, fixed_k_val), max(k_hi, fixed_k_val)) if fixed_k_val is not None else k_range

    rows: list[dict[str, Any]] = []
    for mid in ALL_METHODS:
        base_rec = {
            "dataset_id": dataset_id,
            "origin": ds["origin"],
            "subgroup": ds["subgroup"],
            "source": ds["source"],
            "n_samples": n_samples,
            "p_raw": ds["p_raw"],
            "p_used": ds["p_used"],
            "k_true": k_true,
            "track": track_mode,
            "seed": int(seed),
            "method": mid,
            "status": "OK",
            "error": "",
            "k_hat": np.nan,
            "k_abs_err": np.nan,
            "ari": np.nan,
            "nmi": np.nan,
            "runtime_sec": np.nan,
            "peak_mb": np.nan,
        }

        if mid == "HDBSCAN" and track_mode == "fixed_k":
            base_rec["status"] = "NOT_SUPPORTED_FIXED_K"
            base_rec["error"] = "Density clustering natively estimates K and does not accept fixed n_clusters"
            rows.append(base_rec)
            continue

        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            if mid in PRIMARY_ALGORITHMS:
                algo = PRIMARY_ALGORITHMS[mid]()
                state = algo.fit(
                    X_dev,
                    X_val,
                    continuous_indices=ds["cont_idx"],
                    categorical_groups=ds["cat_groups"],
                    use_cosine=use_cosine,
                    k_range=k_rng_use,
                    fixed_k=fixed_k_val,
                    seed=int(seed),
                    track="track_b" if track_mode == "fixed_k" else "track_c",
                    budget=int(budget),
                    dataset_id=dataset_id,
                )
                if ds["is_large"]:
                    lbl = algo.predict_inductive(state, X_eval, seed=int(seed))
                else:
                    lbl = algo.cluster(state, X_eval, seed=int(seed))
                k_hat = int(len(np.unique(lbl[lbl >= 0])))
            else:
                lbl, k_hat = _run_conventional_method(
                    mid,
                    X_dev,
                    X_eval,
                    k_range=k_rng_use,
                    fixed_k=fixed_k_val,
                    use_cosine=use_cosine,
                    seed=int(seed),
                )

            rt = float(time.perf_counter() - t0)
            _, pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Strict post-hoc evaluation ONLY after predictions complete
            ari_v = float(adjusted_rand_score(y_true, lbl))
            nmi_v = float(normalized_mutual_info_score(y_true, lbl))
            base_rec.update({
                "k_hat": int(k_hat),
                "k_abs_err": int(abs(int(k_hat) - int(k_true))),
                "ari": ari_v,
                "nmi": nmi_v,
                "runtime_sec": round(rt, 4),
                "peak_mb": round(float(pk / (1024.0 * 1024.0)), 3),
            })
        except Exception as exc:
            rt = float(time.perf_counter() - t0)
            _, pk = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            base_rec["status"] = f"FAILED_{type(exc).__name__}"
            base_rec["error"] = str(exc)[:220]
            base_rec["runtime_sec"] = round(rt, 4)
            base_rec["peak_mb"] = round(float(pk / (1024.0 * 1024.0)), 3)

        rows.append(base_rec)
    return rows


def run_single_worker_unit(dataset_id: str, track_mode: str, seed: int, ckpt_dir: Path, budget: int = 60) -> list[dict[str, Any]]:
    """Worker task for one (dataset_id, track_mode, seed) with incremental CSV checkpoint."""
    ckpt_file = ckpt_dir / f"{dataset_id}__{track_mode}__s{seed}.csv"
    if ckpt_file.exists():
        try:
            df_prev = pd.read_csv(ckpt_file)
            if len(df_prev) == len(ALL_METHODS):
                return df_prev.to_dict("records")
        except Exception:
            pass

    ds = _prepare_unlabeled_data(dataset_id, seed=42)
    rows = _run_single_track_seed(ds, track_mode, seed, budget=budget)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ckpt_file, index=False)
    del ds
    gc.collect()
    return rows


def run_large_dataset_sequential(dataset_id: str, seeds: list[int], ckpt_dir: Path, budget: int = 60) -> list[dict[str, Any]]:
    """Run all track/seed units on one Large-N (>=50k) dataset sequentially sharing preprocessed memory."""
    pending: list[tuple[str, int, Path]] = []
    cached_rows: list[dict[str, Any]] = []
    for track_mode in ("fixed_k", "unknown_k"):
        for seed in seeds:
            cf = ckpt_dir / f"{dataset_id}__{track_mode}__s{seed}.csv"
            if cf.exists():
                try:
                    df_p = pd.read_csv(cf)
                    if len(df_p) == len(ALL_METHODS):
                        cached_rows.extend(df_p.to_dict("records"))
                        continue
                except Exception:
                    pass
            pending.append((track_mode, seed, cf))

    if not pending:
        return cached_rows

    ds = _prepare_unlabeled_data(dataset_id, seed=42)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for track_mode, seed, cf in pending:
        rows = _run_single_track_seed(ds, track_mode, seed, budget=budget)
        pd.DataFrame(rows).to_csv(cf, index=False)
        cached_rows.extend(rows)
        gc.collect()
    del ds
    gc.collect()
    return cached_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all 60 datasets (47 cohorts + 13 synthetic).")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke test on edge-case cohorts (bladderbatch, arrhythmia, gcm_ramaswamy).")
    parser.add_argument("--smoke-large", action="store_true", help="Run fast smoke test on large-N cohort unsw_nb15 (2.28M rows, 1 seed).")
    parser.add_argument("--budget", type=int, default=60, help="Optimizer evaluation budget for PARES_CLUST/NACC.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed dataset CSV checkpoints.")
    parser.add_argument("--workers", type=int, default=0, help="Override auto worker count (0 = telemetry auto).")
    args = parser.parse_args()

    telemetry = collect_hardware_telemetry()
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "external_60ds_telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

    workers = args.workers if args.workers > 0 else telemetry["safe_workers_standard"]
    print(
        f"[Telemetry] CPU phys={telemetry['cpu_physical']} log={telemetry['cpu_logical']} ({telemetry['cpu_util_pct']}%), "
        f"RAM avail={telemetry['ram_available_gb']}/{telemetry['ram_total_gb']} GB, "
        f"GPU={telemetry['gpu']}, workers={workers}",
        flush=True,
    )

    if args.smoke_large:
        targets = ["unsw_nb15"]
        seeds_std = [42]
        seeds_lg = [42]
        ckpt_dir = res_dir / "_ckpt_smoke_large"
        out_csv = res_dir / "external_smoke_large_raw.csv"
    elif args.smoke:
        targets = ["bladderbatch", "arrhythmia", "gcm_ramaswamy"]
        seeds_std = [42]
        seeds_lg = [42]
        ckpt_dir = res_dir / "_ckpt_smoke_60ds"
        out_csv = res_dir / "external_smoke_raw.csv"
    else:
        ds_info = list_datasets()
        targets = list(ds_info["cohorts"]) + list(ds_info["synthetic"])
        seeds_std = list(DEFAULT_SEEDS_STANDARD)
        seeds_lg = list(DEFAULT_SEEDS_LARGE)
        ckpt_dir = res_dir / "_ckpt_external_60ds"
        out_csv = res_dir / "external_60ds_raw.csv"

    man = get_manifest()
    std_targets: list[str] = []
    large_targets: list[str] = []
    for d in targets:
        n_est = man[d]["n_samples"] if d in man else 300
        if n_est >= LARGE_N_THRESHOLD:
            large_targets.append(d)
        else:
            std_targets.append(d)

    all_rows: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # Phase A: Standard & High-D cohorts (N < 50k) in fine-grained (dataset, track, seed) pool
    units_a = [(d, tr, s) for d in std_targets for tr in ("fixed_k", "unknown_k") for s in seeds_std]
    if units_a:
        print(f"[Phase A] Running {len(units_a)} units ({len(std_targets)} datasets x 2 tracks x {len(seeds_std)} seeds) with {workers} workers...", flush=True)
        if workers <= 1:
            for i, (d, tr, s) in enumerate(units_a, 1):
                r = run_single_worker_unit(d, tr, s, ckpt_dir, budget=args.budget)
                all_rows.extend(r)
                print(f"  [{i}/{len(units_a)}] {d} ({tr}, s={s}) done ({time.perf_counter()-t_start:.1f}s)", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(str(ROOT),)) as pool:
                futs = {pool.submit(run_single_worker_unit, d, tr, s, ckpt_dir, args.budget): (d, tr, s) for (d, tr, s) in units_a}
                done_cnt = 0
                for fut in as_completed(futs):
                    d, tr, s = futs[fut]
                    done_cnt += 1
                    res_rows = fut.result()
                    all_rows.extend(res_rows)
                    n_fail = sum(1 for x in res_rows if str(x["status"]).startswith("FAILED"))
                    if done_cnt % 12 == 0 or n_fail > 0 or done_cnt == len(units_a):
                        print(
                            f"  [{done_cnt}/{len(units_a)}] {d:22s} ({tr:9s}, s={s}) fails={n_fail}, elapsed={time.perf_counter()-t_start:.1f}s",
                            flush=True,
                        )

    # Phase B: Large-N cohorts (>= 50k rows) run sequentially (workers=1) so peak RAM stays safe
    if large_targets:
        vm_now = psutil.virtual_memory()
        print(
            f"[Phase B] Running {len(large_targets)} large-N datasets sequentially (workers=1, seeds={seeds_lg}, avail_RAM={vm_now.available/(1024**3):.2f} GB)...",
            flush=True,
        )
        for i, d in enumerate(large_targets, 1):
            r = run_large_dataset_sequential(d, seeds_lg, ckpt_dir, budget=args.budget)
            all_rows.extend(r)
            n_fail = sum(1 for x in r if str(x["status"]).startswith("FAILED"))
            vm_after = psutil.virtual_memory()
            print(
                f"  [Large {i}/{len(large_targets)}] {d:15s} done (rows={len(r)}, fails={n_fail}, avail_RAM={vm_after.available/(1024**3):.2f} GB, elapsed={time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(out_csv, index=False)
    print(f"[Done] Saved {len(df_out)} rows across {df_out['dataset_id'].nunique()} datasets to {out_csv} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
