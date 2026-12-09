"""Run PRISM_NACC across all 60 external datasets (identical preprocessing, seeds & tracks)
and merge cleanly into results/external_60ds_raw.csv.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
COMP_SRC = ROOT / "NACC-ALGORITHM-COMPETITION" / "src"
for _p in (str(ROOT), str(COMP_SRC), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from competition.methods import PRIMARY_ALGORITHMS  # noqa: E402
from data.loader import get_manifest, list_datasets  # noqa: E402
import run_external_60ds_benchmark as base_bm  # noqa: E402


def _eval_prism_on_prepared(ds: dict[str, Any], track_mode: str, seed: int) -> dict[str, Any]:
    """Run PRISM_NACC on one preprocessed (dataset, track_mode, seed) matching base_bm."""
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

    rec: dict[str, Any] = {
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
        "method": "PRISM_NACC",
        "status": "OK",
        "error": "",
        "k_hat": np.nan,
        "k_abs_err": np.nan,
        "ari": np.nan,
        "nmi": np.nan,
        "runtime_sec": np.nan,
        "peak_mb": np.nan,
    }

    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        algo = PRIMARY_ALGORITHMS["PRISM_NACC"]()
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
            budget=60,
            dataset_id=dataset_id,
        )
        if ds["is_large"]:
            lbl = algo.predict_inductive(state, X_eval, seed=int(seed))
        else:
            lbl = algo.cluster(state, X_eval, seed=int(seed))
        k_hat = int(len(np.unique(lbl[lbl >= 0])))
        rt = float(time.perf_counter() - t0)
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ari_v = float(adjusted_rand_score(y_true, lbl))
        nmi_v = float(normalized_mutual_info_score(y_true, lbl))
        rec.update({
            "k_hat": k_hat,
            "k_abs_err": int(abs(k_hat - int(k_true))),
            "ari": ari_v,
            "nmi": nmi_v,
            "runtime_sec": round(rt, 4),
            "peak_mb": round(float(pk / (1024.0 * 1024.0)), 3),
        })
    except Exception as exc:
        rt = float(time.perf_counter() - t0)
        _, pk = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rec["status"] = f"FAILED_{type(exc).__name__}"
        rec["error"] = str(exc)[:220]
        rec["runtime_sec"] = round(rt, 4)
        rec["peak_mb"] = round(float(pk / (1024.0 * 1024.0)), 3)
    return rec


def _worker_std(dataset_id: str, seeds: list[int]) -> list[dict[str, Any]]:
    ds = base_bm._prepare_unlabeled_data(dataset_id, seed=42)
    out = []
    for tr in ("fixed_k", "unknown_k"):
        for s in seeds:
            out.append(_eval_prism_on_prepared(ds, tr, s))
    del ds
    gc.collect()
    return out


def main() -> None:
    t_start = time.perf_counter()
    ds_info = list_datasets()
    targets = list(ds_info["cohorts"]) + list(ds_info["synthetic"])
    man = get_manifest()

    std_targets = [d for d in targets if (man[d]["n_samples"] if d in man else 300) < base_bm.LARGE_N_THRESHOLD]
    large_targets = [d for d in targets if (man[d]["n_samples"] if d in man else 300) >= base_bm.LARGE_N_THRESHOLD]

    telemetry = base_bm.collect_hardware_telemetry()
    workers = telemetry["safe_workers_standard"]
    print(f"[PRISM_NACC] Running Phase A ({len(std_targets)} cohorts x 2 tracks x 3 seeds, workers={workers}) + Phase B ({len(large_targets)} large-N, sequential)...", flush=True)

    new_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers, initializer=base_bm._worker_init, initargs=(str(ROOT),)) as pool:
        futs = {pool.submit(_worker_std, d, list(base_bm.DEFAULT_SEEDS_STANDARD)): d for d in std_targets}
        done = 0
        for fut in as_completed(futs):
            d = futs[fut]
            done += 1
            res = fut.result()
            new_rows.extend(res)
            if done % 15 == 0 or done == len(std_targets):
                print(f"  [Phase A {done}/{len(std_targets)}] {d:22s} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    for i, d in enumerate(large_targets, 1):
        ds = base_bm._prepare_unlabeled_data(d, seed=42)
        for tr in ("fixed_k", "unknown_k"):
            for s in base_bm.DEFAULT_SEEDS_LARGE:
                new_rows.append(_eval_prism_on_prepared(ds, tr, s))
        del ds
        gc.collect()
        print(f"  [Phase B {i}/{len(large_targets)}] {d:15s} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    df_new = pd.DataFrame(new_rows)
    n_fail = int(df_new["status"].astype(str).str.startswith("FAILED").sum())
    print(f"[PRISM_NACC] Completed {len(df_new)} runs across {df_new['dataset_id'].nunique()} datasets (failures={n_fail}) in {time.perf_counter()-t_start:.1f}s", flush=True)

    raw_path = ROOT / "results" / "external_60ds_raw.csv"
    df_existing = pd.read_csv(raw_path)
    df_existing = df_existing[df_existing["method"] != "PRISM_NACC"].copy()
    df_merged = pd.concat([df_existing, df_new], ignore_index=True)
    df_merged = df_merged.sort_values(["dataset_id", "track", "seed", "method"]).reset_index(drop=True)
    df_merged.to_csv(raw_path, index=False)
    print(f"[Merged] Saved {len(df_merged)} rows ({df_merged['method'].nunique()} methods x {df_merged['dataset_id'].nunique()} datasets) to {raw_path}", flush=True)


if __name__ == "__main__":
    main()
