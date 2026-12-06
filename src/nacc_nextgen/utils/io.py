"""I/O helpers, config loading, deterministic seeding, and runtime/memory profiling."""

from __future__ import annotations

import json
import os
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import yaml


PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # NACC-NEXTGEN/


def get_project_root() -> Path:
    return PACKAGE_ROOT


def load_global_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PACKAGE_ROOT / "configs" / "global.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset_config(dataset_id: str) -> dict[str, Any]:
    path = PACKAGE_ROOT / "configs" / "datasets" / f"{dataset_id}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_csv(df: pd.DataFrame, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def save_json(obj: Any, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    with open(out, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
    return out


@dataclass
class ProfileResult:
    wall_time_sec: float = 0.0
    peak_python_mb: float = 0.0


@contextmanager
def profile_execution() -> Iterator[ProfileResult]:
    res = ProfileResult()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield res
    finally:
        res.wall_time_sec = float(time.perf_counter() - t0)
        _, peak = tracemalloc.get_traced_memory()
        res.peak_python_mb = float(peak / (1024.0 * 1024.0))
        if not was_tracing:
            tracemalloc.stop()
