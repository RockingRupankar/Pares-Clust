"""Controlled Stage-A, Stage-B, Stage-C (Known & Unseen) perturbation mechanisms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


STAGE_C_KNOWN_MECHANISMS: tuple[str, ...] = (
    "gaussian",
    "feature_wise",
    "outlier_injection",
    "feature_corruption",
    "missing_imputation",
)

STAGE_C_UNSEEN_MECHANISMS: tuple[str, ...] = (
    "covariance_scale_shift",
    "block_burst_dropout",
    "adversarial_sign_rank_swap",
    "imbalance_bootstrap_shift",
)


@dataclass(frozen=True)
class PerturbedResult:
    X: np.ndarray
    row_indices: np.ndarray  # Maps rows of X back to rows of original clean X (identity unless resampled)
    mechanism: str
    level: float


def _sanitize_categorical(
    Xp: np.ndarray,
    categorical_groups: Sequence[Sequence[int]],
    flip_prob: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply clean categorical flips across one-hot encoded groups without violating simplex validity."""
    if not categorical_groups or flip_prob <= 0:
        return Xp
    n = Xp.shape[0]
    for grp in categorical_groups:
        if len(grp) < 2:
            continue
        cols = np.asarray(grp, dtype=np.int64)
        flip_mask = rng.random(n) < flip_prob
        if not flip_mask.any():
            continue
        rows = np.where(flip_mask)[0]
        Xp[rows[:, None], cols[None, :]] = 0.0
        new_choices = rng.integers(0, len(cols), size=len(rows))
        Xp[rows, cols[new_choices]] = 1.0
    return Xp


def apply_perturbation(
    X: np.ndarray,
    mechanism: str,
    level: float,
    rng: np.random.Generator,
    continuous_indices: Sequence[int] | None = None,
    categorical_groups: Sequence[Sequence[int]] | None = None,
) -> PerturbedResult:
    """Apply a controlled label-free perturbation of given intensity level in [0, 1]."""
    n, d = X.shape
    cont = np.asarray(continuous_indices if continuous_indices is not None else list(range(d)), dtype=np.int64)
    cats = categorical_groups or []
    Xp = X.astype(np.float32, copy=True)
    row_idx = np.arange(n, dtype=np.int64)

    if len(cont) > 0:
        col_std = np.std(Xp[:, cont], axis=0)
        col_std = np.where(col_std > 1e-6, col_std, 1.0).astype(np.float32)
    else:
        col_std = np.ones(0, dtype=np.float32)

    if mechanism == "gaussian":
        if len(cont) > 0:
            noise = rng.normal(0.0, level, size=(n, len(cont))).astype(np.float32) * col_std[None, :]
            Xp[:, cont] += noise
        Xp = _sanitize_categorical(Xp, cats, flip_prob=0.15 * level, rng=rng)

    elif mechanism == "feature_wise":
        if len(cont) > 0:
            feat_mult = rng.uniform(0.5, 2.0, size=(1, len(cont))).astype(np.float32)
            noise = rng.normal(0.0, level, size=(n, len(cont))).astype(np.float32) * (col_std[None, :] * feat_mult)
            Xp[:, cont] += noise
        Xp = _sanitize_categorical(Xp, cats, flip_prob=0.12 * level, rng=rng)

    elif mechanism == "outlier_injection":
        frac = float(np.clip(0.5 * level, 0.01, 0.25))
        n_out = max(1, int(frac * n))
        rows = rng.choice(n, size=n_out, replace=False)
        if len(cont) > 0:
            k_cols = max(1, int(np.ceil(0.35 * len(cont))))
            for r in rows:
                pos = rng.choice(len(cont), size=k_cols, replace=False)
                c_sel = cont[pos]
                mag = rng.choice([-1.0, 1.0], size=k_cols).astype(np.float32) * rng.uniform(5.0, 9.0, size=k_cols).astype(np.float32)
                Xp[r, c_sel] += mag * col_std[pos]
        if cats:
            Xp[rows] = _sanitize_categorical(Xp[rows], cats, flip_prob=min(0.4, 2.0 * level), rng=rng)

    elif mechanism == "feature_corruption":
        mask = rng.random((n, d)) < (0.65 * level)
        if len(cont) > 0:
            c_mask = mask[:, cont]
            perm_noise = rng.normal(0.0, 2.5, size=(n, len(cont))).astype(np.float32) * col_std[None, :]
            Xp[:, cont] = np.where(c_mask, perm_noise, Xp[:, cont])
        Xp = _sanitize_categorical(Xp, cats, flip_prob=0.25 * level, rng=rng)

    elif mechanism == "missing_imputation":
        miss = rng.random((n, d)) < level
        col_med = np.median(Xp, axis=0).astype(np.float32)
        Xp = np.where(miss, col_med[None, :], Xp)

    elif mechanism == "subsample":
        frac = float(np.clip(level if level > 0.3 else (1.0 - level), 0.5, 0.95))
        keep = max(20, int(frac * n))
        row_idx = np.sort(rng.choice(n, size=keep, replace=False)).astype(np.int64)
        Xp = Xp[row_idx]

    elif mechanism == "feature_dropout":
        keep_frac = float(np.clip(level if level > 0.4 else (1.0 - level), 0.5, 0.95))
        drop_n = max(1, int((1.0 - keep_frac) * d))
        drop_cols = rng.choice(d, size=drop_n, replace=False)
        Xp[:, drop_cols] = 0.0

    # --- TRULY UNSEEN STAGE-C STRUCTURAL & ADVERSARIAL SHIFT FAMILIES ---
    elif mechanism == "covariance_scale_shift":
        # Non-additive domain shift: anisotropic log-normal scaling + weak sparse linear mixing + global offset
        if len(cont) > 0:
            scales = np.exp(rng.normal(0.0, 0.85 * level, size=(1, len(cont)))).astype(np.float32)
            offsets = rng.normal(0.0, 0.5 * level, size=(1, len(cont))).astype(np.float32) * col_std[None, :]
            Xc = Xp[:, cont] * scales + offsets
            if len(cont) >= 4:
                # Weak orthogonal-like mixing among adjacent continuous pairs
                theta = float(0.45 * level)
                c_cos, c_sin = np.float32(np.cos(theta)), np.float32(np.sin(theta))
                perm = rng.permutation(len(cont))
                half = len(cont) // 2
                a_idx, b_idx = perm[:half], perm[half : 2 * half]
                va, vb = Xc[:, a_idx].copy(), Xc[:, b_idx].copy()
                Xc[:, a_idx] = c_cos * va - c_sin * vb
                Xc[:, b_idx] = c_sin * va + c_cos * vb
            Xp[:, cont] = Xc

    elif mechanism == "block_burst_dropout":
        # Contiguous correlated sensor/feature channel block blackout rather than IID missingness
        block_size = max(1, int(np.ceil(0.35 * level * max(2, d // 4))))
        n_blocks = max(1, int(np.ceil(d / max(1, block_size))))
        n_drop_blocks = max(1, int(np.ceil(level * n_blocks * 0.55)))
        chosen_blocks = rng.choice(n_blocks, size=min(n_blocks - 1 if n_blocks > 1 else 1, n_drop_blocks), replace=False)
        for b in chosen_blocks:
            c0 = b * block_size
            c1 = min(d, c0 + block_size)
            # Corrupt half of rows cleanly (burst sensor outage window)
            win = rng.random(n) < 0.70
            col_med = np.median(Xp[:, c0:c1], axis=0)
            Xp[win, c0:c1] = col_med[None, :]

    elif mechanism == "adversarial_sign_rank_swap":
        # Inspired by AdvMKC: flip/swap high-leverage quantile tails & cross-column permutations on subset of rows
        frac_rows = float(np.clip(0.55 * level, 0.02, 0.25))
        n_att = max(2, int(frac_rows * n))
        rows = rng.choice(n, size=n_att, replace=False)
        if len(cont) > 0:
            n_att_cols = max(1, int(np.ceil(0.30 * len(cont))))
            # Target highest-variance features adversarially without looking at labels
            top_cols = cont[np.argsort(col_std)[::-1][: min(len(cont), max(n_att_cols * 2, n_att_cols))]]
            sel_cols = rng.choice(top_cols, size=min(n_att_cols, len(top_cols)), replace=False)
            for c in sel_cols:
                vals = Xp[rows, c].copy()
                # Sign-inverted centered rank perturbation
                med = float(np.median(Xp[:, c]))
                Xp[rows, c] = med - 1.35 * (vals - med)
        Xp = _sanitize_categorical(Xp, cats, flip_prob=0.25 * level, rng=rng)

    elif mechanism == "imbalance_bootstrap_shift":
        # Label-free density-skewed covariate distribution resampling (oversamples periphery / undersamples core or vice versa)
        sub_sub = Xp[:, cont] if len(cont) > 0 else Xp
        center = np.median(sub_sub, axis=0)
        dists = np.linalg.norm(sub_sub - center[None, :], axis=1)
        dists = dists / (np.median(dists) + 1e-6)
        direction = 1.0 if (rng.random() < 0.5) else -1.0
        strength = float(np.clip(2.0 * level, 0.1, 1.5))
        logits = direction * strength * np.clip(dists - 1.0, -3.0, 3.0)
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)
        n_resamp = max(30, int(0.85 * n))
        row_idx = np.sort(rng.choice(n, size=n_resamp, replace=True, p=probs)).astype(np.int64)
        Xp = Xp[row_idx]

    else:
        raise ValueError(f"Unknown perturbation mechanism: {mechanism!r}")

    Xp = np.nan_to_num(Xp, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return PerturbedResult(X=Xp, row_indices=row_idx, mechanism=mechanism, level=float(level))
