"""Optimization baseline algorithms operating under matched evaluation budgets."""

from __future__ import annotations

import random
from typing import Any, Protocol

import numpy as np
from deap import base, tools
from sklearn.ensemble import RandomForestRegressor


ALL_OPTIMIZER_BASELINES = [
    "no_opt",
    "ga",
    "bpso",
    "hybrid_ga_pso",
    "nsga2",
    "mopso",
    "moead",
    "adaptive_weight_ea",
    "surrogate_rf_bo",
]


class ObjectiveEvaluator(Protocol):
    dim: int
    eval_count: int
    def evaluate_vector(self, bits: np.ndarray) -> np.ndarray: ...
    def scalar_score(self, obj_vec: np.ndarray, weights: np.ndarray | None = None) -> float: ...
    def default_solution(self) -> np.ndarray: ...


def _is_dominated_max(a: np.ndarray, b: np.ndarray) -> bool:
    """True if maximization vector b strictly Pareto-dominates a."""
    return bool(np.all(b >= a) and np.any(b > a))


def pareto_front_mask(objs: np.ndarray) -> np.ndarray:
    n = len(objs)
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and _is_dominated_max(objs[i], objs[j]):
                nd[i] = False
                break
    return nd


def select_utopia_knee(objs_max: np.ndarray) -> int:
    """Choose knee closest to Utopia maximum among quality-and-stability admissible Pareto solutions."""
    if objs_max.shape[1] >= 2 and len(objs_max) > 1:
        max_q = float(np.max(objs_max[:, 0]))
        max_s = float(np.max(objs_max[:, 1]))
        adm = np.where((objs_max[:, 0] >= 0.78 * max_q) & (objs_max[:, 1] >= 0.85 * max_s))[0]
        if len(adm) > 0:
            sub = objs_max[adm]
            mins, maxs = np.min(sub, axis=0), np.max(sub, axis=0)
            span = np.where((maxs - mins) > 1e-8, maxs - mins, 1.0)
            norm = (sub - mins) / span
            dists = np.linalg.norm(1.0 - norm, axis=1)
            return int(adm[int(np.argmin(dists))])
    mins = np.min(objs_max, axis=0)
    maxs = np.max(objs_max, axis=0)
    span = np.where((maxs - mins) > 1e-8, maxs - mins, 1.0)
    norm = (objs_max - mins) / span
    dists = np.linalg.norm(1.0 - norm, axis=1)
    return int(np.argmin(dists))


def run_optimizer(
    name: str,
    evaluator: ObjectiveEvaluator,
    budget: int = 120,
    pop_size: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Run optimizer over discrete binary/encoded decision vector within budget."""
    random.seed(seed)
    rng = np.random.default_rng(seed)
    dim = evaluator.dim
    n_gens = max(2, budget // pop_size)

    if name == "no_opt":
        b = evaluator.default_solution()
        v = evaluator.evaluate_vector(b)
        return {"optimizer": name, "best_bits": b, "best_obj": v, "scalar": evaluator.scalar_score(v), "evals": evaluator.eval_count}

    # Initial population seeded cleanly with default + progressive stability-ranked prefixes + random diversity
    pop = (rng.random((pop_size, dim)) < rng.uniform(0.45, 0.90, size=(pop_size, 1))).astype(np.uint8)
    pop[0] = evaluator.default_solution()
    ng_approx = max(1, dim - 5)
    for pi, frac in enumerate([0.45, 0.60, 0.75, 0.90], start=1):
        if pi < pop_size:
            row = evaluator.default_solution()
            row[:ng_approx] = 0
            row[: max(1, int(np.ceil(frac * ng_approx)))] = 1
            pop[pi] = row

    if name in {"ga", "hybrid_ga_pso", "adaptive_weight_ea"}:
        w = np.array([0.30, 0.30, 0.20, 0.12, 0.08], dtype=np.float64)
        objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
        best_idx = int(np.argmax([evaluator.scalar_score(o, w) for o in objs]))
        best_bits, best_obj = pop[best_idx].copy(), objs[best_idx].copy()

        for g in range(n_gens - 1):
            if name == "adaptive_weight_ea":
                # Adapt weights inversely to objective variance across population
                stds = np.std(objs, axis=0) + 1e-6
                w = (stds / np.sum(stds)) * 0.5 + 0.5 * np.array([0.30, 0.30, 0.20, 0.12, 0.08])
                w /= np.sum(w)
            fits = np.array([evaluator.scalar_score(o, w) for o in objs])
            top2 = np.argsort(fits)[::-1][:2]
            if fits[top2[0]] > evaluator.scalar_score(best_obj, w):
                best_bits, best_obj = pop[top2[0]].copy(), objs[top2[0]].copy()

            nxt = [pop[i].copy() for i in top2]
            while len(nxt) < pop_size:
                t1, t2 = rng.choice(pop_size, 3, replace=False), rng.choice(pop_size, 3, replace=False)
                p1 = pop[t1[int(np.argmax(fits[t1]))]].tolist()
                p2 = pop[t2[int(np.argmax(fits[t2]))]].tolist()
                if rng.random() < 0.80:
                    tools.cxUniform(p1, p2, 0.5)
                if name == "hybrid_ga_pso" and rng.random() < 0.35:
                    # Guided velocity crossover toward best_bits
                    for k_i in range(dim):
                        if rng.random() < 0.25:
                            p1[k_i] = int(best_bits[k_i])
                tools.mutFlipBit(p1, max(1.0 / dim, 0.06))
                tools.mutFlipBit(p2, max(1.0 / dim, 0.06))
                nxt.append(np.asarray(p1, dtype=np.uint8))
                if len(nxt) < pop_size:
                    nxt.append(np.asarray(p2, dtype=np.uint8))
            pop = np.vstack(nxt[:pop_size])
            objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])

        fits = np.array([evaluator.scalar_score(o, w) for o in objs])
        i_end = int(np.argmax(fits))
        if fits[i_end] > evaluator.scalar_score(best_obj, w):
            best_bits, best_obj = pop[i_end].copy(), objs[i_end].copy()
        return {"optimizer": name, "best_bits": best_bits, "best_obj": best_obj, "scalar": evaluator.scalar_score(best_obj), "evals": evaluator.eval_count}

    elif name == "bpso":
        vel = rng.normal(0.0, 0.5, size=(pop_size, dim))
        pbest = pop.copy()
        objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
        pbest_sc = np.array([evaluator.scalar_score(o) for o in objs])
        gi = int(np.argmax(pbest_sc))
        gbest, gbest_sc, gbest_obj = pop[gi].copy(), float(pbest_sc[gi]), objs[gi].copy()
        for _ in range(n_gens - 1):
            r1, r2 = rng.random((pop_size, dim)), rng.random((pop_size, dim))
            vel = np.clip(0.72 * vel + 1.45 * r1 * (pbest - pop) + 1.45 * r2 * (gbest[None, :] - pop), -4.0, 4.0)
            pop = (rng.random((pop_size, dim)) < (1.0 / (1.0 + np.exp(-vel)))).astype(np.uint8)
            objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
            scs = np.array([evaluator.scalar_score(o) for o in objs])
            imp = scs > pbest_sc
            pbest[imp] = pop[imp]
            pbest_sc[imp] = scs[imp]
            if float(np.max(scs)) > gbest_sc:
                gi = int(np.argmax(scs))
                gbest, gbest_sc, gbest_obj = pop[gi].copy(), float(scs[gi]), objs[gi].copy()
        return {"optimizer": name, "best_bits": gbest, "best_obj": gbest_obj, "scalar": gbest_sc, "evals": evaluator.eval_count}

    elif name in {"nsga2", "mopso", "moead"}:
        n_obj = len(evaluator.evaluate_vector(pop[0]))
        if name == "nsga2":
            class _MaxFit(base.Fitness):
                weights = tuple([1.0] * n_obj)
            class _Ind(list):
                def __init__(self, seq):
                    super().__init__(seq)
                    self.fitness = _MaxFit()
            dpop = [_Ind(r.tolist()) for r in pop]
            for ind in dpop:
                ind.fitness.values = tuple(evaluator.evaluate_vector(np.asarray(ind, dtype=np.uint8)).tolist())
            for _ in range(n_gens - 1):
                off = []
                while len(off) < pop_size:
                    i1, i2 = rng.choice(pop_size, 2, replace=False)
                    c1, c2 = _Ind(list(dpop[i1])), _Ind(list(dpop[i2]))
                    if rng.random() < 0.8:
                        tools.cxUniform(c1, c2, 0.5)
                    tools.mutFlipBit(c1, max(1.0 / dim, 0.06))
                    tools.mutFlipBit(c2, max(1.0 / dim, 0.06))
                    off.extend([c1, c2])
                off = off[:pop_size]
                for ind in off:
                    ind.fitness.values = tuple(evaluator.evaluate_vector(np.asarray(ind, dtype=np.uint8)).tolist())
                dpop = tools.selNSGA2(dpop + off, pop_size)
            f_bits = np.asarray([list(ind) for ind in dpop], dtype=np.uint8)
            f_objs = np.asarray([ind.fitness.values for ind in dpop], dtype=np.float64)

        elif name == "mopso":
            vel = rng.normal(0.0, 0.5, size=(pop_size, dim))
            objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
            arch_bits, arch_objs = pop.copy(), objs.copy()
            for _ in range(n_gens - 1):
                nd = pareto_front_mask(arch_objs)
                arch_bits, arch_objs = arch_bits[nd], arch_objs[nd]
                leaders = arch_bits[rng.integers(0, len(arch_bits), size=pop_size)]
                r1, r2 = rng.random((pop_size, dim)), rng.random((pop_size, dim))
                vel = np.clip(0.7 * vel + 1.4 * r1 * (leaders - pop) + 0.5 * r2 * rng.normal(0, 1, size=(pop_size, dim)), -4.0, 4.0)
                pop = (rng.random((pop_size, dim)) < (1.0 / (1.0 + np.exp(-vel)))).astype(np.uint8)
                objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
                arch_bits = np.vstack([arch_bits, pop])
                arch_objs = np.vstack([arch_objs, objs])
            f_bits, f_objs = arch_bits, arch_objs

        else:  # moead (Tchebycheff decomposition)
            ref_w = rng.dirichlet(np.ones(n_obj), size=pop_size)
            # Keep balanced reference vectors along simplex corners + interior
            ref_w[: min(n_obj, pop_size)] = np.eye(n_obj)[: min(n_obj, pop_size)] + 0.05
            ref_w = ref_w / np.sum(ref_w, axis=1, keepdims=True)
            objs = np.vstack([evaluator.evaluate_vector(r) for r in pop])
            z_star = np.max(objs, axis=0)
            T = max(3, min(6, pop_size // 3))
            dists_w = np.linalg.norm(ref_w[:, None, :] - ref_w[None, :, :], axis=2)
            nbrs = np.argsort(dists_w, axis=1)[:, :T]
            for _ in range(n_gens - 1):
                for i in range(pop_size):
                    nb = nbrs[i]
                    p1, p2 = pop[nb[rng.integers(0, T)]].tolist(), pop[nb[rng.integers(0, T)]].tolist()
                    tools.cxUniform(p1, p2, 0.5)
                    tools.mutFlipBit(p1, max(1.0 / dim, 0.06))
                    c_bits = np.asarray(p1, dtype=np.uint8)
                    c_obj = evaluator.evaluate_vector(c_bits)
                    z_star = np.maximum(z_star, c_obj)
                    for j in nb:
                        tch_new = float(np.max(ref_w[j] * np.abs(z_star - c_obj)))
                        tch_old = float(np.max(ref_w[j] * np.abs(z_star - objs[j])))
                        if tch_new <= tch_old:
                            pop[j], objs[j] = c_bits.copy(), c_obj.copy()
            f_bits, f_objs = pop, objs

        nd = pareto_front_mask(f_objs)
        nd_bits, nd_objs = f_bits[nd], f_objs[nd]
        knee = select_utopia_knee(nd_objs)
        best_bits, best_obj = nd_bits[knee], nd_objs[knee]
        return {
            "optimizer": name,
            "best_bits": best_bits,
            "best_obj": best_obj,
            "pareto_bits": nd_bits,
            "pareto_objs": nd_objs,
            "scalar": evaluator.scalar_score(best_obj),
            "evals": evaluator.eval_count,
        }

    elif name == "surrogate_rf_bo":
        # Initial DOE sample + RF surrogate screening
        n_init = min(max(12, pop_size), budget // 2)
        X_hist = (rng.random((n_init, dim)) < rng.uniform(0.30, 0.85, size=(n_init, 1))).astype(np.uint8)
        X_hist[0] = evaluator.default_solution()
        objs_hist = np.vstack([evaluator.evaluate_vector(r) for r in X_hist])
        y_hist = np.array([evaluator.scalar_score(o) for o in objs_hist])

        rem = max(0, budget - n_init)
        batch = 10
        while rem > 0:
            rf = RandomForestRegressor(n_estimators=40, random_state=seed)
            rf.fit(X_hist, y_hist)
            cands = (rng.random((250, dim)) < rng.uniform(0.25, 0.85, size=(250, 1))).astype(np.uint8)
            # Local mutations around top-3
            top3 = X_hist[np.argsort(y_hist)[::-1][:3]]
            for ti in range(min(30, len(cands))):
                base_r = top3[ti % len(top3)].copy()
                flip = rng.random(dim) < max(1.0 / dim, 0.12)
                base_r[flip] = 1 - base_r[flip]
                cands[ti] = base_r
            preds = np.array([t.predict(cands) for t in rf.estimators_])
            ucb = preds.mean(axis=0) + 0.5 * preds.std(axis=0)
            pick = np.argsort(ucb)[::-1][: min(batch, rem)]
            new_x = cands[pick]
            new_o = np.vstack([evaluator.evaluate_vector(r) for r in new_x])
            new_y = np.array([evaluator.scalar_score(o) for o in new_o])
            X_hist = np.vstack([X_hist, new_x])
            objs_hist = np.vstack([objs_hist, new_o])
            y_hist = np.concatenate([y_hist, new_y])
            rem -= len(pick)
        bi = int(np.argmax(y_hist))
        return {"optimizer": name, "best_bits": X_hist[bi], "best_obj": objs_hist[bi], "scalar": float(y_hist[bi]), "evals": evaluator.eval_count}

    raise ValueError(f"Unknown optimizer: {name!r}")
