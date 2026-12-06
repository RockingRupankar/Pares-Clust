# PARES-CLUST Architecture & Algorithmic Specification

## 1. Formal Definition

**PARES-CLUST** (**P**erturbation-**A**ware, **R**eliability-**G**uided, **D**ependency-**S**afe **A**daptive **E**nsemble **C**lustering) is a label-free, multi-objective evolutionary ensemble clustering algorithm designed for heterogeneous tabular, mixed continuous/binary, high-dimensional sensor, vision-embedding, and large-scale imbalanced datasets.

Formally, given strictly unlabeled development samples $X_{\text{dev}} \in \mathbb{R}^{N_{\text{dev}} \times d}$ and validation samples $X_{\text{val}} \in \mathbb{R}^{N_{\text{val}} \times d}$, PARES-CLUST learns a fault-tolerant subspace policy $(\mathbf{m}, \mathbf{g}, b, \gamma_{\text{gate}})$, a stability-calibrated cluster cardinality $K^*$, and an inference regime decision $\delta_{\text{ens}} \in \{\text{Single}, \text{SR-ABGC}\}$, maximizing clean partition quality alongside worst-case stability under unseen distribution shifts without ever observing ground-truth labels $y$.

---

## 2. End-to-End 5-Stage Pipeline

```mermaid
flowchart TD
    XDEV["Unlabeled X_dev"] --> M1["Module 1-2: DeGSA-FS\n(Mixed Gates + Corr Groups |rho| >= 0.85)"]
    XDEV --> M2["Module 3: SR-K Estimator\n(Prediction Strength + Boot ARI + Elbow)"]
    M1 --> OPT["Module 3b: NSGA-II 5-Objective Search\nEvolves Group Switches + Backup Level (0/1/2) + K + Gate"]
    M2 --> OPT
    OPT -->|"Pareto Knee + Feature Mask/Gates"| XVAL["Unlabeled Held-Out X_val"]
    XVAL --> ROUTE["Module 5: Stage-B Perturbation Router\nU = E[ARI] - 0.25*Std[ARI] under Validation Shifts"]
    ROUTE -->|"delta_U >= 0.004"| ENS["Module 4: PF-Views + Reliability Profiler + SR-ABGC\nO(N * M_anch) Core-Anchor Bipartite Diffusion"]
    ROUTE -->|"delta_U < 0.004"| SNG["Stabilized Single Path\n(L2 / MiniBatchKMeans++ O(N))"]
    ENS --> PRED["Inductive O(N) Clustering Predictions"]
    SNG --> PRED
```

---

## 3. Core Architectural Modules

### Module 1 & 2: DeGSA-FS (`src/nacc_nextgen/feature_analysis/dependency_groups.py`)
Fixes single-feature over-pruning and mixed-modality bias (e.g., Covertype 10 continuous + 44 binary columns):
1. **Mixed-Type Dispersion Gates (`compute_mixed_feature_gates`):**
   - Continuous axes use trimmed dispersion combining scaled MAD/IQR and 2.5th–97.5th trimmed std: `0.5 * max(mad, iqr) + 0.5 * tstd`.
   - Binary/categorical axes use Bernoulli dispersion `sqrt(p * (1 - p)) * 2.0`.
   - Passed through a bounded logistic gate in `[0.65, 1.0]`.
2. **Stage-A Unlabeled Feature Survival Scoring (`build_dependency_groups`):**
   - Combines gates (`0.30`), signal-to-noise & median survival under 0.15 Gaussian noise and 80% subsampling (`0.30`), Minkowski $L_{1.5}/L_{3.0}$ weighted clustering weights (`0.25`), and outlier resistance (`0.15`).
   - Normalizes continuous and categorical blocks separately when mixed categorical groups are present.
3. **Correlated Dependency Grouping (`AgglomerativeClustering` on `1 - |rho|`):**
   - Clusters correlated features (`corr_threshold = 0.85` for $d > 24$, `0.80` for $d \le 24$, capped at 16 functional groups) and sorts features within each group by descending survival score.
   - During mask decoding (`decode_group_mask`), parameter `backup_level` in `{0, 1, 2}` enforces intra-group redundancy (top-35%, top-65%, or full group) so contiguous `block_burst_dropout` corruptions cannot eliminate entire signal factors.

### Module 3: SR-K — Stability-Calibrated K Estimator (`src/nacc_nextgen/algorithm/k_estimator.py`)
Prevents raw Silhouette's systematic collapse to $K=2$:
- Compresses $d > 48$ inputs to 32-d PCA strictly on unlabeled development subsets (`max_samples = 3000`).
- Sweeps candidate $K \in [k_{\min}, k_{\max}]$ across 3 splits, computing:
  - `pred_strength`: Tibshirani & Walther (2005) out-of-fold prediction strength using a guarded `0.55 * q20 + 0.45 * median` tail aggregator.
  - `boot_ari`: pairwise ARI of nearest-centroid assignments from two independent 80% bootstrap KMeans++ fits.
  - `inertia_gain_norm`: 2nd-order relative log-inertia drop without auto-awarding $K=2$ full inertia decrease.
- Composite resolution objective:
  `sr_k_score = 0.32 * ps + 0.26 * ba + 0.14 * el + 0.12 * sil_rel + 0.22 * res_term`, plus a validated fine-resolution Tibshirani-Walther term (`+0.16 * K / max_valid_K`) when `ps >= 0.78` and `boot_ari >= 0.78`.

### Module 3b: Multi-Objective NSGA-II Engine (`src/nacc_nextgen/algorithm/pares_clust.py`)
Jointly encodes `(group_bits[0..G-1], backup_level_2bit, k_idx_2bit, use_gate_bit)` and evaluates candidate subspaces across 5 objectives inside `PARESObjectiveEvaluator`:
1. `Q_norm`: normalized Silhouette on clean `X_dev`
2. `S_cross`: mean clustering ARI stability across Stage-A perturbations (`gaussian@0.10`, `gaussian@0.20`, `subsample@0.80`, `feature_dropout@0.85`)
3. `F_group_stab`: selected group reliability + redundancy bonus (`+0.15` when `backup_level >= 1`)
4. `G_eff_gran`: normalized `sr_k_score` preventing high-silhouette $K=2$ takeover
5. `C_pars`: subspace parsimony (`1 - |mask|/d`), guarded against over-pruning on compact $d \le 24$ tabular spaces

Pareto knee selection checks top-3 scalarized knee candidates (`w = [0.22, 0.33, 0.18, 0.19, 0.08]`) using lightweight Stage-A+B mini-perturbation consistency.

### Module 4: PF-Views, Sample Reliability & SR-ABGC (`views.py`, `profiler.py`, `consensus/sr_abgc.py`)
1. **PF-Views (`generate_domain_safe_views`):** Generates heterogeneous non-destructive partitions cycling across 4 view families: KMeans++ diverse initializations, 85% bootstrap-centroid projections, alternating Trimmed KMeans (`trim_frac=0.04`) / Minkowski $L_{1.6}$ KMeans, and high-coverage (`>=95%` column) projections. Weights views by `concordance^1.4 * (0.5 + 0.5 * Q_norm)` and discards degraded outlier views (`< 0.55 * mean_concordance`).
2. **Sample Reliability Profiler (`compute_sample_reliability`):** Aligns views to the highest-weight medoid via Hungarian matching (`align_partition`), computes weighted sample support $s_i \in [0, 1]$, and partitions points into:
   - **Core** ($s_i \ge 0.80$)
   - **Border** ($0.50 \le s_i < 0.80$)
   - **Uncertain** ($s_i < 0.50$)
3. **SR-ABGC Sparse Core-Anchor Bipartite Diffusion (`run_sr_abgc`):**
   - Selects up to `n_anchors = 240..300` prototypes predominantly from high-certainty Core points.
   - Constructs a sparse $N \times M_{\text{anch}}$ bipartite graph ($k_{\text{nn}} = 8$ nearest anchors) weighted jointly by Gaussian spatial affinity and $\sqrt{r_i \cdot r_a^{\text{core}}}$.
   - Performs $T = 2$ bipartite propagation iterations:
     $$P_{\text{anch}} = \frac{W^\top (P \odot \mathbf{r}^{1.5})}{\text{col\_sum}}, \quad P^{(t+1)} = (1 - \alpha_i) P^{(0)} + \alpha_i (W_s P_{\text{anch}})$$
     where uncertain points ($\alpha_i \approx 0.95(1 - r_i)$) diffuse smoothly along reliable Core neighborhoods without uniform vote cancellation and without dense $O(N^2)$ memory bottlenecks.

### Module 5: Stage-B Unlabeled Regime Router (`src/nacc_nextgen/algorithm/router.py`)
On disjoint validation data $X_{\text{val}}$, exposes both `Single` (stabilized MiniBatchKMeans++) and `Ensemble` (`PF-Views + SR-ABGC`) to unseen validation perturbations (`feature_wise@0.12`, `missing_imputation@0.12`, `outlier_injection@0.08`) and computes risk-adjusted utility:
$$U = \mathbb{E}[\text{ARI}] - 0.25 \cdot \operatorname{Std}[\text{ARI}]$$
Selects `SR-ABGC` whenever $U_{\text{ens}} - U_{\text{single}} \ge \text{min\_gain\_tol}$ (`0.004`), plus a post-fit safeguard checking if ensemble Stage-B ARI stability falls below `0.42`.

---

## 4. Scalability Complexity

- **Fitting Stage (`X_dev`, `X_val`):** Runs on bounded development/validation splits ($N_{\text{dev}}, N_{\text{val}} \le 4,000$), keeping evolutionary evaluation independent of million-row $N$.
- **Prediction Stage (`FittedPARESModel.predict`):**
  - For $N \le 25,000$: full `PF-Views + SR-ABGC` bipartite diffusion in $O(N \cdot M_{\text{anch}} \cdot K)$.
  - For $N > 25,000$ (e.g., Covertype `581,012` or UNSW-NB15 `2,280,090`): fits SR-ABGC anchors on a deterministic landmark pool ($N_{\text{fit}} = 25,000$) and classifies all $N$ streaming samples via nearest-centroid projection in $O(N)$ time and bounded memory.
