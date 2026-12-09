# PARES-CLUST

**Perturbation-Aware, Reliability-Guided, Dependency-Safe Adaptive Ensemble Clustering**

This repository packages the complete source code, configurations, **links/manifest to all 5 datasets** (plus self-supervised DINOv2 CIFAR-10 embeddings), CLI runner, tests, and verified 5-dataset experimental reports & results specifically for **`PARES-CLUST`**.

> Full 5-Dataset Report (PDF): [PARES_CLUST_Final_5Dataset_Report.pdf](reports/PARES_CLUST_Final_5Dataset_Report.pdf)  
> All-13 Algorithms & NACC Membership Guide (PDF): [All_Algorithms_Detailed_Guide.pdf](reports/All_Algorithms_Detailed_Guide.pdf)  
> Detailed Mathematical & Module Specification: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)  
> 60-Dataset Benchmark Methodology: [docs/BENCHMARK_60DS_METHODOLOGY.md](docs/BENCHMARK_60DS_METHODOLOGY.md)  
> Changelog & Pipeline Updates: [CHANGELOG.md](CHANGELOG.md)

---

## What is PARES-CLUST?

**PARES-CLUST** is a strictly unsupervised multi-objective ensemble clustering framework designed to resolve the key fragility and collapse modes of standard clustering and earlier evolutionary consensus methods (such as NACC v1):

1. **Prevents Naive $K=2$ Collapse:** Replaces raw Silhouette scoring with **SR-K** (cross-validated 20th-percentile Tibshirani-Walther prediction strength + bootstrap partition ARI + 2nd-order log-inertia elbow curvature).
2. **Protects Correlated Feature Factors & Mixed Modalities:** Uses **DeGSA-FS** (MAD/IQR continuous gates + Bernoulli categorical gates + agglomerative $|\rho| \ge 0.85$ dependency grouping + backup redundancy switches) so mixed tabular datasets keep both continuous and binary structure intact and survive block/feature burst dropouts.
3. **Avoids Destructive View Diversity:** Replaces brittle random subspaces with **PF-Views** (KMeans++, 85% bootstrap centroids, Trimmed KMeans, Minkowski $L_{1.6}$ KMeans, and high-coverage subspaces weighted by leave-one-out concordance).
4. **$O(N)$ Non-Canceling Bipartite Consensus (SR-ABGC):** Profiles sample reliability tiers (**Core**, **Border**, **Uncertain**) and propagates Core-anchor cluster states over an $O(N \cdot M_{\text{anch}})$ sparse bipartite graph, scaling cleanly to **581k–2.28M rows** without $O(N^2)$ memory explosions.
5. **Adaptive Stage-B Regime Routing:** Tests stability risk-adjusted utility $U = \mathbb{E}[\text{ARI}] - 0.25 \cdot \operatorname{Std}[\text{ARI}]$ under held-out Stage-B shifts to dynamically route between `SR-ABGC` consensus and stabilized single-path inference.

---

## Project Structure

```text
PARES-CLUST/
|-- README.md
|-- pyproject.toml
|-- requirements.txt
|-- configs/
|   |-- global.yaml                    # Global algorithm, split, routing & linked data_root parameters
|   `-- datasets/                      # Dataset-specific schemas (har, covertype, dry_bean, cifar10, unsw_nb15)
|-- data/
|   |-- README.md                      # Dataset links (local workspace paths + official UCI/Toronto/UNSW URLs)
|   `-- dataset_links.json             # Machine-readable link manifest & SHA-256 hashes (no 2 GB duplicates)
|-- docs/
|   `-- ARCHITECTURE.md                # Full 5-stage mathematical & algorithmic specification
|-- src/
|   |-- pares_clust/
|   |   |-- __init__.py                # Clean Python public API facade
|   |   `-- cli.py                     # Standalone CLI runner
|   |-- nacc_nextgen/                  # Core PARES-CLUST engine (DeGSA-FS, SR-K, PF-Views, SR-ABGC, Router)
|   `-- baselines/                     # Required helper optimizers, clustering primitives & alignment utils
|-- scripts/
|   |-- run_pares_clust.py             # CLI wrapper to run single dataset or all 5 datasets
|   `-- generate_pares_report.py       # Rebuilds charts + PARES_CLUST_Final_5Dataset_Report.pdf
|-- results/
|   |-- tables/                        # Verified 5-dataset CSVs (clean, noise AUDC, DeGSA-FS, SR-K, Stage-C, full-scale)
|   `-- ablations/                     # Variants A-J and K1-K4 representation ablation CSVs
|-- reports/
|   |-- PARES_CLUST_Final_5Dataset_Report.pdf
|   |-- figures/                       # Generated high-DPI result & scaling charts
|   `-- reference_nextgen/             # Reference NextGen validation PDFs
`-- tests/
    `-- test_pares_standalone.py       # Standalone verification test suite
```

---

## Installation & How to Run

### 1. Environment Setup
From inside `PARES-CLUST/`:
```powershell
pip install -r requirements.txt
# Optional editable install to register the `pares-clust` CLI command:
pip install -e . --no-build-isolation
```
*(Python >= 3.10 recommended. `configs/global.yaml` links directly to `../data/processed` and `../NACC-NEXTGEN/data/embeddings`; see [data/README.md](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/PARES-CLUST/data/README.md) for all local and external download links.)*

### 2. Run via CLI (`scripts/run_pares_clust.py`)
Run `PARES-CLUST` on a single dataset (Unknown-$K$ mode with quick Stage-C known + unseen perturbation check):
```powershell
python scripts/run_pares_clust.py --dataset dry_bean --mode unknown_k --seed 42
```

Run across **all 5 datasets** in Unknown-$K$ (`unknown_k`) or Fixed-$K$ (`fixed_k`) mode:
```powershell
python scripts/run_pares_clust.py --dataset all --mode unknown_k --budget 120 --seed 42
python scripts/run_pares_clust.py --dataset all --mode fixed_k --budget 120 --seed 42
```

Run inductive **$O(N)$ Full-Scale Evaluation** (e.g., Covertype `581,012`, CIFAR-10 `60,000`, UNSW-NB15 `2,280,090`):
```powershell
python scripts/run_pares_clust.py --dataset unsw_nb15 --scope full --mode unknown_k --seed 42
```

Regenerate charts and the PDF report from `results/`:
```powershell
python scripts/generate_pares_report.py
```

### 3. Run via Python API
```python
from pares_clust import (
    fit_pares_clust,
    load_unsupervised_dataset,
    load_ground_truth_labels,
    compute_external_metrics,
)

# 1. Load unlabeled splits (ground-truth y.npy is never read during fitting)
dev = load_unsupervised_dataset("dry_bean", role="stage_a_dev", seed=42)
val = load_unsupervised_dataset("dry_bean", role="stage_b_val", seed=42)
test = load_unsupervised_dataset("dry_bean", role="subset", seed=42)

# 2. Fit PARES-CLUST (DeGSA-FS + SR-K + NSGA-II + Stage-B Router)
model = fit_pares_clust(
    dataset_id="dry_bean",
    X_dev=dev.X,
    X_val=val.X,
    continuous_indices=dev.continuous_indices,
    categorical_groups=dev.categorical_groups,
    k_range=(2, 10),
    opt_budget=120,
    seed=42,
)

# 3. Cluster held-out observations and inspect post-hoc external accuracy
pred = model.predict(test.X, seed=42)
y_true = load_ground_truth_labels("dry_bean", sample_indices=test.sample_indices)
metrics = compute_external_metrics(y_true, pred["labels"])
print(f"K={model.chosen_k}, Mode={pred['mode']}, ARI={metrics['ari']:.4f}, NMI={metrics['nmi']:.4f}")
```

---

## Linked 5 Datasets

Full local paths and upstream URLs are cataloged in [data/README.md](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/PARES-CLUST/data/README.md) and [data/dataset_links.json](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/PARES-CLUST/data/dataset_links.json).

| Dataset ID | Domain & Primary Representation | Full Rows $N$ | Features $d$ | True $K$ | Protocol Splits (Dev / Val / Subset) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `har` | Human Activity Sensor Time-Series (`X`) | 10,299 | 561 | 6 | Dev=2,500 / Val=2,500 / Full=10,299 |
| `covertype` | Forest Covertype Mixed Terrain (`X`, 10 cont + 44 bin) | 581,012 | 54 | 7 | Dev=4,000 / Val=4,000 / Sub=12,000 |
| `dry_bean` | Dry Bean Agricultural Morphology (`X`) | 13,611 | 16 | 7 | Dev=3,000 / Val=3,000 / Full=13,611 |
| `cifar10` | CIFAR-10 Vision (`X_dinov2_l2`, DINOv2 ViT-S/14) | 60,000 | 384 | 10 | Dev=4,000 / Val=4,000 / Sub=12,000 |
| `unsw_nb15` | UNSW-NB15 Cyber Traffic (`X`, 9:1 imbalanced) | 2,280,090 | 83 | 2 (10 sub) | Dev=4,000 / Val=4,000 / Sub=12,000 |

---

## Final 5-Dataset Experimental Results

### 1. Multi-Seed Clean Performance & Stage-C Perturbation Resilience (10 Seeds)

| Dataset | Protocol Track | Chosen $K$ | Features Used | Clean ARI (Mean ± Std) | Clean NMI | Clean ACC | Stage-C All-Pert ARI | Stage-C Unseen-Shift ARI |
| :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `har` | Fixed-$K$ (Track B) | 6.0 | 364.1 / 561 | `0.3081 ± 0.023` | `0.4720` | `0.4931` | `0.7609` | `0.7410` |
| `har` | Unknown-$K$ (Track C) | 3.5 | 345.8 / 561 | `0.3270 ± 0.015` | `0.5115` | `0.4165` | `0.7817` | `0.7748` |
| `covertype` | Fixed-$K$ (Track B) | 7.0 | 11.9 / 54 | `0.0276 ± 0.020` | `0.0675` | `0.2642` | `0.5710` | `0.6218` |
| `covertype` | Unknown-$K$ (Track C) | 4.2 | 13.4 / 54 | `0.0238 ± 0.017` | `0.0386` | `0.3413` | `0.5832` | `0.6546` |
| `dry_bean` | Fixed-$K$ (Track B) | 7.0 | 8.3 / 16 | `0.6106 ± 0.052` | `0.6940` | `0.7778` | `0.7639` | `0.8588` |
| `dry_bean` | Unknown-$K$ (Track C) | 6.2 | 7.9 / 16 | `0.5970 ± 0.055` | `0.6850` | `0.7608` | `0.7393` | `0.8277` |
| `cifar10` | Fixed-$K$ (Track B) | 10.0 | 175.4 / 384 | `0.5734 ± 0.024` | `0.6663` | `0.7285` | `0.7409` | `0.7407` |
| `cifar10` | Unknown-$K$ (Track C) | 6.8 | 166.8 / 384 | `0.4540 ± 0.048` | `0.5971` | `0.5584` | `0.7337` | `0.7228` |
| `unsw_nb15` | Fixed-$K$ (Track B) | 2.0 | 21.8 / 83 | `0.1744 ± 0.018` | `0.0805` | `0.8962` | `0.8867` | `0.9691` |
| `unsw_nb15` | Unknown-$K$ (Track C) | 3.7 | 21.9 / 83 | `0.2738 ± 0.133` | `0.1697` | `0.8463` | `0.4133` | `0.6367` |

### 2. Full-Scale Validation (`581,012` / `60,000` / `2,280,090` Rows)

| Dataset | Full Eval $N$ | Track | Chosen $K$ | Feats | Full ARI | Full NMI | Full ACC | Predict Time | Peak Mem (MB) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `covertype` | 581,012 | Fixed-$K$ (B) | 7 | 33 | `0.0381` | `0.0954` | `0.2673` | `2.52s` | `146.3` |
| `covertype` | 581,012 | Unknown-$K$ (C) | 4 | 16 | `0.0164` | `0.0350` | `0.3401` | `0.29s` | `78.5` |
| `cifar10` | 60,000 | Fixed-$K$ (B) | 10 | 222 | `0.5605` | `0.6697` | `0.6723` | `3.58s` | `162.6` |
| `cifar10` | 60,000 | Unknown-$K$ (C) | 11 | 245 | `0.6056` | `0.6843` | `0.7492` | `3.95s` | `179.4` |
| `unsw_nb15` | 2,280,090 | Fixed-$K$ (B) | 2 | 22 | `0.1796` | `0.0884` | `0.8957` | `2.18s` | `913.3` |
| `unsw_nb15` | 2,280,090 | Unknown-$K$ (C) | 4 ($K_{\text{pred}}=3$) | 26 | **`0.5463`** | **`0.3866`** | `0.8812` | `2.33s` | `452.3` |

### 3. Competition Standing & Key Findings
- **Unknown-$K$ Cross-Dataset Benchmark (Track C, 7 algorithms):** Ranked **#3 overall** (`composite = 0.4230`), **#1 in Full-Scale ARI (`0.3894`)**, and **#1 in Unseen-Perturbation Truth ARI (`0.3591`)**.
- **Fixed-$K$ Cross-Dataset Benchmark (Track B, 7 algorithms):** Ranked **#1 in All-Perturbation Stability (`0.7447`)** and **#1 in Unseen-Shift Stability (`0.7863`)** across all 10 seeds.
- **Ablation Proof:** Removing redundant group backups (`C_No_Backup_Redundancy`) collapses accuracy across all datasets (e.g., CIFAR-10 ARI `0.5390 -> 0.1089`, UNSW-NB15 `0.2091 -> 0.0008`), proving dependency-group backup redundancy is essential.

---

## Latest Update: Next-Gen NACC v2 (`PRISM_NACC`) — Rank #1 Across All 60 Datasets

To solve high-$D$ (`p >> n`) dispersion-gate collapse, single-paradigm blind spots, and Unknown-$K$ instability in `PARES_CLUST`, **`PRISM_NACC`** (`src/nacc_nextgen/algorithm/prism_nacc.py`) fuses **Huber 1D Multimodal $R^2$ + 2-Stage Neighbor Laplacian screening**, **Quantile-Normal**, **k-NN Spectral**, and **IRLS Bipartite Anchor SVD** via Leave-One-Out ARI concordance weighting. Across **60 external datasets** (`4,602` total runs across `13` methods, `0` failures):
- **Fixed-K Overall:** **Rank #1** (`4.17` Mean Rank, **`0.4613`** Mean ARI, **`0.4311`** Median ARI, **`0.4884`** NMI; `Sig = YES` vs all `11/11` comparators, Holm $p \le 0.0142$).
- **Unknown-K Overall:** **Rank #1** (`4.33` Mean Rank, **`0.4268`** Mean ARI, **`0.3402`** Median ARI, **`0.4705`** NMI; `Sig = YES` vs all `12/12` comparators, Holm $p \le 0.0058$).

---

## Bundled Reports & Result Files

### 60-Dataset External Benchmark & All-Algorithms Guide (Latest)
- [All_Algorithms_Detailed_Guide.pdf](reports/All_Algorithms_Detailed_Guide.pdf) — 7-page guide of all 13 algorithms (`PRISM_NACC` = Rank #1), working mechanisms & NACC membership
- [external_60ds_comparison.md](results/external_60ds/external_60ds_comparison.md) — Full 60-dataset statistical report (Friedman, subgroups, Wilcoxon + Holm-Bonferroni)
- [external_60ds_raw.csv](results/external_60ds/external_60ds_raw.csv) — Raw per-run CSV (`4,602` runs across 60 datasets & 13 methods, `0` failures)
- [external_60ds_telemetry.json](results/external_60ds/external_60ds_telemetry.json) — Hardware telemetry & worker configuration
- [CHANGELOG.md](CHANGELOG.md) — Summary of algorithm/pipeline updates and benchmark changes

### 5-Dataset Core Reports & Tables
- [PARES_CLUST_Final_5Dataset_Report.pdf](reports/PARES_CLUST_Final_5Dataset_Report.pdf) — Complete standalone 5-dataset technical report & charts
- [pares_clean_5datasets_only.csv](results/tables/pares_clean_5datasets_only.csv) — Multi-seed clean metrics
- [pares_stage_abc_5datasets.csv](results/tables/pares_stage_abc_5datasets.csv) — Stage A/B/C shift resilience metrics
- [pares_fullscale_validation.csv](results/tables/pares_fullscale_validation.csv) — 581k / 60k / 2.28M scale validation
- [pares_ablations_A_to_K4.csv](results/ablations/pares_ablations_A_to_K4.csv) — Full ablation & representation audit
- Reference NextGen reports in [reports/reference_nextgen/](reports/reference_nextgen)
