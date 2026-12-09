# PARES-CLUST Dataset Links & Manifest

To avoid duplicating ~2 GB of processed `.npy` matrices inside this folder, **`PARES-CLUST`** links directly to the preprocessed datasets via [global.yaml](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/PARES-CLUST/configs/global.yaml):

- `data_root: "../data/processed"`
- `nextgen_embeddings_root: "../NACC-NEXTGEN/data/embeddings"`

All machine-readable local links, upstream URLs, and SHA-256 checksums are also stored in [dataset_links.json](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/PARES-CLUST/data/dataset_links.json).

---

## Linked 5 Benchmark Datasets

| Dataset ID | Dataset Name | Local Workspace Data Link | Official Source &amp; Verified Download Links |
| :--- | :--- | :--- | :--- |
| **`har`** | Human Activity Recognition (UCI #240)<br>*(10,299 × 561, 6 classes)* | [../data/processed/har](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/processed/har) | Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones<br>Canonical ZIP: https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip<br>Mirror: https://huggingface.co/datasets/ankislyakov/uci-har/resolve/main/UCI-HAR-Dataset.zip |
| **`covertype`** | Forest Covertype (UCI #31)<br>*(581,012 × 54, 7 classes)* | [../data/processed/covertype](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/processed/covertype) | Source: https://archive.ics.uci.edu/dataset/31/covertype<br>Canonical ZIP: https://archive.ics.uci.edu/static/public/31/covertype.zip<br>Mirror: https://ndownloader.figshare.com/files/5976039 |
| **`dry_bean`** | Dry Bean Dataset (UCI #602)<br>*(13,611 × 16, 7 classes)* | [../data/processed/dry_bean](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/processed/dry_bean) | Source: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset<br>Canonical ZIP: https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip<br>Mirror: https://raw.githubusercontent.com/st20193636/DryBeanDataset/main/DryBeanDataset/Dry_Bean_Dataset.xlsx |
| **`cifar10`** | CIFAR-10 Vision + DINOv2 ViT-S/14 L2<br>*(60,000 × 384, 10 classes)* | [../data/processed/cifar10](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/processed/cifar10)<br>[../NACC-NEXTGEN/data/embeddings](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/NACC-NEXTGEN/data/embeddings) | Source: https://www.cs.toronto.edu/~kriz/cifar.html<br>Archive: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz<br>DINOv2 (`dinov2_vits14`): https://github.com/facebookresearch/dinov2 |
| **`unsw_nb15`** | UNSW-NB15 Cyber Intrusion<br>*(2,280,090 × 83, 2 / 10 classes)* | [../data/processed/unsw_nb15](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/processed/unsw_nb15) | Source: https://research.unsw.edu.au/projects/unsw-nb15-dataset<br>Features: https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/NUSW-NB15_features.csv<br>Full Flows: https://huggingface.co/datasets/Mouwiya/UNSW-NB15<br>Official Splits: https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15 |

---

## Linked 60-Dataset External Benchmark Suite (`DMSC / GLS`)

In addition to the 5 core large-scale datasets above, the updated `PARES-CLUST` evaluation links directly to the **60-dataset suite** (**47 real cohorts** + **13 synthetic generators**):

| Resource | Count / Scope | Local Workspace Link |
| :--- | :--- | :--- |
| **Uniform Dataset Loader** | `list_datasets()`, `load_dataset()` | [../data/loader.py](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/loader.py) |
| **60-Dataset Manifest** | 47 real cohorts metadata (`features.parquet` + `labels.csv`) | [../data/manifest.json](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/manifest.json) |
| **Real Cohorts Folder** | 47 omics (`p >> n`), clinical/tabular & large-N cohorts | [../data/cohorts](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/cohorts) |
| **Synthetic Generators** | 13 synthetic stress-test datasets (`synth_*`) | [../data/synthetic](file:///c:/Users/USER/OneDrive/Desktop/NACC%20Gaps/data/synthetic) |

---

## Zero Label Leakage Guarantee

Ground-truth arrays (`y.npy`, `y_attack.npy`) remain strictly isolated from scaling, feature gating/selection (`DeGSA-FS`), cluster cardinality estimation (`SR-K`), base view generation (`PF-Views`), Stage-B validation routing, and `SR-ABGC` consensus fitting. Labels are read exclusively post-hoc via `load_ground_truth_labels()`.
