"""Standalone verification tests for the self-contained PARES-CLUST project."""

from __future__ import annotations

import sys
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def test_project_root_and_paths() -> None:
    from pares_clust import get_project_root, load_global_config

    assert get_project_root().resolve() == PROJECT_ROOT.resolve()
    gcfg = load_global_config()
    assert gcfg["project"]["algorithm_name"] == "PARES-CLUST"
    assert gcfg["project"]["data_root"] == "../NACC Gaps/data/processed"
    assert gcfg["project"]["nextgen_embeddings_root"] == "../NACC Gaps/NACC-NEXTGEN/data/embeddings"
    assert str(PROJECT_ROOT.name).lower() == "pares-clust"
    assert not (PROJECT_ROOT / "data" / "processed").exists()
    assert not (PROJECT_ROOT / "data" / "embeddings").exists()
    assert (PROJECT_ROOT / "data" / "README.md").exists()
    assert (PROJECT_ROOT / "data" / "dataset_links.json").exists()


def test_all_five_bundled_datasets_load_unlabeled() -> None:
    from pares_clust import load_unsupervised_dataset

    expected = {
        "har": (10299, 561, "X"),
        "covertype": (581012, 54, "X"),
        "dry_bean": (13611, 16, "X"),
        "cifar10": (60000, 384, "X_dinov2_l2"),
        "unsw_nb15": (2280090, 83, "X"),
    }
    for ds_id, (n_tot, dims, rep) in expected.items():
        view = load_unsupervised_dataset(ds_id, role="stage_a_dev", max_rows=300, seed=42)
        assert view.total_rows == n_tot
        assert view.representation == rep
        assert view.X.shape == (300, dims)
        assert len(view.continuous_indices) > 0


def test_end_to_end_fit_and_predict_dry_bean() -> None:
    from pares_clust import (
        compute_external_metrics,
        fit_pares_clust,
        load_ground_truth_labels,
        load_unsupervised_dataset,
    )

    dev = load_unsupervised_dataset("dry_bean", role="stage_a_dev", max_rows=600, seed=42)
    val = load_unsupervised_dataset("dry_bean", role="stage_b_val", max_rows=600, seed=42)
    test = load_unsupervised_dataset("dry_bean", role="subset", max_rows=1000, seed=42)

    model = fit_pares_clust(
        dataset_id="dry_bean",
        X_dev=dev.X,
        X_val=val.X,
        continuous_indices=dev.continuous_indices,
        categorical_groups=dev.categorical_groups,
        k_range=(2, 10),
        opt_budget=24,
        pop_size=8,
        n_views=4,
        seed=42,
    )
    assert 2 <= model.chosen_k <= 10
    assert int(model.feature_mask.sum()) >= 4

    pred = model.predict(test.X, seed=42, n_views=4)
    assert len(pred["labels"]) == len(test.X)
    assert pred["mode"] in {"stabilized_single", "sr_abgc_consensus"}

    y_true = load_ground_truth_labels("dry_bean", sample_indices=test.sample_indices)
    ext = compute_external_metrics(y_true, pred["labels"])
    assert ext["ari"] > 0.25
    assert ext["nmi"] > 0.35


def test_reports_and_extracted_tables_exist() -> None:
    required = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "docs" / "ARCHITECTURE.md",
        PROJECT_ROOT / "results" / "tables" / "pares_clean_5datasets_only.csv",
        PROJECT_ROOT / "results" / "tables" / "pares_stage_abc_5datasets.csv",
        PROJECT_ROOT / "results" / "tables" / "pares_fullscale_validation.csv",
        PROJECT_ROOT / "results" / "tables" / "pares_cross_dataset_scorecard.csv",
        PROJECT_ROOT / "results" / "ablations" / "pares_ablations_A_to_K4.csv",
        PROJECT_ROOT / "reports" / "PARES_CLUST_Final_5Dataset_Report.pdf",
    ]
    for path in required:
        assert path.exists(), f"Missing artifact: {path}"

    reader = PdfReader(str(PROJECT_ROOT / "reports" / "PARES_CLUST_Final_5Dataset_Report.pdf"))
    assert len(reader.pages) == 3
    for i, page in enumerate(reader.pages):
        assert len(page.extract_text().strip()) > 500, f"Page {i + 1} too short"
