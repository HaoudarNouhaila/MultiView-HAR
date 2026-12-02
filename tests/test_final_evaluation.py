"""Tests of the statistical tests, of the campaign analysis, of the final evaluation (Phase 11) and of the final
analysis (Phase 12), on synthetic data (the real test set is never used by the tests)."""

import copy
import itertools
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from multiview_har.campaign import Campaign
from multiview_har.campaign_analysis import experiment_summary, frozen_selection, verify_campaign
from multiview_har.final_analysis import analyse as final_analysis
from multiview_har.final_evaluation import MARKER, fit_b01, prepare_campaign, reproduction_check, run_final_evaluation
from multiview_har.stats import (bootstrap_mean_ci, friedman_test, holm, permutation_mean_difference, spearman_exact,
                                 wilcoxon_signed_rank_exact)

from test_pipeline import fake_arrays

TINY = {"optimizer": "adamw", "batch_size": 16, "max_epochs": 2, "patience": 2, "grad_clip_norm": 1.0}


# --- Statistical tests ------------------------------------------------------------------------------------


def test_wilcoxon_matches_scipy_and_has_the_expected_minimum():
    rng = np.random.default_rng(3)
    for _ in range(5):
        d = rng.normal(0.01, 0.03, 9)
        assert wilcoxon_signed_rank_exact(d)["p_value"] == pytest.approx(scipy_stats.wilcoxon(d, method="exact").pvalue)
    assert wilcoxon_signed_rank_exact(np.arange(1, 10) / 100)["p_value"] == pytest.approx(2 / 512)
    assert wilcoxon_signed_rank_exact([0.0, 0.0])["p_value"] == 1.0


def test_friedman_statistic_matches_scipy():
    scores = np.random.default_rng(4).normal(size=(3, 10))
    result = friedman_test(scores, n_permutations=2_000)
    reference = scipy_stats.friedmanchisquare(*scores.T)
    assert result["statistic"] == pytest.approx(reference.statistic)
    assert result["p_chi2"] == pytest.approx(reference.pvalue)
    assert 0 < result["p_permutation"] <= 1 and 0 <= result["kendall_w"] <= 1


def test_spearman_exact_by_brute_force_and_holm():
    x, y = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0]), np.array([2.0, 1.0, 4.0, 3.0, 6.0, 5.0])
    rho = scipy_stats.spearmanr(x, y).statistic
    null = [scipy_stats.spearmanr(x, np.array(p)).statistic for p in itertools.permutations(y)]
    result = spearman_exact(x, y)
    assert result["rho"] == pytest.approx(rho)
    assert result["p_value"] == pytest.approx(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert permutation_mean_difference([1, 2, 3], [0, 0, 0])["p_value"] == pytest.approx(2 / 20)
    low, high = bootstrap_mean_ci(np.arange(10.0))
    assert low < 4.5 < high


def test_reproduction_check_accepts_only_numerical_differences():
    rng = np.random.default_rng(5)
    stored = rng.dirichlet(np.ones(6), size=200)
    assert reproduction_check(stored, stored) == {"windows_with_different_class": 0, "max_gap_of_changed_windows": 0.0,
                                                  "max_probability_difference": 0.0, "passed": True}
    assert reproduction_check(stored + 1e-6, stored)["passed"]                  # CPU / GPU rounding
    tie = stored.copy()
    tie[0] = [0.4, 0.4 - 1e-5, 0.1, 0.05, 0.03, 0.02 + 1e-5]                     # ambiguous window in the campaign
    recomputed = tie.copy()
    recomputed[0, :2] = [0.4 - 1e-5, 0.4]                                        # class changes by 2e-5
    result = reproduction_check(recomputed, tie)
    assert result["passed"] and result["windows_with_different_class"] == 1
    clear = stored.copy()
    clear[1] = [0.7, 0.1, 0.1, 0.05, 0.03, 0.02]
    flipped = clear.copy()
    flipped[1, :2] = [0.1, 0.7]
    assert not reproduction_check(flipped, clear)["passed"]                     # real disagreement
    shifted = reproduction_check(stored + 1e-3, stored)                         # same decisions: reported only
    assert shifted["passed"] and shifted["max_probability_difference"] == pytest.approx(1e-3)


# --- Campaign analysis, final evaluation and final analysis ---------------------------------------------


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    """Small complete campaign (E01, E02, E09; default grid and seeds) evaluated once on the synthetic test set."""
    base = tmp_path_factory.mktemp("phase11")
    arrays = fake_arrays()
    campaign = Campaign(arrays, base / "campaign", device="cpu", experiment_ids=["E01", "E02", "E09"],
                        fixed_settings=TINY, log=lambda *_: None)
    campaign.run()
    summary = experiment_summary(campaign)
    frozen = frozen_selection(campaign, summary)
    _, score, _ = fit_b01(frozen, arrays)
    frozen["b01"]["validation_macro_f1"] = score  # synthetic data: B01 reference of this data set
    # Google Drive download of the campaign folder (zip with a 'campaign/' prefix), as for the real evaluation
    drive_zip = shutil.make_archive(str(base / "campaign-drive"), "zip", root_dir=base, base_dir="campaign")
    root = prepare_campaign([drive_zip], base / "campaign_checkpoints")
    result = run_final_evaluation(root, base / "phase11", device="cpu", threads=1, arrays=arrays, frozen=frozen, repeats=1)
    return {"base": base, "arrays": arrays, "campaign": campaign, "summary": summary, "frozen": frozen, "result": result,
            "root": root}


def test_campaign_verification_passes_on_a_consistent_campaign(evaluated):
    campaign, arrays = evaluated["campaign"], evaluated["arrays"]
    checks = verify_campaign(campaign, arrays["validation_labels"], arrays["validation_subjects"])
    passed = checks.set_index("check")["passed"]
    # count (202 executions) and GPU checks concern the real campaign; every consistency check passes here
    assert passed.drop(["executions completed", "environment (GPU, committed code)",
                        "same training code for every run"]).all()
    assert not passed["environment (GPU, committed code)"]           # CPU run: detected


def test_final_evaluation_runs_once_after_validation_checks(evaluated):
    base, result = evaluated["base"], evaluated["result"]
    assert (base / "phase11" / MARKER).exists() and (base / "phase11.zip").exists()
    assert result["checkpoints"]["passed"].all() and len(result["checkpoints"]) == 6 + 3  # 6 runs + 3 late fusions
    assert (result["checkpoints"]["windows_with_different_class"] == 0).all()        # same hardware: identical
    root = evaluated["root"]
    assert len(list(root.glob("*/main/seed*/checkpoint_best.pt"))) == 6               # main runs only
    assert not list(root.glob("*/search/*/checkpoint_best.pt"))
    runs = result["runs"]
    assert sorted(runs["experiment"].unique()) == ["B01", "E01", "E02", "E09"]
    assert (runs.groupby("experiment").size().drop("B01") == 3).all()
    late = runs[runs["experiment"] == "E09"].set_index("seed")
    weights = {int(s): r["weight_accelerometer"] for s, r in evaluated["frozen"]["experiments"]["E09"]["seeds"].items()}
    assert late["weight_accelerometer"].to_dict() == weights          # frozen weights, not re-chosen on the test
    costs = result["costs"].set_index("experiment")["milliseconds_per_window"]
    assert costs["E09"] == pytest.approx(costs["E01"] + costs["E02"]) and costs["B01"] > 0
    with pytest.raises(RuntimeError, match="only once"):
        run_final_evaluation(evaluated["root"], base / "phase11", device="cpu", arrays=evaluated["arrays"],
                             frozen=evaluated["frozen"])


def test_final_evaluation_stops_before_the_test_if_decisions_do_not_match(evaluated, tmp_path):
    frozen = copy.deepcopy(evaluated["frozen"])
    frozen["experiments"]["E01"]["seeds"]["0"]["best_epoch"] += 1
    with pytest.raises(RuntimeError, match="do not match"):
        run_final_evaluation(evaluated["base"] / "campaign", tmp_path / "out", device="cpu",
                             arrays=evaluated["arrays"], frozen=frozen)
    assert not (tmp_path / "out" / "test_predictions").exists()
    (tmp_path / "foreign").mkdir()
    (tmp_path / "foreign" / "notes.txt").write_text("user file")
    with pytest.raises(FileExistsError):
        run_final_evaluation(evaluated["base"] / "campaign", tmp_path / "foreign", device="cpu",
                             arrays=evaluated["arrays"], frozen=evaluated["frozen"])


def test_final_analysis_follows_the_frozen_plan(evaluated, tmp_path):
    result = final_analysis(evaluated["base"] / "phase11.zip", tmp_path / "work", frozen=evaluated["frozen"],
                            validation=evaluated["summary"], tables_11=tmp_path / "t11", tables_12=tmp_path / "t12",
                            figures=tmp_path / "fig")
    tests = result["comparisons"]
    assert {"H1", "B01 (secondary)"} <= set(tests["family"])
    assert ((tests["p_value"] > 0) & (tests["p_value"] <= 1) & (tests["p_holm"] >= tests["p_value"])).all()
    h1 = tests[tests["family"] == "H1"].iloc[0]
    assert (h1["model_a"], h1["model_b"]) == ("E01", "E02") and h1["n"] <= 3  # 3 synthetic test participants
    summary = result["summary"].set_index("experiment")
    assert summary.loc["E01", "seeds"] == 3 and np.isfinite(summary.loc["E01", "validation_minus_test"])
    assert (tmp_path / "fig" / "cost_vs_performance.png").exists()
    assert json.loads(json.dumps(evaluated["frozen"]))["test_set"].startswith("official")
