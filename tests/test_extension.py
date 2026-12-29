"""Smoke tests for analysis/extension on fake data (LLM calls use the built-in mock, so they are free)."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("sksurv"); pytest.importorskip("shap"); pytest.importorskip("lime")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "analysis"), str(ROOT / "analysis/extension"), str(ROOT / "src")]
import test_fm_ablation as T  # noqa: E402
import fm_ablation as fa  # noqa: E402
import tree_models, explain_shap_lime, llm_survival, llm_forecast, late_fusion  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("ext")
    T._make(d, "lung1", n=120, seed=0)
    base = ["--cohort", "lung1", "--clinical", str(d / "clinical.csv"), "--radiomics", str(d / "radiomics.csv"), "--fm", str(d / "fm.csv")]
    fa.main(base + ["--out", str(d / "fm"), "--repeats", "2", "--bootstrap", "30", "--pca", "3"])
    return d, base + ["--fm-dir", str(d / "fm"), "--pca", "3", "--bootstrap", "30"]


def test_tree_models(env):
    d, b = env
    tree_models.main(b + ["--models", "tree", "rsf", "--blocks", "volume", "clinical+volume", "--out", str(d / "m"), "--n-jobs", "1"])
    assert (d / "m/RESULTS_models_lung1.md").exists()


def test_explain(env):
    d, b = env
    explain_shap_lime.main(b + ["--model", "cox", "--per-fold", "3", "--lime-samples", "200", "--out", str(d / "x")])
    assert (d / "x/global_importance.csv").exists()


def test_llm_survival_mock(env):
    d, b = env
    llm_survival.main(b + ["--mock", "--out", str(d / "l")])
    assert (d / "l/RESULTS_llm_survival.md").exists()
    assert "LUNG1" not in (d / "l/example_prompt.txt").read_text()      # identifiers are never sent


def test_forecast_mock(tmp_path):
    llm_forecast.main(["--mock", "--limit", "5", "--bootstrap", "20", "--out", str(tmp_path)])
    assert (tmp_path / "RESULTS_llm_forecast.md").exists()


def test_late_fusion(env):
    d, b = env
    late_fusion.main(b + ["--combos", "clinical+fm", "--repeats", "1", "--out", str(d / "lf")])
    assert (d / "lf/RESULTS_late_fusion.md").exists()
