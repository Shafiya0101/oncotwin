import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

import fm_ablation as fa  # noqa: E402


def _make(tmp, cohort, n=150, seed=0):
    rng = np.random.default_rng(seed)
    prefix = "LUNG1-" if cohort == "lung1" else "R01-"
    ids = [f"{prefix}{i:03d}" for i in range(1, n + 1)]
    latent = rng.normal(size=(n, 3))
    risk = 1.1 * latent[:, 0]
    t = rng.exponential(scale=800 * np.exp(-risk))
    c = rng.exponential(scale=1600, size=n)
    time, ev = np.minimum(t, c).round(1) + 1, (t <= c).astype(int)
    fm = pd.DataFrame(latent @ rng.normal(size=(3, 60)) + 0.6 * rng.normal(size=(n, 60)),
                      columns=[f"pred_{k}" for k in range(60)])
    fm.insert(0, "PatientID", ids)
    fm["survival"] = ev                                         # an outcome column that must never be used
    rad = pd.DataFrame({"PatientID": ids, "oncotwin_volume_cm3": rng.lognormal(3, 1, n),
                        "oncotwin_sphericity": rng.normal(size=n), "qa_mask_voxels": 100})
    base = {"PatientID": ids, "time_days": time, "event": ev, "age": rng.integers(45, 85, n).astype(float)}
    if cohort == "lung1":
        clin = pd.DataFrame({**base, "sex": rng.choice(["male", "female"], n), "t_stage": rng.choice(["T1", "T2"], n),
                             "n_stage": rng.choice(["N0", "N1"], n), "m_stage": "M0",
                             "overall_stage": rng.choice(["I", "II", "IIIa"], n), "histology": rng.choice(["a", "b"], n)})
    else:
        clin = pd.DataFrame({**base, "time_dates": time, "time_check": rng.choice(["ok", "mismatch", "unchecked"], n, p=[.4, .1, .5]),
                             "sex": rng.choice(["male", "female"], n), "smoking": rng.choice(["never", "former"], n),
                             "histology": rng.choice(["a", "b"], n), "path_t": rng.choice(["t1", "t2"], n),
                             "path_n": rng.choice(["n0", "n1"], n), "grade": rng.choice(["g1", "g2"], n),
                             "egfr": rng.choice(["wt", "mut"], n), "kras": rng.choice(["wt", "mut"], n), "alk": rng.choice(["wt", "unknown"], n)})
        pd.DataFrame({"PatientID": ids, "sig_a": rng.normal(size=n), "sig_b": rng.normal(size=n)}).to_csv(tmp / "omics.csv", index=False)
    clin.to_csv(tmp / "clinical.csv", index=False)
    rad.to_csv(tmp / "radiomics.csv", index=False)
    fm.to_csv(tmp / "fm.csv", index=False)
    return ids


def _args(tmp, cohort, out, *extra):
    a = ["--cohort", cohort, "--clinical", str(tmp / "clinical.csv"), "--radiomics", str(tmp / "radiomics.csv"),
         "--fm", str(tmp / "fm.csv"), "--out", str(out), "--repeats", "2", "--bootstrap", "40", "--pca", "3"]
    if cohort == "radio":
        a += ["--omics", str(tmp / "omics.csv")]
    return a + list(extra)


def test_lung1_runs_finds_signal_never_uses_outcome_column_and_reuses_frozen_splits(tmp_path):
    _make(tmp_path, "lung1")
    out = tmp_path / "o1"
    fa.main(_args(tmp_path, "lung1", out, "--permutations", "2", "--perm-repeats", "1"))
    res = json.loads((out / "results.json").read_text())
    models = res["bootstrap"]["models"]
    assert {"volume", "clinical", "handcrafted", "fm", "clinical+fm"} <= set(models)
    assert models["fm"]["c"] > 0.6 and models["fm"]["c"] > models["volume"]["c"]       # the latent signal is found
    assert set(res["permutation"]) == set(models)
    sp = pd.read_csv(out / "splits.csv")
    assert list(sp.columns) == ["PatientID", "repeat_0", "repeat_1"] and len(sp) == 150
    assert "survival" not in pd.read_csv(out / "oof_predictions.csv").columns
    out2 = tmp_path / "o2"                                    # second run reads the same frozen splits -> identical numbers
    fa.main(_args(tmp_path, "lung1", out2, "--splits-file", str(out / "splits.csv")))
    res2 = json.loads((out2 / "results.json").read_text())
    assert res2["bootstrap"]["models"]["fm"]["c"] == models["fm"]["c"]


def test_radio_has_omics_models_and_single_lesion_restriction(tmp_path):
    ids = _make(tmp_path, "radio", n=140, seed=3)
    out = tmp_path / "r1"
    fa.main(_args(tmp_path, "radio", out))
    models = json.loads((out / "results.json").read_text())["bootstrap"]["models"]
    assert {"omics", "clinical+omics", "clinical+fm+omics"} <= set(models)
    pd.DataFrame({"PatientID": ids, "n_components": [1 if i % 2 else 3 for i in range(140)]}).to_csv(tmp_path / "cen.csv", index=False)
    out2 = tmp_path / "r2"
    fa.main(_args(tmp_path, "radio", out2, "--centroids", str(tmp_path / "cen.csv"), "--max-components", "1"))
    assert json.loads((out2 / "results.json").read_text())["config"]["n_patients"] == 70
    out3 = tmp_path / "r3"
    fa.main(_args(tmp_path, "radio", out3, "--exclude-inconsistent"))
    n3 = json.loads((out3 / "results.json").read_text())["config"]["n_patients"]
    assert n3 < 140
