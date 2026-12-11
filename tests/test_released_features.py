import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_released_features as crf  # noqa: E402


def test_mapping_seed_convention_and_clean_output(tmp_path, capsys=None):
    rng = np.random.default_rng(0)
    ids = [f"LUNG1-{i:03d}" for i in range(1, 31)]
    centroid = rng.normal(size=(30, 3)) * 50
    rel = pd.DataFrame({"PatientID": ids, "Survival.time": rng.integers(100, 2000, 30).astype(float),
                        "coordX": -centroid[:, 0], "coordY": -centroid[:, 1], "coordZ": centroid[:, 2],   # x,y flipped
                        "survival": rng.integers(0, 2, 30)})
    for k in range(16):
        rel[f"pred_{k}"] = rng.normal(size=30)
    rel = rel.iloc[:28]                                           # two of our patients are missing from the release
    rel.to_csv(tmp_path / "rel.csv", index=False)
    pd.DataFrame({"PatientID": ids}).to_csv(tmp_path / "ours.csv", index=False)
    pd.DataFrame({"PatientID": ids, "time_days": rel["Survival.time"].reindex(range(30)).fillna(5.0)}).to_csv(tmp_path / "clin.csv", index=False)
    pd.DataFrame({"PatientID": ids, "union_x": centroid[:, 0], "union_y": centroid[:, 1], "union_z": centroid[:, 2],
                  "largest_x": centroid[:, 0], "largest_y": centroid[:, 1], "largest_z": centroid[:, 2],
                  "n_components": 1}).to_csv(tmp_path / "cen.csv", index=False)
    crf.main(["--cohort", "lung1", "--features", str(tmp_path / "rel.csv"), "--ours", str(tmp_path / "ours.csv"),
              "--clinical", str(tmp_path / "clin.csv"), "--centroids", str(tmp_path / "cen.csv"),
              "--out", str(tmp_path / "clean.csv")])
    clean = pd.read_csv(tmp_path / "clean.csv")
    assert list(clean.columns) == ["PatientID"] + [f"pred_{k}" for k in range(16)]      # no outcome / clinical columns
    assert len(clean) == 28 and "survival" not in clean.columns and "Survival.time" not in clean.columns
