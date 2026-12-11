import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import compute_centroids as cc  # noqa: E402


def _to_physical(idx):  # spacing (1, 2, 3) mm, origin (10, 20, 30): index (x, y, z) -> mm
    return (10 + 1.0 * idx[0], 20 + 2.0 * idx[1], 30 + 3.0 * idx[2])


def test_single_blob_centroid_in_physical_mm():
    mask = np.zeros((10, 10, 10), bool)
    mask[2:5, 3:7, 4:8] = True                      # z 2..4, y 3..6, x 4..7
    r = cc.centroid_summary(mask, _to_physical)
    assert r["n_components"] == 1 and r["voxels"] == mask.sum()
    assert np.isclose(r["union_x"], 10 + 5.5) and np.isclose(r["union_y"], 20 + 2 * 4.5)
    assert np.isclose(r["union_z"], 30 + 3 * 3.0)
    assert r["union_x"] == r["largest_x"] and r["union_z"] == r["largest_z"]


def test_two_lesions_union_centroid_falls_between_but_largest_is_inside_the_big_one():
    mask = np.zeros((10, 10, 30), bool)
    mask[4:7, 4:7, 2:6] = True                      # big lesion, 36 voxels
    mask[4:5, 4:5, 25:26] = True                    # small lesion far away, 1 voxel
    r = cc.centroid_summary(mask, _to_physical)
    assert r["n_components"] == 2 and r["largest_voxels"] == 36
    assert 10 + 25 > r["union_x"] > 10 + 2          # union centroid is pulled towards the small lesion
    assert abs(r["largest_x"] - (10 + 3.5)) < 1e-9  # largest component centroid stays in the big lesion


def test_empty_mask_is_rejected():
    try:
        cc.centroid_summary(np.zeros((4, 4, 4), bool), _to_physical)
        assert False
    except ValueError:
        pass
