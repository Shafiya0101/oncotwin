import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "src"))

import build_radiogenomics_tables as brt  # noqa: E402
import multimodal_ablation as mm  # noqa: E402
from oncotwin.dicom_seg import seg_to_mask  # noqa: E402


def _fake_seg(frames, rows=4, cols=5, seg_numbers=None, ipps=None):
    arr = np.zeros((len(frames), rows, cols), np.uint8)
    pffg = []
    for i, fr in enumerate(frames):
        arr[i] = fr
        pffg.append(SimpleNamespace(
            SegmentIdentificationSequence=[SimpleNamespace(ReferencedSegmentNumber=(seg_numbers or [1] * len(frames))[i])],
            PlanePositionSequence=[SimpleNamespace(ImagePositionPatient=ipps[i])]))
    return SimpleNamespace(pixel_array=arr, PerFrameFunctionalGroupsSequence=pffg, SegmentationType="BINARY")


def test_seg_to_mask_places_frames_on_the_right_slices():
    f1 = np.zeros((4, 5), np.uint8); f1[1:3, 1:4] = 1
    f2 = np.zeros((4, 5), np.uint8); f2[0, 0] = 1
    # CT grid: z index = ipp z / 2.5 ; x,y index = ipp x,y (1 mm voxels)
    locate = lambda ipp: (ipp[0], ipp[1], ipp[2] / 2.5)
    seg = _fake_seg([f1, f2], ipps=[[0, 0, 5.0], [0, 0, 10.0]])
    mask, info = seg_to_mask(seg, (6, 4, 5), locate)
    assert mask.shape == (6, 4, 5)
    assert mask[2].sum() == 6 and mask[4].sum() == 1 and mask.sum() == 7
    assert info["frames_used"] == 2 and info["frames_skipped"] == 0


def test_seg_to_mask_skips_frames_outside_ct_and_filters_segments():
    f = np.ones((4, 5), np.uint8)
    locate = lambda ipp: (ipp[0], ipp[1], ipp[2])
    seg = _fake_seg([f, f, f], seg_numbers=[1, 2, 1], ipps=[[0, 0, 1], [0, 0, 2], [0, 0, 99]])
    mask, info = seg_to_mask(seg, (5, 4, 5), locate, segment=1)
    assert mask.sum() == 20 and info["frames_skipped"] == 1
    assert sorted(info["segments"]) == [1, 2]


def _mock_clinical(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        pid = f"R01-{i + 1:03d}"
        ct = pd.Timestamp("1995-03-01") + pd.Timedelta(days=int(rng.integers(0, 2000)))
        gap = int(rng.integers(3, 40))
        surgery = ct + pd.Timedelta(days=gap)
        t = int(rng.integers(100, 2500))
        dead = rng.random() < 0.5
        end = surgery + pd.Timedelta(days=t)
        fmtd = lambda x: f"{x.month}/{x.day}/{x.year}"
        rows.append({
            "Case ID": pid, "Patient affiliation": "Stanford", "Age at Histological Diagnosis": int(rng.integers(40, 85)),
            "Gender": rng.choice(["Male", "Female"]), "Smoking status": rng.choice(["Nonsmoker", "Former", "Current"]),
            "Histology ": rng.choice(["Adenocarcinoma", "Squamous cell carcinoma"]),
            "Pathological T stage": rng.choice(["T1a", "T2a", "Not Collected"]),
            "Pathological N stage": rng.choice(["N0", "N1", "Not Collected"]),
            "Histopathological Grade": rng.choice(["G1", "G2", "Not Collected"]),
            "EGFR mutation status": rng.choice(["Wildtype", "Mutant", "Unknown"]),
            "KRAS mutation status": rng.choice(["Wildtype", "Mutant", "Unknown"]),
            "ALK translocation status": rng.choice(["Wildtype", "Unknown"]),
            "Survival Status": "Dead" if dead else "Alive",
            "Date of Last Known Alive": fmtd(end), "Date of Death": fmtd(end) if dead else np.nan,
            "Time to Death (days)": float(t) if dead else np.nan,
            "CT Date": fmtd(ct), "Days between CT and surgery": gap})
    return pd.DataFrame(rows)


def test_survival_time_is_measured_from_surgery():
    raw = _mock_clinical(40)
    out = brt.clinical_table(raw)
    assert out["time_days"].notna().all()
    # for dead patients the given 'Time to Death' is used; for alive patients time = last alive - surgery
    gap = raw["Days between CT and surgery"].to_numpy()
    for i in range(40):
        ct = pd.to_datetime(raw.loc[i, "CT Date"], format="%m/%d/%Y")
        last = pd.to_datetime(raw.loc[i, "Date of Last Known Alive"], format="%m/%d/%Y")
        assert out.loc[i, "time_days"] == (last - ct).days - gap[i]
    assert set(out.columns) >= {"PatientID", "time_days", "event", "age", "egfr", "kras", "cohort"}
    assert "not collected" not in set(out["path_t"])  # mapped to 'unknown'


def test_signature_scores_and_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    raw = _mock_clinical(130)
    clin = brt.clinical_table(raw)
    # build a survival signal driven by a proliferation signature and tumour volume
    prolif = rng.normal(size=130)
    vol = rng.normal(size=130)
    risk = 0.9 * prolif + 0.6 * vol
    t = rng.exponential(scale=800 * np.exp(-risk))
    c = rng.exponential(scale=1500, size=130)
    clin["time_days"] = np.minimum(t, c).round(1) + 1
    clin["event"] = (t <= c).astype(int)

    genes = ["MKI67", "PCNA", "TOP2A", "MCM2", "VEGFA", "SLC2A1", "AR", "JUN", "OTHER1", "OTHER2"]
    rna = pd.DataFrame({"gene": genes})
    for i, pid in enumerate(clin["PatientID"]):
        base = rng.normal(size=len(genes))
        base[:4] += prolif[i]
        rna[pid] = base
    rna.iloc[8, 1:5] = np.nan  # some missing values
    d = tmp_path / "rg"; d.mkdir()
    rna.to_csv(d / "GSE_test.txt.gz", sep="\t", index=False, compression="gzip")
    pd.DataFrame({"signature": ["proliferation"] * 4 + ["hypoxia"] * 2 + ["rsi_placeholder"] * 3,
                  "gene": ["MKI67", "PCNA", "TOP2A", "MCM2", "VEGFA", "SLC2A1", "AR", "JUN", "NOTAGENE"]}
                 ).to_csv(tmp_path / "sig.csv", index=False)
    om = brt.omics_table(d / "GSE_test.txt.gz", tmp_path / "sig.csv")
    assert list(om.columns) == ["PatientID", "sig_hypoxia", "sig_proliferation", "sig_rsi_placeholder"]
    assert np.corrcoef(om["sig_proliferation"], prolif)[0, 1] > 0.7

    clin.to_csv(d / "clinical.csv", index=False)
    om.to_csv(d / "omics.csv", index=False)
    pd.DataFrame({"PatientID": clin["PatientID"], "oncotwin_volume_cm3": vol,
                  "oncotwin_sphericity": rng.normal(size=130), "qa_mask_voxels": 100}).to_csv(d / "radiomics.csv", index=False)

    mm.main(["--dir", str(d), "--out", str(tmp_path / "out"), "--repeats", "2", "--bootstrap", "60",
             "--importance-repeats", "1"])
    res = pd.read_json(tmp_path / "out" / "results.json", typ="series")
    models = res["bootstrap"]["models"]
    assert set(models) == {"clinical", "omics", "clinical+omics", "imaging", "clinical+imaging", "clinical+imaging+omics"}
    # the omics and imaging blocks carry real signal in this simulation
    assert models["omics"]["c"] > 0.55 and models["imaging"]["c"] > 0.55
    assert (tmp_path / "out" / "RESULTS_radiogenomics.md").exists()

    mm.main(["--dir", str(d), "--out", str(tmp_path / "out2"), "--no-imaging", "--repeats", "1", "--bootstrap", "30",
             "--importance-repeats", "1", "--permutations", "4", "--perm-repeats", "1"])
    res2 = pd.read_json(tmp_path / "out2" / "results.json", typ="series")
    assert "imaging" not in res2["bootstrap"]["models"]
    perm = res2["permutation"]
    assert set(perm) == {"clinical", "omics", "clinical+omics"}
    assert all(0 < v["p_above"] <= 1 and 0 < v["p_below"] <= 1 for v in perm.values())


def test_inconsistent_time_records_are_flagged_and_can_be_excluded(tmp_path):
    raw = _mock_clinical(130)
    dead_idx = raw.index[raw["Survival Status"] == "Dead"][:3]
    raw.loc[dead_idx, "Time to Death (days)"] += 400          # contradict the dates
    clin = brt.clinical_table(raw)
    assert (clin["time_check"] == "mismatch").sum() == 3
    assert (clin["time_check"] == "unchecked").sum() == (raw["Survival Status"] == "Alive").sum()
    assert clin["time_dates"].notna().all()

    rng = np.random.default_rng(2)
    clin["time_days"] = rng.exponential(800, len(clin)).round(1) + 1
    clin["event"] = (rng.random(len(clin)) < 0.5).astype(int)
    d = tmp_path / "rg"; d.mkdir()
    clin.to_csv(d / "clinical.csv", index=False)
    pd.DataFrame({"PatientID": clin["PatientID"], "sig_a": rng.normal(size=len(clin))}).to_csv(d / "omics.csv", index=False)
    mm.main(["--dir", str(d), "--out", str(tmp_path / "o1"), "--no-imaging", "--repeats", "1", "--bootstrap", "20",
             "--importance-repeats", "1", "--exclude-inconsistent"])
    mm.main(["--dir", str(d), "--out", str(tmp_path / "o2"), "--no-imaging", "--repeats", "1", "--bootstrap", "20",
             "--importance-repeats", "1", "--time-source", "dates"])
    n1 = pd.read_json(tmp_path / "o1" / "results.json", typ="series")["config"]["n_patients"]
    n2 = pd.read_json(tmp_path / "o2" / "results.json", typ="series")["config"]["n_patients"]
    assert n1 == 127 and n2 == 130


def test_seg_with_segment_id_in_shared_group_and_without_any_id():
    f = np.ones((4, 5), np.uint8)
    locate = lambda ipp: (ipp[0], ipp[1], ipp[2])

    def build(shared_id, per_frame_id, n_segments):
        frames = []
        for z in (1, 2):
            g = SimpleNamespace(PlanePositionSequence=[SimpleNamespace(ImagePositionPatient=[0, 0, z])])
            if per_frame_id:
                g.SegmentIdentificationSequence = [SimpleNamespace(ReferencedSegmentNumber=1)]
            frames.append(g)
        shared = [SimpleNamespace(SegmentIdentificationSequence=[SimpleNamespace(ReferencedSegmentNumber=1)])] if shared_id else None
        ds = SimpleNamespace(pixel_array=np.stack([f, f]), PerFrameFunctionalGroupsSequence=frames,
                             SegmentationType="BINARY", SegmentSequence=[object()] * n_segments)
        if shared is not None:
            ds.SharedFunctionalGroupsSequence = shared
        return ds

    for ds in (build(True, False, 1), build(False, False, 1)):   # id in shared group; no id at all (one segment)
        mask, info = seg_to_mask(ds, (4, 4, 5), locate)
        assert mask.sum() == 40 and info["segments"] == [1]
    try:
        seg_to_mask(build(False, False, 2), (4, 4, 5), locate)   # ambiguous: must refuse, not guess
        assert False
    except ValueError:
        pass
