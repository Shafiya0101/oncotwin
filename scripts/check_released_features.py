#!/usr/bin/env python
"""Check the authors' released foundation-model features against our cohorts.

Does three things:
  1. PATIENT MAPPING: which of our patients have released features, which do not.
     The match is also validated on clinical fields (survival time / age / vital
     status), not only on the ID string.
  2. SEED POINTS: compares the released tumour coordinates (coordX/Y/Z) with our
     expert-contour centroids (data/real/centroids_<cohort>.csv, made by
     compute_centroids.py), under the four sign conventions, and lists patients
     whose seed point is far from our contour (e.g. several lesions).
  3. LEAKAGE GUARD: writes data/real/fm_features_<cohort>.csv containing ONLY the
     patient ID and the encoder feature columns (pred_0 ... pred_N). Outcome and
     clinical columns of the released file (e.g. 'survival') are dropped.

Usage (repo root, .venv active):
  python scripts/check_released_features.py --cohort lung1 --features C:\\Users\\...\\Downloads\\lung1.csv
  python scripts/check_released_features.py --cohort radio --features C:\\Users\\...\\Downloads\\radio.csv
"""
import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

ID_COL = {"lung1": ["PatientID"], "radio": ["Case ID", "PatientID"]}
OURS = {"lung1": "data/real/radiomics.csv", "radio": "data/real/radiogenomics/radiomics.csv"}
CLIN = {"lung1": "data/real/clinical.csv", "radio": "data/real/radiogenomics/clinical.csv"}
CENT = {"lung1": "data/real/centroids_lung1.csv", "radio": "data/real/centroids_radio.csv"}
FEATURE_RE = re.compile(r"pred_(\d+)")


def short(ids, n=15):
    ids = sorted(ids)
    return ", ".join(ids[:n]) + (f" ... (+{len(ids) - n} more)" if len(ids) > n else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=["lung1", "radio"], required=True)
    ap.add_argument("--features", required=True, help="the released lung1.csv / radio.csv")
    ap.add_argument("--ours", default=None)
    ap.add_argument("--clinical", default=None)
    ap.add_argument("--centroids", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    c = a.cohort

    rel = pd.read_csv(a.features, low_memory=False)
    idc = next((x for x in ID_COL[c] if x in rel.columns), None)
    if idc is None:
        raise SystemExit(f"No ID column found; looked for {ID_COL[c]}. Columns start with {list(rel.columns[:10])}")
    feat = sorted((x for x in rel.columns if FEATURE_RE.fullmatch(str(x))), key=lambda x: int(FEATURE_RE.fullmatch(x).group(1)))
    other = [x for x in rel.columns if x not in feat]
    print(f"Released file: {len(rel)} rows, ID column '{idc}', {len(feat)} feature columns (pred_*)")
    if len(feat) != 4096:
        print(f"  WARNING: the foundation-model feature vector is expected to have 4096 values; found {len(feat)}. "
              "If this is 1 or 2, these are PREDICTIONS, not features: do not use them.")
    dup = rel[idc][rel[idc].duplicated()].unique()
    print(f"  duplicated IDs: {len(dup)}" + (f" ({short(dup)})" if len(dup) else ""))
    fv = rel[feat].apply(pd.to_numeric, errors="coerce")
    print(f"  NaN feature values: {int(fv.isna().sum().sum())} | constant columns: {int((fv.std() == 0).sum())} | "
          f"mean of column means {fv.mean().mean():.3f}, mean of column SDs {fv.std().mean():.3f}")
    print(f"  Non-feature columns (NEVER used for modelling): {len(other)}")
    risky = [x for x in other if re.search(r"surviv|event|dead|status|death|label|duration", str(x), re.I)]
    print(f"  outcome-like columns to ignore: {risky}")

    # ---- 1. patient mapping ----
    ours = pd.read_csv(a.ours or OURS[c])
    ours_ids, rel_ids = set(ours["PatientID"].astype(str)), set(rel[idc].astype(str))
    both = ours_ids & rel_ids
    print(f"\n[1] PATIENT MAPPING (our analysed cohort: {len(ours_ids)} patients)")
    print(f"  our patients WITH released features: {len(both)} of {len(ours_ids)}")
    print(f"  our patients MISSING from the release: {len(ours_ids - rel_ids)}  {short(ours_ids - rel_ids)}")
    print(f"  released patients not in our cohort: {len(rel_ids - ours_ids)}  {short(rel_ids - ours_ids)}")

    clin = pd.read_csv(a.clinical or CLIN[c])
    clin["PatientID"] = clin["PatientID"].astype(str)
    r2 = rel.assign(PatientID=rel[idc].astype(str)).drop_duplicates("PatientID")
    m = r2.merge(clin, on="PatientID", suffixes=("_rel", "_our"))
    if c == "lung1" and {"Survival.time", "time_days"} <= set(m.columns):
        ok = (m["Survival.time"].astype(float) - m["time_days"].astype(float)).abs() < 0.5
        print(f"  validation: survival time identical in released file and our table for {int(ok.sum())} of {len(m)} patients")
    if c == "radio":
        if {"Age at Histological Diagnosis", "age"} <= set(m.columns):
            ok = (pd.to_numeric(m["Age at Histological Diagnosis"], errors="coerce") - m["age"]).abs() < 0.5
            print(f"  validation: age identical for {int(ok.sum())} of {len(m)} patients")
        if {"Survival Status", "event"} <= set(m.columns):
            ev = m["Survival Status"].astype(str).str.strip().str.lower().eq("dead").astype(int)
            print(f"  validation: vital status identical for {int((ev == m['event']).sum())} of {len(m)} patients")

    # ---- 2. seed points ----
    print("\n[2] SEED POINTS")
    xyz = ["coordX", "coordY", "coordZ"]
    if not set(xyz) <= set(rel.columns):
        print(f"  released file has no {xyz} columns; nothing to compare")
    else:
        print(f"  released coordinates: X {rel['coordX'].min():.0f}..{rel['coordX'].max():.0f}, "
              f"Y {rel['coordY'].min():.0f}..{rel['coordY'].max():.0f}, Z {rel['coordZ'].min():.0f}..{rel['coordZ'].max():.0f} mm")
        cpath = Path(a.centroids or CENT[c])
        if not cpath.exists():
            print(f"  our centroid file {cpath} not found: run compute_centroids.py first")
        else:
            cen = pd.read_csv(cpath)
            cen["PatientID"] = cen["PatientID"].astype(str)
            j = r2[["PatientID"] + xyz].merge(cen, on="PatientID")
            print(f"  patients with both a released seed point and our centroid: {len(j)}")
            if len(j) >= 1:
                best = None
                for which in ("union", "largest"):
                    ours_xyz = j[[f"{which}_x", f"{which}_y", f"{which}_z"]].to_numpy(float)
                    rel_xyz = j[xyz].to_numpy(float)
                    for sx, sy, sz in itertools.product((1, -1), repeat=3):
                        d = np.linalg.norm(ours_xyz * np.array([sx, sy, sz]) - rel_xyz, axis=1)
                        print(f"    {which:7s} centroid, signs ({sx:+d},{sy:+d},{sz:+d}): median distance {np.median(d):7.1f} mm")
                        if best is None or np.median(d) < best[0]:
                            best = (np.median(d), which, (sx, sy, sz), d)
                med, which, signs, d = best
                print(f"  BEST MATCH: {which} centroid with signs {signs}: median {med:.1f} mm, "
                      f"90th percentile {np.percentile(d, 90):.1f} mm, max {d.max():.1f} mm")
                far = j.assign(dist_mm=d)[d > 10]
                print(f"  patients whose released seed point is >10 mm from our centroid: {len(far)}"
                      + (f"  ({short(far['PatientID'])})" if len(far) else ""))
                if len(far) and "n_components" in far:
                    print("    their number of separate lesions in our mask:", dict(zip(far["PatientID"].head(15), far["n_components"].head(15))))

    # ---- 3. clean feature file ----
    out = Path(a.out or f"data/real/fm_features_{c}.csv")
    clean = pd.concat([r2["PatientID"].reset_index(drop=True), r2[feat].apply(pd.to_numeric, errors="coerce").astype("float32").reset_index(drop=True)], axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False)
    print(f"\n[3] LEAKAGE GUARD: wrote {out}: {clean.shape[0]} patients x {len(feat)} encoder features, ID column 'PatientID', "
          f"no outcome or clinical columns.")


if __name__ == "__main__":
    main()
