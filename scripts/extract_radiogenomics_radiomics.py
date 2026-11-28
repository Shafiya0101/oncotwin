#!/usr/bin/env python
"""Radiomics for TCIA NSCLC Radiogenomics -> data/real/radiogenomics/radiomics.csv

Per patient: download the DICOM SEG (expert tumour segmentation), read which CT
series it references, download that CT series, build the mask on the CT grid,
extract the same 8 features as for Lung1, then DELETE the downloaded scans.
Resumable; failures are logged and the run continues.

Usage (repo root, .venv active):
  python scripts/extract_radiogenomics_radiomics.py --limit 3     # quick test
  python scripts/extract_radiogenomics_radiomics.py               # all patients with SEG and RNA-seq

By default only patients present in data/real/radiogenomics/omics.csv are
processed (run build_radiogenomics_tables.py first). Use --all for every
patient with a SEG.
"""
import argparse
import csv
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_cohort_radiomics import DOWNLOAD_DIR, download, list_series, load_ct, own_features, read_done  # noqa: E402
from oncotwin.dicom_seg import seg_to_mask  # noqa: E402


def process_patient(pid, series):
    import pydicom
    seg_series = next((s for s in series if s["Modality"] == "SEG"), None)
    if seg_series is None:
        raise ValueError("no SEG series for this patient")
    folders = []
    try:
        seg_dir = download(seg_series["SeriesInstanceUID"]); folders.append(seg_dir)
        seg_files = sorted(Path(seg_dir).glob("*.dcm"))
        if not seg_files:
            raise ValueError("SEG download contains no .dcm file")
        seg = pydicom.dcmread(str(seg_files[0]))
        ct_uid = str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID)
        ct_dir = download(ct_uid); folders.append(ct_dir)
        volume, spacing, ct_img = load_ct(ct_dir)

        def locate(ipp):
            return ct_img.TransformPhysicalPointToContinuousIndex(tuple(ipp))

        mask, info = seg_to_mask(seg, volume.shape, locate)
        n_vox = int(mask.sum())
        if n_vox == 0:
            raise ValueError(f"mask is empty after alignment ({info})")
        row = {"PatientID": pid}
        row.update(own_features(volume, mask, spacing))
        row["qa_mask_voxels"] = n_vox
        row["qa_ct_slices"] = volume.shape[0]
        row["qa_seg_frames_used"] = info["frames_used"]
        row["qa_seg_frames_skipped"] = info["frames_skipped"]
        row["qa_segments"] = ";".join(map(str, info["segments"]))
        row["qa_mean_hu_in_mask"] = float(volume[mask].mean())
        return row
    finally:
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="NSCLC Radiogenomics")
    ap.add_argument("--dir", default="data/real/radiogenomics")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--all", action="store_true", help="every patient with a SEG, not only those with RNA-seq")
    a = ap.parse_args()

    d = Path(a.dir)
    out, fail = d / "radiomics.csv", d / "radiomics_failures.csv"
    done, fieldnames = read_done(out)

    print("Fetching the patient list from TCIA ...", flush=True)
    by_patient = list_series(a.collection)
    ids = sorted(p for p, s in by_patient.items() if any(x["Modality"] == "SEG" for x in s))
    if not a.all and (d / "omics.csv").exists():
        import pandas as pd
        keep = set(pd.read_csv(d / "omics.csv")["PatientID"])
        ids = [i for i in ids if i in keep]
    if a.only:
        ids = [i for i in ids if i in set(a.only)]
    todo = [i for i in ids if i not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(ids)} patients selected | {len(done)} already done | {len(todo)} to do", flush=True)

    t_start, n_ok, n_fail = time.time(), 0, 0
    for k, pid in enumerate(todo, 1):
        t0 = time.time()
        try:
            row = process_patient(pid, by_patient[pid])
            if fieldnames is None:
                fieldnames = list(row)
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
            n_ok += 1
            status = f"ok (mean HU in mask {row['qa_mean_hu_in_mask']:.0f}, {row['qa_seg_frames_used']} frames)"
        except KeyboardInterrupt:
            print("\nStopped by you. Re-run the same command to continue.")
            break
        except Exception as ex:
            n_fail += 1
            status = f"FAILED: {type(ex).__name__}: {ex}"
            with fail.open("a", newline="") as f:
                w = csv.writer(f)
                if f.tell() == 0:
                    w.writerow(["PatientID", "error"])
                w.writerow([pid, f"{type(ex).__name__}: {ex}"])
            traceback.print_exc(limit=1)
        per = (time.time() - t_start) / k
        print(f"[{k}/{len(todo)}] {pid} {status} | {time.time() - t0:.0f}s | ~{per * (len(todo) - k) / 60:.0f} min left", flush=True)
    print(f"\nFinished: {n_ok} ok, {n_fail} failed this run. Output: {out}")


if __name__ == "__main__":
    main()
