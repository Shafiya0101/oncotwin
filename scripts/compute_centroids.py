#!/usr/bin/env python
"""Tumour centroids in physical (ITK/LPS) millimetre coordinates, LUNG1 and RADIO.

Needed for (1) comparing our expert-contour centroids with the seed points of the
released foundation-model features and (2) cropping around our own centroids for
patients missing from the release.

Per patient: download CT + expert contour, build the mask exactly as in the
radiomics scripts, compute the centroid of the whole mask AND of its largest
connected component (a multi-lesion mask's overall centroid can fall between
the lesions, outside any tumour), then delete the download.

Usage (repo root, .venv active):
  python scripts/compute_centroids.py --cohort lung1 --limit 3     # quick test
  python scripts/compute_centroids.py --cohort lung1
  python scripts/compute_centroids.py --cohort radio

Output: data/real/centroids_lung1.csv / centroids_radio.csv. Resumable.
"""
import argparse
import csv
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_cohort_radiomics import download, gtv_mask, list_series, load_ct, read_done  # noqa: E402
from oncotwin.dicom_seg import seg_to_mask  # noqa: E402


def centroid_summary(mask, to_physical):
    """mask[z, y, x] bool; to_physical((x, y, z) continuous index) -> (x, y, z) in mm."""
    from scipy import ndimage
    idx = np.argwhere(mask)
    if len(idx) == 0:
        raise ValueError("empty mask")
    c = idx.mean(axis=0)
    union = to_physical((c[2], c[1], c[0]))
    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3)))
    sizes = np.bincount(labels.ravel())[1:]
    big = int(np.argmax(sizes)) + 1
    cl = np.argwhere(labels == big).mean(axis=0)
    largest = to_physical((cl[2], cl[1], cl[0]))
    return {
        "n_components": int(n), "voxels": int(mask.sum()), "largest_voxels": int(sizes.max()),
        "union_x": float(union[0]), "union_y": float(union[1]), "union_z": float(union[2]),
        "largest_x": float(largest[0]), "largest_y": float(largest[1]), "largest_z": float(largest[2]),
    }


def geometry_fields(img, shape):
    sp, org, d = img.GetSpacing(), img.GetOrigin(), img.GetDirection()
    return {"spacing_x": sp[0], "spacing_y": sp[1], "spacing_z": sp[2],
            "origin_x": org[0], "origin_y": org[1], "origin_z": org[2],
            "direction": " ".join(f"{v:.3f}" for v in d), "ct_shape_zyx": "x".join(map(str, shape))}


def lung1_patient(pid, series):
    ct = next((s for s in series if s["Modality"] == "CT"), None)
    rt = next((s for s in series if s["Modality"] == "RTSTRUCT"), None)
    if ct is None or rt is None:
        raise ValueError("missing CT or RTSTRUCT")
    folders = []
    try:
        ct_dir = download(ct["SeriesInstanceUID"]); folders.append(ct_dir)
        rt_dir = download(rt["SeriesInstanceUID"]); folders.append(rt_dir)
        _, spacing, img = load_ct(ct_dir)
        mask, roi, names = gtv_mask(ct_dir, rt_dir)
        row = {"PatientID": pid, "cohort": "lung1", "roi_used": roi, "roi_all": ";".join(names),
               "ct_series_uid": ct["SeriesInstanceUID"]}
        row.update(centroid_summary(mask, img.TransformContinuousIndexToPhysicalPoint))
        row.update(geometry_fields(img, mask.shape))
        row["volume_cm3"] = row["voxels"] * spacing[0] * spacing[1] * spacing[2] / 1000.0
        return row
    finally:
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)


def radio_patient(pid, series):
    import pydicom
    seg_series = next((s for s in series if s["Modality"] == "SEG"), None)
    if seg_series is None:
        raise ValueError("no SEG series")
    folders = []
    try:
        seg_dir = download(seg_series["SeriesInstanceUID"]); folders.append(seg_dir)
        files = sorted(Path(seg_dir).glob("*.dcm"))
        if not files:
            raise ValueError("SEG download has no .dcm file")
        seg = pydicom.dcmread(str(files[0]))
        ct_uid = str(seg.ReferencedSeriesSequence[0].SeriesInstanceUID)
        ct_dir = download(ct_uid); folders.append(ct_dir)
        _, spacing, img = load_ct(ct_dir)
        mask, info = seg_to_mask(seg, img.GetSize()[::-1], lambda ipp: img.TransformPhysicalPointToContinuousIndex(tuple(ipp)))
        row = {"PatientID": pid, "cohort": "radio", "roi_used": "SEG", "roi_all": ";".join(map(str, info["segments"])),
               "ct_series_uid": ct_uid}
        row.update(centroid_summary(mask, img.TransformContinuousIndexToPhysicalPoint))
        row.update(geometry_fields(img, mask.shape))
        row["volume_cm3"] = row["voxels"] * spacing[0] * spacing[1] * spacing[2] / 1000.0
        return row
    finally:
        for f in folders:
            shutil.rmtree(f, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", choices=["lung1", "radio"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--all", action="store_true", help="radio: every patient with a SEG, not only those in omics.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = Path(a.out or f"data/real/centroids_{a.cohort}.csv")
    fail = out.with_name(out.stem + "_failures.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done, fieldnames = read_done(out)

    print("Fetching the patient list from TCIA ...", flush=True)
    collection = "NSCLC-Radiomics" if a.cohort == "lung1" else "NSCLC Radiogenomics"
    by_patient = list_series(collection)
    need = "RTSTRUCT" if a.cohort == "lung1" else "SEG"
    ids = sorted(p for p, s in by_patient.items() if any(x["Modality"] == need for x in s))
    omics = Path("data/real/radiogenomics/omics.csv")
    if a.cohort == "radio" and not a.all and omics.exists():
        import pandas as pd
        keep = set(pd.read_csv(omics)["PatientID"])
        ids = [i for i in ids if i in keep]
    if a.only:
        ids = [i for i in ids if i in set(a.only)]
    todo = [i for i in ids if i not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(ids)} patients selected | {len(done)} already done | {len(todo)} to do", flush=True)

    fn = lung1_patient if a.cohort == "lung1" else radio_patient
    t_start, n_ok, n_fail = time.time(), 0, 0
    for k, pid in enumerate(todo, 1):
        t0 = time.time()
        try:
            row = fn(pid, by_patient[pid])
            if fieldnames is None:
                fieldnames = list(row)
            with out.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
                if f.tell() == 0:
                    w.writeheader()
                w.writerow(row)
            n_ok += 1
            status = f"ok ({row['n_components']} component(s), centroid {row['union_x']:.0f},{row['union_y']:.0f},{row['union_z']:.0f} mm)"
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
