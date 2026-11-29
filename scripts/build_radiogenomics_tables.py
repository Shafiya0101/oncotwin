#!/usr/bin/env python
"""Build clinical.csv and omics.csv for TCIA NSCLC Radiogenomics.

Inputs (in data/real/radiogenomics/):
  the clinical CSV from TCIA   (NSCLCR01Radiogenomic_DATA_LABELS_*.csv)
  the GEO RNA-seq table        (GSE103584_R01_NSCLC_RNAseq.txt.gz)
  analysis/signatures.csv      gene sets (signature,gene) -- REPLACE the
                               placeholders with your professor's lists

Outputs:
  data/real/radiogenomics/clinical.csv   PatientID, time_days, event, age, sex, ...
  data/real/radiogenomics/omics.csv      PatientID, sig_<name> scores

Survival time is measured FROM SURGERY (TCIA's "Time to Death (days)" is
counted from surgery = CT date + "Days between CT and surgery"); the script
checks this against the file and prints mismatches.

Usage:  python scripts/build_radiogenomics_tables.py
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN = {"not collected", "not assessed", "not recorded in database", "unknown", "nan", "", "n/a",
           "not available"}


def clean_cat(s):
    s = s.astype("string").str.strip()
    s = s.mask(s.str.lower().isin(UNKNOWN) | s.isna(), "unknown")
    return s.str.lower()


def clinical_table(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]  # e.g. 'Histology ' has a trailing space

    def dates(col):
        return pd.to_datetime(df[col], format="%m/%d/%Y", errors="coerce")

    ct, last, death = dates("CT Date"), dates("Date of Last Known Alive"), dates("Date of Death")
    gap = pd.to_numeric(df["Days between CT and surgery"], errors="coerce")
    n_gap_missing = int(gap.isna().sum())
    surgery = ct + pd.to_timedelta(gap.fillna(0), unit="D")
    dead = df["Survival Status"].astype(str).str.strip().str.lower().eq("dead")
    given = pd.to_numeric(df["Time to Death (days)"], errors="coerce")
    from_dates = pd.Series(np.where(dead, (death - surgery).dt.days, (last - surgery).dt.days), index=df.index)
    time = given.where(dead & given.notna(), from_dates)

    chk = dead & given.notna() & from_dates.notna()
    mismatch = chk & ((from_dates - given).abs() > 1)
    print(f"Survival check (dead patients, dates vs 'Time to Death'): {int(chk.sum())} checked, "
          f"{int(mismatch.sum())} differ by more than 1 day")
    print("  (time_check: 'mismatch' = the file's Time to Death disagrees with the dates; 'unchecked' = alive, cannot be verified)")
    print(f"Patients with missing CT-to-surgery gap (origin falls back to CT date): {n_gap_missing}")

    check = pd.Series("unchecked", index=df.index)
    check[chk & ~mismatch] = "ok"
    check[mismatch] = "mismatch"
    out = pd.DataFrame({
        "PatientID": df["Case ID"].astype(str).str.strip(),
        "time_days": time, "event": dead.astype(int),
        "time_dates": from_dates, "time_check": check,
        "age": pd.to_numeric(df["Age at Histological Diagnosis"], errors="coerce"),
        "sex": clean_cat(df["Gender"]),
        "smoking": clean_cat(df["Smoking status"]),
        "histology": clean_cat(df["Histology"]),
        "path_t": clean_cat(df["Pathological T stage"]),
        "path_n": clean_cat(df["Pathological N stage"]),
        "grade": clean_cat(df["Histopathological Grade"]),
        "egfr": clean_cat(df["EGFR mutation status"]),
        "kras": clean_cat(df["KRAS mutation status"]),
        "alk": clean_cat(df["ALK translocation status"]),
    })
    out["cohort"] = out["PatientID"].str.split("-").str[0]
    return out


def omics_table(rna_path, sig_path):
    rna = pd.read_csv(rna_path, sep="\t")
    rna = rna.rename(columns={rna.columns[0]: "gene"})
    rna["gene"] = rna["gene"].astype(str).str.strip()
    rna = rna.groupby("gene").mean(numeric_only=True)  # average duplicated gene symbols
    print(f"RNA-seq: {rna.shape[0]} genes x {rna.shape[1]} patients; {rna.isna().mean().mean():.0%} of values are NaN "
          "(treated as not expressed = 0)")
    rna = rna.fillna(0.0)
    z = rna.sub(rna.mean(axis=1), axis=0).div(rna.std(axis=1).replace(0, np.nan), axis=0)

    sigs = pd.read_csv(sig_path)
    out = pd.DataFrame(index=rna.columns)
    for name, g in sigs.groupby("signature"):
        genes = [x for x in g["gene"].astype(str).str.strip() if x in z.index]
        missing = [x for x in g["gene"].astype(str).str.strip() if x not in z.index]
        print(f"  signature '{name}': {len(genes)}/{len(g)} genes found" + (f"; missing: {missing}" if missing else ""))
        out[f"sig_{name}"] = z.loc[genes].mean(axis=0) if genes else np.nan
    out.index.name = "PatientID"
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="data/real/radiogenomics")
    ap.add_argument("--clinical", default=None)
    ap.add_argument("--rnaseq", default=None)
    ap.add_argument("--signatures", default="analysis/signatures.csv")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    clin_path = a.clinical or (glob.glob(str(d / "*DATA_LABELS*.csv")) or glob.glob(str(d / "*.csv")))[0]
    rna_path = a.rnaseq or glob.glob(str(d / "GSE*"))[0]

    clin = clinical_table(pd.read_csv(clin_path))
    om = omics_table(rna_path, a.signatures)
    clin.to_csv(d / "clinical.csv", index=False)
    om.to_csv(d / "omics.csv", index=False)

    have = clin.merge(om[["PatientID"]], on="PatientID")
    ok = clin[(clin["time_days"] > 0)]
    print(f"\nclinical.csv: {len(clin)} patients ({int(ok['event'].sum())} deaths among {len(ok)} with valid time); "
          f"cohorts: {clin['cohort'].value_counts().to_dict()}")
    print(f"omics.csv: {len(om)} patients with RNA-seq; {len(have)} of them in the clinical table")
    both = ok.merge(om[["PatientID"]], on="PatientID")
    print(f"clinical + RNA-seq with valid survival: {len(both)} patients, {int(both['event'].sum())} deaths")
    print("Missing values (clinical):\n", clin.isna().sum().to_string())
    print(f"\nWrote {d / 'clinical.csv'} and {d / 'omics.csv'}")


if __name__ == "__main__":
    main()
