"""Shared helpers for the extension experiments.

Everything here reuses the existing pipeline (analysis/fm_ablation.py, src/oncotwin/survival_eval.py) so the new
models are evaluated on the SAME patients, the SAME frozen splits and with the SAME bootstrap as the Cox results.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
ROOT = ANALYSIS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ANALYSIS))

import fm_ablation as fa  # noqa: E402
from oncotwin.survival_eval import BlockPreprocessor, concordance_index  # noqa: E402

DAYS_PER_MONTH = fa.DAYS_PER_MONTH


def add_cohort_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The options load_cohort() needs, with the same defaults as fm_ablation.py."""
    ap.add_argument("--cohort", choices=["lung1", "radio"], required=True)
    ap.add_argument("--clinical"); ap.add_argument("--radiomics"); ap.add_argument("--fm"); ap.add_argument("--omics")
    ap.add_argument("--time-source", choices=["primary", "dates"], default="primary")
    ap.add_argument("--exclude-inconsistent", action="store_true")
    ap.add_argument("--centroids", default=None)
    ap.add_argument("--max-components", type=int, default=1)
    ap.add_argument("--fm-dir", default=None,
                    help="folder with the Cox results written by fm_ablation.py (default: analysis/outputs/fm_<cohort>); "
                         "its splits.csv (frozen splits) and oof_predictions.csv (Cox predictions) are reused")
    ap.add_argument("--splits-file", default=None, help="override the frozen splits CSV")
    ap.add_argument("--pca", type=int, default=10)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib-month", type=float, default=24)
    ap.add_argument("--horizons-months", type=float, nargs="+", default=None)
    return ap


def fm_dir(a) -> Path:
    return Path(a.fm_dir) if a.fm_dir else ROOT / f"analysis/outputs/fm_{a.cohort}"


def load_everything(a):
    """Cohort table, outcome vectors, feature blocks and the frozen splits (same patient order as fm_ablation)."""
    df, fm_cols, hand_cols, sig_cols, _ = fa.load_cohort(a)
    time, event = df["time_days"].to_numpy(float), df["event"].to_numpy(int).astype(bool)
    blocks = fa.build_blocks(df, a.cohort, fm_cols, hand_cols, sig_cols)
    sp_path = Path(a.splits_file) if a.splits_file else fm_dir(a) / "splits.csv"
    if not sp_path.exists():
        sys.exit(f"Frozen splits not found: {sp_path}\nRun analysis/fm_ablation.py --cohort {a.cohort} first, "
                 "so that every model uses exactly the same splits.")
    sp = pd.read_csv(sp_path).set_index("PatientID").reindex(df["PatientID"])
    if sp.isna().any().any():
        sys.exit(f"{sp_path} does not cover every patient of this cohort.")
    splits = sp.to_numpy(int).T
    return df, time, event, blocks, splits


def design(blocks, parts, k):
    """Design matrix + preprocessing spec + readable names of the raw columns."""
    X, spec = fa.design(blocks, parts, k)
    names = []
    for b in parts:
        names += list(blocks[b].columns)
    return X, spec, names


def prepared_names(prep: BlockPreprocessor, raw_names, pca_label="FM_PC"):
    """Names of the columns that BlockPreprocessor.transform() returns (after dropping constant /
    highly correlated columns, or after PCA)."""
    out = []
    for (cols, part), blk in zip(prep.parts_, prep.blocks):
        if blk["kind"] == "pca":
            out += [f"{pca_label}{i + 1}" for i in range(part.components_.shape[1])]
        else:
            out += [raw_names[cols[j]] for j in part.keep_]
    return out


def standardise_oof(lp_tr, lp_te):
    sd = lp_tr.std() if lp_tr.std() > 1e-12 else 1.0
    return (lp_te - lp_tr.mean()) / sd


def surv_at(step_times, step_surv, t):
    """Value of a right-continuous step function (rows = patients) at time t."""
    idx = int(np.searchsorted(step_times, t, side="right")) - 1
    return np.ones(step_surv.shape[0]) if idx < 0 else step_surv[:, idx]


def table_row(name, r, horizons_m):
    f = lambda v, ci: f"{v:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"  # noqa: E731
    return f"| {name} | {f(r['c'], r['c_ci'])} | " + " | ".join(f(x, c) for x, c in zip(r["auc"], r["auc_ci"])) + " |"


def cv_cox(X, spec, time, event, splits, seed=42):
    """Ridge Cox with in-fold preprocessing on frozen splits; returns the mean standardised OOF risk over repeats."""
    from oncotwin.survival_eval import fit_model
    oof = np.zeros((len(splits), len(time)))
    for r in range(len(splits)):
        for f in np.unique(splits[r]):
            te, tr = np.where(splits[r] == f)[0], np.where(splits[r] != f)[0]
            m = fit_model(X[tr], time[tr], event[tr], seed=seed + r, prep_factory=lambda: BlockPreprocessor(spec))
            oof[r, te] = standardise_oof(m.predict(X[tr]), m.predict(X[te]))
    return oof.mean(axis=0)
