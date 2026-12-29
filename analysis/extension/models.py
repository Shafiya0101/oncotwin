"""Survival models used in the extension: a decision tree, random survival forest, extra survival trees
and gradient-boosted survival trees (scikit-survival), next to the ridge Cox model used so far.

All models expose  fit(X, time, event) / predict(X) -> risk (higher = worse) / predict_survival(X, t).
Hyper-parameters are FIXED in advance (not tuned on the outcome) except the single decision tree, whose
depth and leaf size are chosen by inner 3-fold CV on the training data. They are listed in HYPERPARAMETERS
so that the paper can state them.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.tree import SurvivalTree
from sksurv.util import Surv

from common import concordance_index, surv_at  # noqa: E402

HYPERPARAMETERS = {
    "tree": "SurvivalTree; max_depth in {2,3,4} x min_samples_leaf in {10,20,40} chosen by inner 3-fold C-index",
    "rsf": "RandomSurvivalForest; 300 trees, min_samples_leaf=15, max_features='sqrt'",
    "est": "ExtraSurvivalTrees; 300 trees, min_samples_leaf=15, max_features='sqrt'",
    "gbsa": "GradientBoostingSurvivalAnalysis; 150 trees, learning_rate=0.05, max_depth=2, subsample=0.7",
}
LABELS = {"cox": "Ridge Cox", "tree": "Survival tree", "rsf": "Random survival forest",
          "est": "Extra survival trees", "gbsa": "Gradient-boosted survival"}


class SkSurvModel:
    def __init__(self, kind: str, seed: int = 0, n_jobs: int = -1):
        if kind not in HYPERPARAMETERS:
            raise ValueError(f"unknown model {kind!r}; choose from {list(HYPERPARAMETERS)}")
        self.kind, self.seed, self.n_jobs = kind, seed, n_jobs

    def _make(self, **kw):
        s, nj = self.seed, self.n_jobs
        if self.kind == "tree":
            return SurvivalTree(max_depth=kw["max_depth"], min_samples_leaf=kw["min_samples_leaf"], random_state=s)
        if self.kind == "rsf":
            return RandomSurvivalForest(n_estimators=300, min_samples_leaf=15, max_features="sqrt", n_jobs=nj, random_state=s)
        if self.kind == "est":
            return ExtraSurvivalTrees(n_estimators=300, min_samples_leaf=15, max_features="sqrt", n_jobs=nj, random_state=s)
        return GradientBoostingSurvivalAnalysis(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.7, random_state=s)

    def fit(self, X, time, event):
        X = np.asarray(X, float)
        y = Surv.from_arrays(np.asarray(event, bool), np.asarray(time, float))
        kw = {}
        if self.kind == "tree":
            kw = self._tune(X, time, event)
            self.chosen_ = kw
        self.est_ = self._make(**kw).fit(X, y)
        self.times_ = getattr(self.est_, "unique_times_", None)
        return self

    def _tune(self, X, time, event):
        grid = [(d, l) for d in (2, 3, 4) for l in (10, 20, 40)]
        scores = np.zeros(len(grid))
        skf = StratifiedKFold(3, shuffle=True, random_state=self.seed)
        for tr, va in skf.split(X, event):
            ytr = Surv.from_arrays(np.asarray(event, bool)[tr], np.asarray(time, float)[tr])
            for k, (d, l) in enumerate(grid):
                m = SurvivalTree(max_depth=d, min_samples_leaf=l, random_state=self.seed).fit(X[tr], ytr)
                c = concordance_index(np.asarray(time)[va], np.asarray(event)[va], m.predict(X[va]))
                scores[k] += 0.5 if np.isnan(c) else c
        d, l = grid[int(np.argmax(scores))]
        return {"max_depth": d, "min_samples_leaf": l}

    def predict(self, X):
        return np.asarray(self.est_.predict(np.asarray(X, float)), float)

    def predict_survival(self, X, t):
        S = self.est_.predict_survival_function(np.asarray(X, float), return_array=True)
        return surv_at(self.est_.unique_times_, np.asarray(S), t)
