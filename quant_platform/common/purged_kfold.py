"""
purged_kfold.py
================
Phase 3: K-Fold Cross-Validation with Purging and Embargoing, per Lopez de
Prado. Standard K-Fold CV leaks information in financial time series because
labels (forward returns) overlap in time with neighboring samples -- a
sample in the "test" fold can share label information with adjacent
training samples, letting the model implicitly see the future.

- Purging: removes training samples whose label window overlaps the test
  fold's time span.
- Embargoing: additionally removes a buffer of training samples
  immediately AFTER the test fold, since residual autocorrelation in
  financial returns can leak information forward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PurgedKFold:
    """
    scikit-learn-compatible splitter for time-indexed samples.

    Parameters
    ----------
    n_splits : number of folds
    label_horizon : int
        Number of bars a label looks forward (e.g. 5 if predicting 5-day
        forward return). Training samples whose label window overlaps the
        test fold are purged.
    embargo_frac : float
        Fraction of total samples to additionally embargo immediately after
        each test fold (e.g. 0.01 = embargo 1% of the dataset length).
    """

    def __init__(self, n_splits: int = 5, label_horizon: int = 5, embargo_frac: float = 0.01):
        self.n_splits = n_splits
        self.label_horizon = label_horizon
        self.embargo_frac = embargo_frac

    def split(self, X: pd.DataFrame):
        n = len(X)
        indices = np.arange(n)
        fold_sizes = np.full(self.n_splits, n // self.n_splits, dtype=int)
        fold_sizes[: n % self.n_splits] += 1

        embargo = int(n * self.embargo_frac)
        current = 0
        for fold_size in fold_sizes:
            test_start, test_end = current, current + fold_size
            test_idx = indices[test_start:test_end]

            # Purge: drop training samples whose label window overlaps the test span.
            purge_start = max(0, test_start - self.label_horizon)
            purge_end = min(n, test_end + self.label_horizon)

            # Embargo: extend the excluded zone after the test fold.
            embargo_end = min(n, purge_end + embargo)

            train_idx = np.concatenate([
                indices[:purge_start],
                indices[embargo_end:],
            ])

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield train_idx, test_idx
            current = test_end

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits