import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .featurizer import TCRFeaturizer
from .sequence_grouping import make_groups


class TCRClassifier:
    """
    Predicts which antigen a CDR3 sequence is specific for.

    Each library row carries exactly one epitope, so this is a multiclass
    problem; modelling it as multi-label (one indicator column per epitope)
    allowed mutually exclusive classes to be predicted together and made the
    reported accuracy an exact-match score that is hard to interpret.
    """

    def __init__(self, featurizer=None, n_estimators=100, random_state=42):
        self.featurizer = featurizer or TCRFeaturizer()
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state,
            n_jobs=-1, class_weight="balanced_subsample",
        )
        self.featurization_method = "blosum62"
        self.classes_ = []
        self.metrics = {}
        self.random_state = random_state

    def prepare_data(self, df, method="blosum62"):
        X = self.featurizer.get_features(df["cdr3"].values, method=method)
        y = df["epitope"].astype(str).to_numpy()
        return X, y

    def train(self, df, method="blosum62", test_size=0.2, group_mode="cdr3"):
        """
        Fit the model and return (classes, metrics).

        The split is grouped so that identical (or, with group_mode
        "similarity", near-identical) CDR3s cannot appear in both train and
        test. Without this the reported scores mostly reflect memorised
        duplicates, which are abundant in public TCR databases.
        """
        self.featurization_method = method
        df = df.dropna(subset=["cdr3", "epitope"]).copy()
        if df.empty:
            raise ValueError("No usable rows for training.")

        X, y = self.prepare_data(df, method=method)
        groups, group_info = make_groups(df["cdr3"].tolist(), mode=group_mode)

        classes = sorted(pd.unique(y))
        metrics = {
            "n_samples": int(len(X)),
            "n_classes": len(classes),
            "grouping": group_info,
        }

        n_groups = len(set(groups))
        if n_groups < 5 or len(X) < 20 or len(classes) < 2:
            self.model.fit(X, y)
            metrics.update(
                accuracy=None, macro_f1=None, roc_auc=None,
                evaluation=(
                    f"skipped — {len(X)} rows in {n_groups} groups across "
                    f"{len(classes)} classes is too small to hold out"
                ),
            )
        else:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=test_size, random_state=self.random_state)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))

            self.model.fit(X[train_idx], y[train_idx])
            y_test = y[test_idx]
            y_pred = self.model.predict(X[test_idx])

            metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
            metrics["macro_f1"] = float(
                f1_score(y_test, y_pred, average="macro", zero_division=0))
            # Public TCR datasets are dominated by a handful of epitopes, so
            # accuracy alone can look excellent while the model only ever
            # predicts the majority class. Report the baseline beside it.
            _, counts = np.unique(y_test, return_counts=True)
            metrics["majority_class_baseline"] = float(counts.max() / counts.sum())
            metrics["roc_auc"] = self._safe_auc(X[test_idx], y_test)
            metrics["evaluation"] = (
                f"held-out split grouped by {group_info['mode']}")
            metrics["n_train"] = int(len(train_idx))
            metrics["n_test"] = int(len(test_idx))

            # Refit on all data once the held-out estimate has been recorded
            self.model.fit(X, y)

        self.classes_ = list(self.model.classes_)
        self.metrics = metrics
        return self.classes_, metrics

    def _safe_auc(self, X_test, y_test):
        """Macro one-vs-rest AUC, or None when the test split cannot support it."""
        try:
            present = set(np.unique(y_test))
            if len(present) < 2:
                return None
            probs = self.model.predict_proba(X_test)
            cols = [i for i, c in enumerate(self.model.classes_) if c in present]
            sub = probs[:, cols]
            row_sums = sub.sum(axis=1, keepdims=True)
            sub = np.divide(sub, row_sums, out=np.full_like(sub, 1 / sub.shape[1]),
                            where=row_sums > 0)
            labels = [self.model.classes_[i] for i in cols]
            return float(roc_auc_score(
                y_test, sub, multi_class="ovr", average="macro", labels=labels))
        except Exception:
            return None

    def predict_specificity(self, cdr3_list):
        """Return a DataFrame of per-antigen probabilities indexed by CDR3."""
        cdr3_list = list(cdr3_list)
        if not cdr3_list:
            return pd.DataFrame(columns=self.classes_)
        X = self.featurizer.get_features(cdr3_list, method=self.featurization_method)
        probs = self.model.predict_proba(X)
        return pd.DataFrame(probs, columns=self.model.classes_, index=cdr3_list)
