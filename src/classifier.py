import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .featurizer import TCRFeaturizer
from .sequence_grouping import make_groups


# The rejection class. A library row labelled with this would be
# indistinguishable from a background sequence, so `train` refuses one.
REJECT_CLASS = "none of the trained antigens"


class TCRClassifier:
    """
    Predicts which antigen a CDR3 sequence is specific for.

    Each library row carries exactly one epitope, so this is a multiclass
    problem; modelling it as multi-label (one indicator column per epitope)
    allowed mutually exclusive classes to be predicted together and made the
    reported accuracy an exact-match score that is hard to interpret.

    **Open set.** Trained on epitope-labelled rows alone, the classes are
    mutually exclusive *and* exhaustive: `predict_proba` distributes a total of
    1.0 across the trained antigens, so every sequence handed to it — a
    germline-looking CDR3, a clone that binds something not in the panel, a
    receptor that binds nothing — comes back with a confident `best_antigen`.
    The number answers "which of these antigens, assuming one of them", not
    "does this clone bind any of them", and the second question is the one
    candidate ranking is asking. Nothing in a closed-set probability says the
    difference.

    So `train` takes `background_cdr3s`: CDR3s not known to bind any trained
    antigen — a sequenced healthy repertoire, OLGA-simulated recombinants, or
    the library's remaining antigens — which enter as a `REJECT_CLASS` class.
    Probability mass can then leave the antigens entirely, and
    `max(antigen columns)` becomes a score that a non-binder can fail. Without
    a background the model is still fitted and still usable, but it is marked
    closed-set (`metrics["open_set"] is False`) and its specificity score has
    to be read as conditional.

    Two things the background does not fix. Its sequences are memorised as
    rejects like any other training row, so a clone that is also in the
    background scores ~0 by recall rather than by inference — callers should
    withhold the sequences they intend to score (`app.py` withholds the patient
    repertoire). And a rejection class is a sample of one background, not of
    "everything that is not these antigens", so it bounds the false-positive
    rate it was drawn to represent and no more.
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

    @property
    def antigen_classes_(self):
        """The trained antigens, without the rejection class."""
        return [c for c in self.classes_ if c != REJECT_CLASS]

    @property
    def is_open_set(self):
        """Whether probability mass can leave the antigens altogether."""
        return REJECT_CLASS in list(self.classes_)

    def prepare_data(self, df, method="blosum62"):
        X = self.featurizer.get_features(df["cdr3"].values, method=method)
        y = df["epitope"].astype(str).to_numpy()
        return X, y

    def _reject_rows(self, df, background_cdr3s):
        """
        Background CDR3s as `REJECT_CLASS` rows, or None.

        Sequences that are binders in `df` are dropped: a CDR3 cannot be both
        a labelled binder and a non-binder, and an uploaded healthy repertoire
        genuinely overlaps a public library. The remainder is capped at the
        number of antigen rows, so the rejection class cannot grow past half
        the training set and turn a specificity model into a binder detector
        that abstains on everything.
        """
        if background_cdr3s is None:
            return None

        binders = set(df["cdr3"].astype(str))
        seqs = pd.Series([str(c).strip().upper() for c in background_cdr3s])
        seqs = seqs[seqs.str.len() > 0].drop_duplicates()
        seqs = seqs[~seqs.isin(binders)]
        if seqs.empty:
            return None

        cap = len(df)
        if len(seqs) > cap:
            seqs = seqs.sample(cap, random_state=self.random_state)
        return pd.DataFrame({"cdr3": seqs.to_numpy(), "epitope": REJECT_CLASS})

    def train(self, df, method="blosum62", test_size=0.2, group_mode="cdr3",
              background_cdr3s=None):
        """
        Fit the model and return (classes, metrics).

        The split is grouped so that identical (or, with group_mode
        "similarity", near-identical) CDR3s cannot appear in both train and
        test. Without this the reported scores mostly reflect memorised
        duplicates, which are abundant in public TCR databases. Background
        sequences are grouped along with the binders, so a background CDR3 one
        substitution from a binder cannot sit on the other side of the split.

        `background_cdr3s` adds the rejection class described on the class —
        pass a healthy repertoire, OLGA recombinants, or the library's other
        antigens, minus anything you intend to score.
        """
        self.featurization_method = method
        df = df.dropna(subset=["cdr3", "epitope"]).copy()
        if df.empty:
            raise ValueError("No usable rows for training.")
        if (df["epitope"].astype(str) == REJECT_CLASS).any():
            raise ValueError(
                f"The library uses {REJECT_CLASS!r} as an epitope label, which "
                f"this model reserves for its rejection class. Rename it.")

        n_antigen_rows = len(df)
        reject = self._reject_rows(df, background_cdr3s)
        if reject is not None:
            df = pd.concat([df[["cdr3", "epitope"]], reject], ignore_index=True)

        X, y = self.prepare_data(df, method=method)
        groups, group_info = make_groups(df["cdr3"].tolist(), mode=group_mode)

        classes = sorted(pd.unique(y))
        antigens = [c for c in classes if c != REJECT_CLASS]
        open_set = REJECT_CLASS in classes
        metrics = {
            "n_samples": int(len(X)),
            "n_classes": len(antigens),
            "grouping": group_info,
            "open_set": open_set,
            "n_background": int(0 if reject is None else len(reject)),
            "n_antigen_rows": int(n_antigen_rows),
            "reject_class": REJECT_CLASS if open_set else None,
        }

        n_groups = len(set(groups))
        # Too little data and nothing to discriminate both end in an
        # unevaluated model, but they are different problems with different
        # remedies, and reporting a 29,000-row single-antigen library as "too
        # small" sends the user looking for more data they do not need.
        #
        # One antigen *plus* a background is not the degenerate case: it is a
        # binder-vs-background model, which is a weaker question than "which
        # antigen" but a real one, so it trains and is evaluated normally.
        metrics["single_class"] = len(classes) < 2
        if len(classes) < 2:
            self.model.fit(X, y)
            metrics.update(
                accuracy=None, macro_f1=None, roc_auc=None,
                evaluation=(
                    f"skipped — every one of these {len(X)} rows is "
                    f"{classes[0]!r}. A specificity model tells antigens apart, "
                    f"so with one antigen there is nothing to tell apart: it "
                    f"returns probability 1.0 for every sequence handed to it. "
                    f"Select at least two antigens, or supply background CDR3s "
                    f"so this one antigen can at least be told from a "
                    f"non-binder."
                ),
            )
        elif n_groups < 5 or len(X) < 20:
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

            if open_set:
                # Telling a binder from background is usually the easiest class
                # in the problem, so it lifts the macro average while saying
                # nothing about telling antigens apart. Report both halves
                # separately: how often background is caught, and how the
                # antigens score among themselves.
                in_test = [c for c in antigens if c in set(y_test)]
                metrics["antigen_macro_f1"] = (
                    float(f1_score(y_test, y_pred, labels=in_test,
                                   average="macro", zero_division=0))
                    if in_test else None)
                is_bg = y_test == REJECT_CLASS
                metrics["n_background_test"] = int(is_bg.sum())
                metrics["background_recall"] = (
                    float((y_pred[is_bg] == REJECT_CLASS).mean())
                    if is_bg.any() else None)
                # The complement that matters for ranking: a real binder
                # thrown away as background is a candidate the triage loses.
                metrics["antigen_reject_rate"] = (
                    float((y_pred[~is_bg] == REJECT_CLASS).mean())
                    if (~is_bg).any() else None)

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
