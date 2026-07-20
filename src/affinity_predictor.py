import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .featurizer import TCRFeaturizer
from .hla_data import get_pseudo_sequence


class TCRAffinityPredictor:
    """
    Predicts the likelihood of binding between a TCR, a peptide, and an HLA
    allele using a tripartite feature vector: [CDR3 | peptide | HLA groove].
    """

    def __init__(self, featurizer=None, n_estimators=100, random_state=42):
        self.featurizer = featurizer or TCRFeaturizer()
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        self.is_trained = False
        self.random_state = random_state
        self.metrics = {}

    # --- Featurisation ----------------------------------------------------

    def prepare_tripartite_features(self, tcr_list, peptide_list, hla_list,
                                    method="blosum62"):
        """
        Build the concatenated feature matrix.

        Rows whose HLA has no class I pseudo-sequence cannot be featurised, so
        they are reported rather than silently defaulted to a common allele.
        Returns (features, keep_mask).
        """
        tcr_list = list(tcr_list)
        peptide_list = list(peptide_list)
        hla_list = list(hla_list)

        pseudos, keep = [], []
        for h in hla_list:
            p = get_pseudo_sequence(h, strict=False)
            keep.append(p is not None)
            pseudos.append(p)

        keep = np.asarray(keep, dtype=bool)
        if not keep.any():
            return np.empty((0, 0)), keep

        tcrs = [str(t) for t, k in zip(tcr_list, keep) if k]
        peps = [str(p) for p, k in zip(peptide_list, keep) if k]
        pseu = [p for p, k in zip(pseudos, keep) if k]

        tcr_feats = self.featurizer.get_features(tcrs, method=method, length=20)
        pep_feats = self.featurizer.get_features(peps, method=method, length=15)
        hla_feats = self.featurizer.get_features(pseu, method=method, length=34)

        return np.hstack([tcr_feats, pep_feats, hla_feats]), keep

    # --- Negative sampling ------------------------------------------------

    @staticmethod
    def _peptide_shortcut_auc(peptides, y):
        """
        How much of the label is recoverable from the peptide alone.

        ~0.5 means the peptide carries no information about the label and the
        model must actually use the TCR. Substantially above that means the
        negatives are distributionally different from the positives and any
        headline AUC is measuring that difference instead of TCR binding.
        """
        if len(np.unique(y)) < 2:
            return None
        rate = pd.Series(y).groupby(pd.Series(peptides).values).transform("mean")
        try:
            return float(roc_auc_score(y, rate.to_numpy()))
        except ValueError:
            return None

    def _tcr_only_auc(self, X, y, train_idx, test_idx, method, df):
        """
        Fit a probe on the CDR3 block alone. Binding cannot be decided without
        knowing the peptide, so a high score here indicates the two classes are
        distinguishable as sequence populations — an artifact of how negatives
        were sourced rather than a real signal.
        """
        try:
            tcr_dim = self.featurizer.get_features(
                [str(df["cdr3"].iloc[0])], method=method, length=20).shape[1]
            if tcr_dim >= X.shape[1]:
                return None
            probe = RandomForestClassifier(
                n_estimators=50, random_state=self.random_state, n_jobs=-1)
            probe.fit(X[train_idx][:, :tcr_dim], y[train_idx])
            p = probe.predict_proba(X[test_idx][:, :tcr_dim])[:, 1]
            if len(np.unique(y[test_idx])) < 2:
                return None
            return float(roc_auc_score(y[test_idx], p))
        except Exception:
            return None

    def _make_background_negatives(self, df, background_cdr3s, rng):
        """
        Pair real peptide-HLA combinations with TCRs from an unrelated
        repertoire (e.g. healthy donors), which is the only sound source of
        negatives when one epitope dominates the library: essentially every
        TCR in such a library is a binder, so no valid non-binder can be drawn
        from within it.
        """
        background = pd.unique(pd.Series([str(c) for c in background_cdr3s]))
        known_binders = set(df["cdr3"].astype(str))
        background = np.array([c for c in background if c not in known_binders])
        if len(background) == 0:
            return None

        n = len(df)
        pair_idx = rng.integers(0, n, size=n)
        tcr_idx = rng.integers(0, len(background), size=n)
        return pd.DataFrame({
            "cdr3": background[tcr_idx],
            "peptide": df["peptide"].to_numpy()[pair_idx],
            "mhc_allele": df["mhc_allele"].to_numpy()[pair_idx],
        })

    def _make_negatives(self, df, rng, max_tries=20):
        """
        Build non-binding TCR / peptide-HLA combinations.

        Two properties matter, and getting either wrong produces a model that
        scores near-perfectly while having learned nothing about TCR binding:

        1. The peptide and its HLA move together. Each epitope in VDJdb is
           presented by essentially one allele, so reassigning the peptide
           alone creates peptide-HLA pairs that never occur in nature and the
           classifier just learns which combinations are real.
        2. Peptide-HLA pairs are drawn from the same empirical distribution as
           the positives. Forcing every negative onto a different peptide skews
           the class marginals, so peptide identity alone separates the classes
           on an imbalanced dataset.

        The only remaining signal is whether a given TCR goes with a given
        peptide, which is what the model is supposed to learn.
        """
        n = len(df)
        cdr3s = df["cdr3"].to_numpy()
        peptides = df["peptide"].to_numpy()
        alleles = df["mhc_allele"].to_numpy()
        known = set(zip(cdr3s.tolist(), peptides.tolist()))

        pair_idx = rng.integers(0, n, size=n)
        tcr_idx = rng.integers(0, n, size=n)

        # Redraw the TCR where the sampled combination is a known binder
        for _ in range(max_tries):
            clash = np.array([
                (cdr3s[t], peptides[p]) in known
                for t, p in zip(tcr_idx, pair_idx)
            ])
            if not clash.any():
                break
            tcr_idx[clash] = rng.integers(0, n, size=int(clash.sum()))

        keep = ~np.array([
            (cdr3s[t], peptides[p]) in known
            for t, p in zip(tcr_idx, pair_idx)
        ])

        return pd.DataFrame({
            "cdr3": cdr3s[tcr_idx][keep],
            "peptide": peptides[pair_idx][keep],
            "mhc_allele": alleles[pair_idx][keep],
        })

    # --- Training ---------------------------------------------------------

    def train_on_library(self, df, method="blosum62", test_size=0.2,
                         background_cdr3s=None):
        """
        Train on positives from the library plus generated negatives, holding
        out a test split grouped by CDR3.

        Grouping matters: the same CDR3 appears many times in VDJdb, so a plain
        random split would put copies of one sequence on both sides and inflate
        every metric reported here.
        """
        df = df.copy()
        if "peptide" not in df.columns and "epitope" in df.columns:
            df = df.rename(columns={"epitope": "peptide"})
        if "mhc_allele" not in df.columns and "MHC" in df.columns:
            df = df.rename(columns={"MHC": "mhc_allele"})

        missing = [c for c in ("cdr3", "peptide", "mhc_allele")
                   if c not in df.columns]
        if missing:
            raise ValueError(f"Library is missing required columns: {missing}")

        df = df.dropna(subset=["cdr3", "peptide", "mhc_allele"])
        if df.empty:
            raise ValueError("No usable rows after dropping missing values.")

        rng = np.random.default_rng(self.random_state)

        neg_df = None
        negative_source = None
        if background_cdr3s is not None and len(background_cdr3s):
            neg_df = self._make_background_negatives(df, background_cdr3s, rng)
            negative_source = "background repertoire"
        if neg_df is None or neg_df.empty:
            neg_df = self._make_negatives(df, rng)
            negative_source = "within-library shuffle"

        pos_x, pos_keep = self.prepare_tripartite_features(
            df["cdr3"], df["peptide"], df["mhc_allele"], method=method)
        neg_x, neg_keep = self.prepare_tripartite_features(
            neg_df["cdr3"], neg_df["peptide"], neg_df["mhc_allele"], method=method)

        n_dropped = int((~pos_keep).sum())
        if pos_x.shape[0] == 0:
            raise ValueError(
                "No rows had a usable class I HLA allele. Check the "
                "'mhc_allele' column — class II alleles are not supported."
            )

        X = np.vstack([pos_x, neg_x])
        y = np.concatenate([np.ones(len(pos_x)), np.zeros(len(neg_x))])
        groups = np.concatenate([
            df["cdr3"].to_numpy()[pos_keep],
            neg_df["cdr3"].to_numpy()[neg_keep],
        ])

        all_peptides = np.concatenate([
            df["peptide"].to_numpy()[pos_keep],
            neg_df["peptide"].to_numpy()[neg_keep],
        ])
        shortcut = self._peptide_shortcut_auc(all_peptides, y)

        metrics = {
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "n_positive": int(len(pos_x)),
            "n_negative": int(len(neg_x)),
            "negative_source": negative_source,
            "n_dropped_unusable_hla": n_dropped,
            "peptide_shortcut_auc": shortcut,
        }
        if shortcut is not None and shortcut > 0.6:
            metrics["warning"] = (
                f"Peptide identity alone separates the classes at AUC "
                f"{shortcut:.3f}, so the scores below are inflated by the way "
                f"negatives were generated rather than reflecting TCR binding. "
                + ("Supply a background repertoire via background_cdr3s."
                   if negative_source == "within-library shuffle"
                   else "Check the class balance of the library.")
            )

        n_groups = len(np.unique(groups))
        if n_groups < 5 or len(X) < 20:
            # Too small to hold anything out; train on everything and say so.
            self.model.fit(X, y)
            metrics["evaluation"] = (
                f"skipped — only {n_groups} distinct CDR3 groups, too few for a "
                f"held-out split"
            )
            metrics["roc_auc"] = None
            metrics["average_precision"] = None
        else:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=test_size, random_state=self.random_state)
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))

            self.model.fit(X[train_idx], y[train_idx])
            probs = self.model.predict_proba(X[test_idx])[:, 1]
            y_test = y[test_idx]

            if len(np.unique(y_test)) > 1:
                metrics["roc_auc"] = float(roc_auc_score(y_test, probs))
                metrics["average_precision"] = float(
                    average_precision_score(y_test, probs))
            else:
                metrics["roc_auc"] = None
                metrics["average_precision"] = None

            metrics["evaluation"] = "held-out split grouped by CDR3"
            metrics["n_train"] = int(len(train_idx))
            metrics["n_test"] = int(len(test_idx))
            metrics["tcr_only_auc"] = self._tcr_only_auc(
                X, y, train_idx, test_idx, method, df)

            tcr_only = metrics["tcr_only_auc"]
            if tcr_only is not None and tcr_only > 0.9:
                metrics.setdefault("warning", "")
                metrics["warning"] = (
                    (metrics["warning"] + " " if metrics["warning"] else "")
                    + f"The TCR sequence alone separates binders from "
                      f"non-binders at AUC {tcr_only:.3f}, without any peptide "
                      f"or HLA context. That means the negative TCRs come from "
                      f"a different distribution than the positives — synthetic "
                      f"or randomly generated CDR3s do this — so the headline "
                      f"AUC reflects that difference, not binding specificity. "
                      f"Use a real background repertoire."
                ).strip()

            # Refit on everything now that the estimate is recorded
            self.model.fit(X, y)

        self.is_trained = True
        self.featurization_method = method
        self.metrics = metrics
        return metrics

    # --- Inference --------------------------------------------------------

    def predict_affinity(self, tcr, peptide, hla, method="blosum62"):
        """Predict binding probability. Returns None for unusable alleles."""
        if not self.is_trained:
            raise RuntimeError(
                "Affinity model is not trained. Call train_on_library first.")

        is_single = isinstance(tcr, str)
        if is_single:
            tcr, peptide, hla = [tcr], [peptide], [hla]

        X, keep = self.prepare_tripartite_features(tcr, peptide, hla, method=method)

        out = np.full(len(tcr), np.nan)
        if X.shape[0]:
            out[keep] = self.model.predict_proba(X)[:, 1]

        if is_single:
            return None if np.isnan(out[0]) else float(out[0])
        return out
