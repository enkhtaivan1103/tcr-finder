import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .featurizer import TCRFeaturizer
from .germline import CDR1_WIDTH, CDR2_WIDTH, resolve_frame_loops
from .hla_data import get_pseudo_sequence
from .sequence_grouping import dominant_family_fraction


class TCRAffinityPredictor:
    """
    Predicts the likelihood of binding between a TCR, a peptide, and an HLA
    allele from a concatenated feature vector.

    Two shapes of model are supported, and which one is in use changes what the
    score can be trusted to know:

    - β only:  [CDR3β | peptide | HLA groove]
    - paired:  [CDR3β | CDR3α | peptide | HLA groove]

    Either shape can additionally carry the germline-encoded loops
    (`use_loops`), which append CDR1 and CDR2 to each chain block. CDR1 and
    CDR2 sit over the MHC helices and are invisible to a CDR3-only model; two
    receptors differing only there are literally the same input without them.
    See src/germline.py for where the loops come from and why their provenance
    travels with them.

    CDR3α contacts roughly half the peptide surface, so a β-only model is blind
    to it. The paired model sees both, but only clones sequenced as pairs can
    train or score it, which is a minority of every public database. Neither is
    a strict improvement on the other, so both are kept and the caller is told
    which one produced a given number.
    """

    CHAIN_LEN = 20
    PEPTIDE_LEN = 15
    HLA_LEN = 34
    CDR1_LEN = CDR1_WIDTH
    CDR2_LEN = CDR2_WIDTH

    # A TCR-only probe scoring above this separates binders from non-binders as
    # sequence populations, whatever the model then does with the peptide.
    POPULATION_SEPARABLE_AUC = 0.9
    # How much the peptide and HLA must be worth before the headline AUC counts
    # as a statement about binding. Binding cannot be decided without knowing
    # the peptide, so `roc_auc - tcr_only_auc` — not `roc_auc` — is the part of
    # the score that is about binding at all. Judging the probe against a fixed
    # ceiling instead misses the common case: on VDJdb with an OLGA background
    # the headline reaches ~0.81 and the probe reaches ~0.80, so the model
    # never used the peptide, and nothing fires while both sit under 0.9.
    MIN_CONTEXT_GAIN = 0.05

    def __init__(self, featurizer=None, n_estimators=100, random_state=42,
                 use_alpha=False, use_loops=False):
        self.featurizer = featurizer or TCRFeaturizer()
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        )
        self.is_trained = False
        self.random_state = random_state
        self.use_alpha = use_alpha
        self.use_loops = use_loops
        self.metrics = {}

    @property
    def chains(self):
        """How the model describes the receptor, for labelling its scores."""
        base = "paired α/β" if self.use_alpha else "β only"
        return f"{base}, CDR1/2/3" if self.use_loops else base

    # --- Featurisation ----------------------------------------------------

    @staticmethod
    def _usable_alpha(value):
        """An α CDR3 that can actually be encoded, or None."""
        if value is None:
            return None
        text = str(value).strip().upper()
        if not text or text in {"NAN", "NONE", "NA"}:
            return None
        return text

    def resolve_loops(self, frame, chain="beta"):
        """
        (CDR1, CDR2) per row of a library, plus a tally of where each came from.

        Returns a list aligned to `frame` holding either a (cdr1, cdr2) pair or
        None, and a {"observed": n, "germline": n} count. The count is reported
        in the metrics rather than kept internal: a model trained on germline
        loops has, for every clone whose only record is a V gene call, been
        told what that gene encodes and not what the receptor carries. That is
        the right answer for a database row and the wrong one for an engineered
        receptor, and the difference is invisible in the score.
        """
        if chain == "beta":
            columns = ("v_beta", "cdr1_beta", "cdr2_beta")
        else:
            columns = ("v_alpha", "cdr1_alpha", "cdr2_alpha")
        cdr1s, cdr2s, sources = resolve_frame_loops(frame, *columns)
        loops = [None if a is None else (a, b) for a, b in zip(cdr1s, cdr2s)]
        tally = {}
        for source in sources:
            if source:
                tally[source] = tally.get(source, 0) + 1
        return loops, tally

    def _chain_blocks(self, cdr3s, loops, method):
        """Feature blocks for one chain: CDR3, then CDR1 and CDR2 if enabled."""
        blocks = [self.featurizer.get_features(
            cdr3s, method=method, length=self.CHAIN_LEN)]
        if self.use_loops:
            blocks.append(self.featurizer.get_features(
                [pair[0] for pair in loops], method=method,
                length=self.CDR1_LEN))
            blocks.append(self.featurizer.get_features(
                [pair[1] for pair in loops], method=method,
                length=self.CDR2_LEN))
        return blocks

    def _receptor_dim(self, sample, method):
        """
        Total width of the receptor blocks, measured rather than derived.

        ESM-2 returns a fixed width whatever length it is handed, so the width
        cannot be computed from the lengths; each block is measured once.
        """
        get = self.featurizer.get_features
        per_chain = get([sample], method=method, length=self.CHAIN_LEN).shape[1]
        if self.use_loops:
            per_chain += get([sample], method=method,
                             length=self.CDR1_LEN).shape[1]
            per_chain += get([sample], method=method,
                             length=self.CDR2_LEN).shape[1]
        return per_chain * (2 if self.use_alpha else 1)

    def prepare_features(self, tcr_list, peptide_list, hla_list,
                         method="blosum62", alpha_list=None,
                         loops_beta=None, loops_alpha=None):
        """
        Build the concatenated feature matrix.

        Rows that cannot be featurised are reported rather than filled in: an
        HLA with no class I pseudo-sequence, a clone with no α chain on record
        for a paired model, and — with `use_loops` — a chain whose V gene is
        missing or ambiguous, so its CDR1/CDR2 cannot be established.
        Substituting any of them would produce a score about a receptor or a
        groove that was never supplied.

        Returns (features, keep_mask).
        """
        tcr_list = list(tcr_list)
        peptide_list = list(peptide_list)
        hla_list = list(hla_list)

        if self.use_alpha:
            if alpha_list is None:
                raise ValueError(
                    "This model was trained on paired α/β receptors, so an α "
                    "chain is required to score one. Use a β-only model for "
                    "clones with no α on record.")
            alphas = [self._usable_alpha(a) for a in list(alpha_list)]
        else:
            alphas = [None] * len(tcr_list)

        n = len(tcr_list)
        if self.use_loops:
            if loops_beta is None:
                raise ValueError(
                    "This model reads CDR1/CDR2, so a β-chain loop pair is "
                    "required for every row. Resolve them with resolve_loops(), "
                    "which takes them from the V gene where the receptor's own "
                    "sequence is not on record.")
            beta_loops = list(loops_beta)
            alpha_loops = (list(loops_alpha) if self.use_alpha else [None] * n)
            if self.use_alpha and loops_alpha is None:
                raise ValueError(
                    "A paired model with CDR1/CDR2 needs α-chain loops too.")
        else:
            beta_loops = alpha_loops = [None] * n

        pseudos, keep = [], []
        for h, a, lb, la in zip(hla_list, alphas, beta_loops, alpha_loops):
            p = get_pseudo_sequence(h, strict=False)
            ok = p is not None and (a is not None or not self.use_alpha)
            if self.use_loops:
                ok = ok and lb is not None and (
                    la is not None or not self.use_alpha)
            keep.append(ok)
            pseudos.append(p)

        keep = np.asarray(keep, dtype=bool)
        if not keep.any():
            return np.empty((0, 0)), keep

        tcrs = [str(t) for t, k in zip(tcr_list, keep) if k]
        peps = [str(p) for p, k in zip(peptide_list, keep) if k]
        pseu = [p for p, k in zip(pseudos, keep) if k]

        blocks = self._chain_blocks(
            tcrs, [l for l, k in zip(beta_loops, keep) if k], method)
        if self.use_alpha:
            blocks += self._chain_blocks(
                [a for a, k in zip(alphas, keep) if k],
                [l for l, k in zip(alpha_loops, keep) if k], method)
        blocks.append(self.featurizer.get_features(
            peps, method=method, length=self.PEPTIDE_LEN))
        blocks.append(self.featurizer.get_features(
            pseu, method=method, length=self.HLA_LEN))

        return np.hstack(blocks), keep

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
        Fit a probe on the receptor block(s) alone. Binding cannot be decided
        without knowing the peptide, so a high score here indicates the two
        classes are distinguishable as sequence populations — an artifact of how
        negatives were sourced rather than a real signal.

        Read it against the headline AUC rather than on its own. The probe is
        the floor the model gets for free from provenance; whatever the model
        scores above it is what the peptide and HLA contributed. A probe at
        0.80 under a headline of 0.81 is the same finding as a probe at 0.95
        under a headline of 0.96, and neither is visible from the probe alone.

        For a paired model the probe covers both chains, so it also catches the
        artifact specific to that model: an α and a β drawn independently are
        not a receptor that ever existed, and their pairing statistics alone can
        separate generated backgrounds from sequenced ones.
        """
        try:
            tcr_dim = self._receptor_dim(str(df["cdr3"].iloc[0]), method)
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

    def _make_background_negatives(self, df, background_cdr3s, rng,
                                   background_alpha_cdr3s=None,
                                   background_v_betas=None,
                                   background_v_alphas=None):
        """
        Pair real peptide-HLA combinations with TCRs from an unrelated
        repertoire (e.g. healthy donors), which is the only sound source of
        negatives when one epitope dominates the library: essentially every
        TCR in such a library is a binder, so no valid non-binder can be drawn
        from within it.

        A paired model needs a background receptor, not a background β. Where
        the α chains come from a separate list they are matched positionally,
        which is honest for OLGA-simulated backgrounds — the two chains are
        drawn independently and the pairing is not a real cell. That is a
        limitation of the background, and `tcr_only_auc` is what detects when
        the model has learnt it.
        """
        known_binders = set(df["cdr3"].astype(str))
        betas = [str(c) for c in background_cdr3s]

        if self.use_loops and not background_v_betas:
            raise ValueError(
                "This model reads CDR1/CDR2, which are encoded by the V gene, "
                "so a background repertoire has to carry one per sequence. The "
                "OLGA helper in src/repertoire_simulator.py returns CDR3s "
                "only; pass background_v_betas alongside background_cdr3s, or "
                "train without use_loops. Deriving a V gene from a CDR3 is not "
                "an option — the germline stem is only the first few residues "
                "and several genes share it.")

        if self.use_alpha:
            if background_alpha_cdr3s is None or not len(background_alpha_cdr3s):
                return None
            alphas = [str(a) for a in background_alpha_cdr3s]
            # The two lists are aligned by position, so every step from here
            # has to move them together. Trimming to the common length comes
            # first; a short α list then truncates the background rather than
            # recycling α chains across unrelated β chains.
            n = min(len(betas), len(alphas))
            pool = pd.DataFrame({"cdr3": betas[:n], "cdr3_alpha": alphas[:n]})
        else:
            pool = pd.DataFrame({"cdr3": betas})

        # V genes are aligned to their own chain's list, so they are trimmed to
        # the pool's length before any de-duplication moves rows about.
        if background_v_betas is not None:
            pool["v_beta"] = [str(v) for v in background_v_betas][:len(pool)]
        if self.use_alpha and background_v_alphas is not None:
            pool["v_alpha"] = [str(v) for v in background_v_alphas][:len(pool)]

        # De-duplicate whatever counts as one background entry: a β for the
        # β-only model, a whole receptor for the paired one. Collapsing
        # repeated β chains on their own would drop rows from the β column
        # while leaving the α column intact, shifting every following α onto a
        # β it was never sequenced with — which is the pairing artifact this
        # background exists to avoid, reintroduced silently.
        pool = pool.drop_duplicates()
        pool = pool[~pool["cdr3"].isin(known_binders)]
        if pool.empty:
            return None

        background = pool["cdr3"].to_numpy()
        alpha_background = (pool["cdr3_alpha"].to_numpy()
                            if self.use_alpha else None)
        v_background = {c: pool[c].to_numpy()
                        for c in ("v_beta", "v_alpha") if c in pool.columns}

        n = len(df)
        pair_idx = rng.integers(0, n, size=n)
        tcr_idx = rng.integers(0, len(background), size=n)
        out = pd.DataFrame({
            "cdr3": background[tcr_idx],
            "peptide": df["peptide"].to_numpy()[pair_idx],
            "mhc_allele": df["mhc_allele"].to_numpy()[pair_idx],
        })
        if alpha_background is not None:
            out["cdr3_alpha"] = alpha_background[tcr_idx]
        for column, values in v_background.items():
            out[column] = values[tcr_idx]
        return out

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

        A third applies to the paired model: the α travels with its own β. The
        receptor is what is being mismatched against a peptide, so splitting a
        clonotype would invent a chimeric TCR and teach the model that such
        chimeras are non-binders.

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

        out = pd.DataFrame({
            "cdr3": cdr3s[tcr_idx][keep],
            "peptide": peptides[pair_idx][keep],
            "mhc_allele": alleles[pair_idx][keep],
        })
        if self.use_alpha:
            out["cdr3_alpha"] = df["cdr3_alpha"].to_numpy()[tcr_idx][keep]
        # The loops belong to the receptor, so they travel with the TCR index
        # and not the peptide index. Carrying the V gene across rather than
        # re-deriving it later keeps a shuffled negative the same receptor it
        # was drawn from — mismatched against a peptide, which is the point,
        # but not recombined into a chimera.
        for column in ("v_beta", "cdr1_beta", "cdr2_beta",
                       "v_alpha", "cdr1_alpha", "cdr2_alpha"):
            if column in df.columns:
                out[column] = df[column].to_numpy()[tcr_idx][keep]
        return out

    # --- Training ---------------------------------------------------------

    def _paired_rows_only(self, df):
        """Restrict a library to clones whose α chain is on record."""
        if "cdr3_alpha" not in df.columns:
            raise ValueError(
                "A paired α/β model needs a 'cdr3_alpha' column. Rebuild the "
                "library with `python -m src.data_loader`, which carries the "
                "α chain across for clones sequenced as pairs.")
        alpha = df["cdr3_alpha"].map(self._usable_alpha)
        kept = df[alpha.notna()].copy()
        kept["cdr3_alpha"] = alpha[alpha.notna()]
        if kept.empty:
            raise ValueError(
                "No rows in this library carry a paired α chain, so an α/β "
                "model cannot be trained. Most public data is bulk-sequenced "
                "and reads one chain per cell; train the β-only model instead.")
        return kept

    def train_on_library(self, df, method="blosum62", test_size=0.2,
                         background_cdr3s=None, background_alpha_cdr3s=None,
                         background_v_betas=None, background_v_alphas=None):
        """
        Train on positives from the library plus generated negatives, holding
        out a test split grouped by CDR3β.

        Grouping matters: the same CDR3 appears many times in VDJdb, so a plain
        random split would put copies of one sequence on both sides and inflate
        every metric reported here. β keys the group even for a paired model —
        one β paired with several α chains is a family of related clonotypes,
        and splitting it would put near-copies of a receptor on both sides.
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

        n_before_alpha = len(df)
        n_dropped_missing_alpha = 0
        if self.use_alpha:
            df = self._paired_rows_only(df)
            n_dropped_missing_alpha = n_before_alpha - len(df)

        rng = np.random.default_rng(self.random_state)

        neg_df = None
        negative_source = None
        if background_cdr3s is not None and len(background_cdr3s):
            neg_df = self._make_background_negatives(
                df, background_cdr3s, rng,
                background_alpha_cdr3s=background_alpha_cdr3s,
                background_v_betas=background_v_betas,
                background_v_alphas=background_v_alphas)
            negative_source = "background repertoire"
        if neg_df is None or neg_df.empty:
            neg_df = self._make_negatives(df, rng)
            negative_source = "within-library shuffle"

        alpha_pos = df["cdr3_alpha"] if self.use_alpha else None
        alpha_neg = neg_df["cdr3_alpha"] if self.use_alpha else None

        loop_tally = {}
        if self.use_loops:
            pos_lb, tally_pos = self.resolve_loops(df, "beta")
            neg_lb, tally_neg = self.resolve_loops(neg_df, "beta")
            pos_la = neg_la = None
            if self.use_alpha:
                pos_la, tally_pa = self.resolve_loops(df, "alpha")
                neg_la, tally_na = self.resolve_loops(neg_df, "alpha")
                for source, count in list(tally_pa.items()):
                    tally_pos[source] = tally_pos.get(source, 0) + count
            loop_tally = {k: tally_pos.get(k, 0) + tally_neg.get(k, 0)
                          for k in set(tally_pos) | set(tally_neg)}
        else:
            pos_lb = neg_lb = pos_la = neg_la = None

        pos_x, pos_keep = self.prepare_features(
            df["cdr3"], df["peptide"], df["mhc_allele"], method=method,
            alpha_list=alpha_pos, loops_beta=pos_lb, loops_alpha=pos_la)
        neg_x, neg_keep = self.prepare_features(
            neg_df["cdr3"], neg_df["peptide"], neg_df["mhc_allele"],
            method=method, alpha_list=alpha_neg,
            loops_beta=neg_lb, loops_alpha=neg_la)

        n_dropped = int((~pos_keep).sum())
        if pos_x.shape[0] == 0:
            raise ValueError(
                "No rows had a usable class I HLA allele. Check the "
                "'mhc_allele' column — class II alleles are not supported."
            )

        # A library presenting one peptide has no non-binders to shuffle out of
        # itself: every pairing the shuffler can draw is a pair it already
        # knows binds. Say that, rather than failing later inside numpy on a
        # zero-width feature matrix.
        if neg_x.shape[0] == 0:
            raise ValueError(
                "No non-binders could be built for this library. Every "
                "TCR/peptide pairing available to shuffle is already a known "
                "binder, which is what happens when the selected antigens "
                "present a single peptide. Supply a background repertoire of "
                "TCRs from an unrelated source to serve as non-binders."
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
        # Measured on the binders alone: if they are variations on one receptor
        # rather than a repertoire, every downstream number is about that and
        # no choice of negatives can repair it.
        family_fraction = dominant_family_fraction(
            df["cdr3"].to_numpy()[pos_keep])

        metrics = {
            "n_samples": int(len(X)),
            "n_features": int(X.shape[1]),
            "n_positive": int(len(pos_x)),
            "n_negative": int(len(neg_x)),
            "negative_source": negative_source,
            "n_dropped_unusable_hla": n_dropped,
            "peptide_shortcut_auc": shortcut,
            "positive_family_fraction": family_fraction,
            "chains": self.chains,
            "uses_alpha": bool(self.use_alpha),
            "uses_loops": bool(self.use_loops),
        }
        if self.use_loops:
            # Which rows carried their own loops and which were handed their V
            # gene's. A library of database rows is almost entirely germline,
            # and a germline loop cannot distinguish an engineered receptor
            # from the one it was derived from.
            metrics["loop_source_counts"] = loop_tally
        if self.use_alpha:
            metrics["n_dropped_missing_alpha"] = int(n_dropped_missing_alpha)

        warnings = []
        if shortcut is not None and shortcut > 0.6:
            warnings.append(
                f"Peptide identity alone separates the classes at AUC "
                f"{shortcut:.3f}, so the scores below are inflated by the way "
                f"negatives were generated rather than reflecting TCR binding. "
                + ("Supply a background repertoire via background_cdr3s."
                   if negative_source == "within-library shuffle"
                   else "Check the class balance of the library.")
            )

        # A library in which one peptide dominates leaves the shuffler almost
        # nothing to draw: nearly every pairing it invents is already a known
        # binder and gets discarded, so the few negatives that survive are the
        # rare peptides rather than a sample of non-binders.
        n_pos, n_neg = len(pos_x), len(neg_x)
        if n_neg and min(n_pos, n_neg) < 0.2 * max(n_pos, n_neg):
            warnings.append(
                f"The classes are {n_pos:,} positives against {n_neg:,} "
                f"negatives. "
                + ("Shuffling within a library this dominated by one peptide "
                   "discards nearly every pair it draws as a known binder, so "
                   "the surviving negatives are the rare peptides rather than "
                   "a sample of non-binders. Supply a background repertoire."
                   if negative_source == "within-library shuffle"
                   else "Scores on a split this imbalanced are dominated by "
                        "the majority class.")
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
            headline = metrics["roc_auc"]
            # What knowing the peptide and HLA was worth. Reported alongside
            # the headline because on its own the headline cannot distinguish a
            # model that learned binding from one that learned which dataset a
            # sequence came from.
            gain = (None if tcr_only is None or headline is None
                    else headline - tcr_only)
            metrics["context_gain"] = gain

            # Two distinct failures, either of which makes the headline
            # unreliable: the model never used the peptide, or the two classes
            # are separable populations regardless of what it used. The second
            # is only checkable on its own when the headline is missing.
            no_context = gain is not None and gain < self.MIN_CONTEXT_GAIN
            separable = (tcr_only is not None
                         and tcr_only > self.POPULATION_SEPARABLE_AUC)
            if no_context or separable:
                # The probe only proves the two TCR sets are different
                # populations. Which set is at fault decides what the user has
                # to change, so name it rather than always blaming the
                # negatives: swapping in a better background does nothing when
                # the binders themselves are one mutational family.
                if family_fraction is not None and family_fraction > 0.5:
                    cause = (
                        f"{family_fraction:.0%} of the binders sit in a single "
                        f"cluster of sequences within one substitution of each "
                        f"other, which is a mutational scan of one receptor "
                        f"rather than a repertoire. Any set of non-binders is "
                        f"separable from one family, so a different background "
                        f"will not fix this — train on an antigen whose binders "
                        f"come from many independent TCRs."
                    )
                elif negative_source == "background repertoire":
                    cause = (
                        "The background TCRs come from a different population "
                        "than the binders. Randomly generated CDR3s do this; "
                        "so does a background drawn from a different study or "
                        "sequencing pipeline. Use a background sequenced the "
                        "same way as the binders."
                    )
                    if self.use_alpha:
                        cause += (
                            " For a paired model it also happens when the "
                            "background's α and β chains were generated "
                            "independently: no cell pairs its chains that way, "
                            "and the model can separate the classes on that "
                            "alone. A background of sequenced paired clones "
                            "removes it."
                        )
                else:
                    cause = (
                        "The negatives were shuffled from within the library, "
                        "so they are not an independent population. Supply a "
                        "real background repertoire via background_cdr3s."
                    )
                if no_context:
                    finding = (
                        f"The TCR sequence alone reaches AUC {tcr_only:.3f} "
                        f"against a headline of {headline:.3f}, so knowing the "
                        f"peptide and HLA was worth {gain:+.3f} to the model. "
                        f"Binding cannot be decided without the peptide, so a "
                        f"margin this small means the headline number is "
                        f"measuring which population a sequence came from "
                        f"rather than whether it binds."
                    )
                else:
                    finding = (
                        f"The TCR sequence alone separates binders from "
                        f"non-binders at AUC {tcr_only:.3f}, without any "
                        f"peptide or HLA context, so the two classes are "
                        f"different sequence populations and the headline AUC "
                        f"is inflated by that difference."
                    )
                warnings.append(f"{finding} {cause}")

            # Refit on everything now that the estimate is recorded
            self.model.fit(X, y)

        if warnings:
            metrics["warning"] = " ".join(warnings)

        self.is_trained = True
        self.featurization_method = method
        self.metrics = metrics
        return metrics

    # --- Inference --------------------------------------------------------

    def predict_affinity(self, tcr, peptide, hla, method="blosum62", alpha=None,
                         v_beta=None, v_alpha=None,
                         cdr1_beta=None, cdr2_beta=None,
                         cdr1_alpha=None, cdr2_alpha=None):
        """
        Predict binding probability.

        Returns None for a row the model cannot featurise — an unusable allele,
        or a missing α chain on a paired model — rather than a neutral-looking
        number.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Affinity model is not trained. Call train_on_library first.")

        is_single = isinstance(tcr, str)
        if is_single:
            tcr, peptide, hla = [tcr], [peptide], [hla]
            alpha = [alpha] if alpha is not None else None
            # A single receptor's V genes and loops arrive as bare strings;
            # wrap them so the batch path below sees one-row columns.
            v_beta = [v_beta] if isinstance(v_beta, str) else v_beta
            v_alpha = [v_alpha] if isinstance(v_alpha, str) else v_alpha
            cdr1_beta = [cdr1_beta] if isinstance(cdr1_beta, str) else cdr1_beta
            cdr2_beta = [cdr2_beta] if isinstance(cdr2_beta, str) else cdr2_beta
            cdr1_alpha = [cdr1_alpha] if isinstance(cdr1_alpha, str) else cdr1_alpha
            cdr2_alpha = [cdr2_alpha] if isinstance(cdr2_alpha, str) else cdr2_alpha

        if self.use_alpha and alpha is None:
            raise ValueError(
                "This model scores paired α/β receptors, so a CDR3α is "
                "required. Score β-only clones with the β-only model, which "
                "reports a different and less informed number rather than "
                "pretending the α chain does not matter.")

        loops_beta = loops_alpha = None
        if self.use_loops:
            frame = pd.DataFrame({"cdr3": list(tcr)})
            for name, values in (("v_beta", v_beta), ("cdr1_beta", cdr1_beta),
                                 ("cdr2_beta", cdr2_beta),
                                 ("v_alpha", v_alpha), ("cdr1_alpha", cdr1_alpha),
                                 ("cdr2_alpha", cdr2_alpha)):
                if values is not None:
                    frame[name] = list(values)
            loops_beta, _ = self.resolve_loops(frame, "beta")
            if self.use_alpha:
                loops_alpha, _ = self.resolve_loops(frame, "alpha")

        X, keep = self.prepare_features(
            tcr, peptide, hla, method=method, alpha_list=alpha,
            loops_beta=loops_beta, loops_alpha=loops_alpha)

        out = np.full(len(tcr), np.nan)
        if X.shape[0]:
            out[keep] = self.model.predict_proba(X)[:, 1]

        if is_single:
            return None if np.isnan(out[0]) else float(out[0])
        return out
