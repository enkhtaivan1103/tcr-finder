import numpy as np
import pandas as pd
import pytest

from src.affinity_predictor import TCRAffinityPredictor
from src.classifier import REJECT_CLASS, TCRClassifier
from src.preprocessor import TCRPreprocessor
from src.repertoire_analyzer import RepertoireAnalyzer

AA = "ACDEFGHIKLMNPQRSTVWY"


def make_library(n_per_class=60, seed=0):
    """Small library with a motif per epitope, plus deliberate duplicate CDR3s."""
    rng = np.random.default_rng(seed)
    motifs = {"MAGE-A4": "LGET", "EGFR": "APGT", "KRAS": "SLGY"}
    peptides = {"MAGE-A4": "GVYDGREHTV", "EGFR": "ITDFGLAKLL", "KRAS": "VVVGADGVGK"}
    rows = []
    for epitope, motif in motifs.items():
        for i in range(n_per_class):
            filler = "".join(rng.choice(list(AA), size=6))
            cdr3 = "C" + filler[:3] + motif + filler[3:] + "F"
            rows.append({
                "cdr3": cdr3,
                "epitope": epitope,
                "peptide": peptides[epitope],
                "mhc_allele": "HLA-A*02:01",
            })
            if i % 10 == 0:            # duplicate, to exercise grouped splitting
                rows.append(rows[-1].copy())
    return pd.DataFrame(rows)


class TestClassifier:
    def test_returns_multiclass_probabilities(self):
        lib = make_library()
        clf = TCRClassifier(n_estimators=25)
        classes, metrics = clf.train(lib)

        assert set(classes) == {"MAGE-A4", "EGFR", "KRAS"}
        probs = clf.predict_specificity(lib["cdr3"].head(5).tolist())
        assert probs.shape == (5, 3)
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_reports_majority_baseline_alongside_accuracy(self):
        """Accuracy is uninterpretable on imbalanced repertoire data without
        the baseline next to it."""
        _, metrics = TCRClassifier(n_estimators=25).train(make_library())
        assert metrics["majority_class_baseline"] is not None
        assert 0 < metrics["majority_class_baseline"] < 1
        assert metrics["macro_f1"] is not None

    def test_split_is_grouped_so_duplicates_cannot_leak(self):
        lib = make_library()
        from sklearn.model_selection import GroupShuffleSplit
        from src.sequence_grouping import make_groups

        groups, _ = make_groups(lib["cdr3"].tolist(), mode="cdr3")
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                      .split(np.zeros(len(lib)), lib["epitope"], groups=groups))
        train_seqs = set(lib["cdr3"].to_numpy()[tr])
        test_seqs = set(lib["cdr3"].to_numpy()[te])
        assert train_seqs.isdisjoint(test_seqs)

    def test_single_antigen_is_diagnosed_as_such_not_as_too_little_data(self):
        """A one-antigen library can be enormous; reporting it as too small
        sends the user looking for data they already have."""
        lib = make_library()
        lib = lib[lib["epitope"] == "MAGE-A4"]
        _, metrics = TCRClassifier(n_estimators=10).train(lib)

        assert metrics["single_class"] is True
        assert metrics["accuracy"] is None
        assert "MAGE-A4" in metrics["evaluation"]
        assert "too small" not in metrics["evaluation"]

    def test_multiclass_training_is_not_flagged_as_single_class(self):
        _, metrics = TCRClassifier(n_estimators=25).train(make_library())
        assert metrics["single_class"] is False

    def test_tiny_dataset_reports_skipped_evaluation_instead_of_a_fake_score(self):
        tiny = pd.DataFrame({
            "cdr3": ["CASSLGETQYF", "CASSAPGTQYF"],
            "epitope": ["MAGE-A4", "EGFR"],
        })
        _, metrics = TCRClassifier(n_estimators=10).train(tiny)
        assert metrics["accuracy"] is None
        assert "skipped" in metrics["evaluation"]


class TestAffinityPredictor:
    def test_negatives_keep_peptide_and_hla_together(self):
        """Reassigning the peptide alone creates peptide-HLA pairs that never
        occur, which the model detects instead of learning TCR binding."""
        lib = make_library()
        rng = np.random.default_rng(0)
        neg = TCRAffinityPredictor()._make_negatives(lib, rng)

        real_pairs = set(zip(lib["peptide"], lib["mhc_allele"]))
        for pair in zip(neg["peptide"], neg["mhc_allele"]):
            assert pair in real_pairs

    def test_negatives_are_not_known_binders(self):
        lib = make_library()
        rng = np.random.default_rng(0)
        neg = TCRAffinityPredictor()._make_negatives(lib, rng)
        known = set(zip(lib["cdr3"], lib["peptide"]))
        assert not any(p in known for p in zip(neg["cdr3"], neg["peptide"]))

    def test_reports_leakage_diagnostics(self):
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(make_library())
        assert m["peptide_shortcut_auc"] is not None
        assert m["roc_auc"] is not None
        assert m["negative_source"] == "within-library shuffle"

    def test_flags_synthetic_background_as_an_artifact(self):
        """Random background CDR3s are separable from real ones on sequence
        alone, which would otherwise show up as a near-perfect AUC."""
        rng = np.random.default_rng(1)
        junk = ["".join(rng.choice(list(AA), size=14)) for _ in range(400)]
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(
            make_library(), background_cdr3s=junk)

        assert m["negative_source"] == "background repertoire"
        if m["tcr_only_auc"] is not None and m["tcr_only_auc"] > 0.9:
            assert "warning" in m

    def test_context_gain_is_the_headline_minus_the_tcr_only_probe(self):
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(make_library())
        assert m["context_gain"] == pytest.approx(
            m["roc_auc"] - m["tcr_only_auc"])

    def test_a_model_that_never_used_the_peptide_is_flagged(self):
        """The probe judged against a fixed ceiling misses the ordinary case.
        Here binders and non-binders come from one population and the peptide
        is assigned at random, so the model has nothing to learn — but the
        probe sits near 0.5, far under any absolute threshold. What gives it
        away is that the probe matches the headline: the peptide and HLA bought
        the model nothing, and binding cannot be decided without them."""
        rng = np.random.default_rng(0)
        draw = lambda n, r: ["CAS" + "".join(r.choice(list(AA), size=8)) + "F"
                             for _ in range(n)]
        peptides = rng.choice(["GVYDGREHTV", "ITDFGLAKLL"], size=400)
        lib = pd.DataFrame({
            "cdr3": draw(400, rng),
            "epitope": "X",
            "peptide": peptides,
            "mhc_allele": "HLA-A*02:01",
        })
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(
            lib, background_cdr3s=draw(400, np.random.default_rng(50)))

        assert m["tcr_only_auc"] < TCRAffinityPredictor.POPULATION_SEPARABLE_AUC
        assert m["context_gain"] < TCRAffinityPredictor.MIN_CONTEXT_GAIN
        assert "warning" in m
        assert "was worth" in m["warning"]

    def test_a_model_that_did_use_the_peptide_is_not_flagged(self):
        """The complement: the warning has to stay quiet when the peptide
        actually carried the label, or it says nothing by always firing."""
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(make_library())

        assert m["context_gain"] > TCRAffinityPredictor.MIN_CONTEXT_GAIN
        assert "warning" not in m

    def test_one_binder_family_is_blamed_on_the_binders_not_the_background(self):
        """Positives that are a mutational scan of one receptor are separable
        from any background, so telling the user to change the background
        sends them to fix the half that is not broken."""
        scan = ["CASSLGETQYF"[:i] + aa + "CASSLGETQYF"[i + 1:]
                for i in range(1, 11) for aa in AA]
        lib = pd.DataFrame({
            "cdr3": scan,
            "epitope": ["MAGE-A4"] * len(scan),
            "peptide": ["GVYDGREHTV"] * len(scan),
            "mhc_allele": ["HLA-A*02:01"] * len(scan),
        })
        rng = np.random.default_rng(3)
        background = ["C" + "".join(rng.choice(list(AA), size=12)) + "F"
                      for _ in range(len(scan))]

        m = TCRAffinityPredictor(n_estimators=25).train_on_library(
            lib, background_cdr3s=background)

        assert m["positive_family_fraction"] > 0.5
        if m["tcr_only_auc"] is not None and m["tcr_only_auc"] > 0.9:
            assert "binders" in m["warning"]
            assert "will not fix this" in m["warning"]

    def test_a_library_of_one_peptide_refuses_instead_of_failing_in_numpy(self):
        """With one peptide every pairing the shuffler can draw is a known
        binder, so no non-binders exist to train against."""
        lib = make_library().assign(
            peptide="GVYDGREHTV", mhc_allele="HLA-A*02:01")

        with pytest.raises(ValueError, match="background repertoire"):
            TCRAffinityPredictor(n_estimators=25).train_on_library(lib)

    def test_negatives_swamped_by_positives_are_reported(self):
        """One dominant peptide with a rare second one leaves only the rare
        pairings shuffleable, so the negatives are a sliver of the data."""
        lib = make_library(n_per_class=200).assign(
            peptide="GVYDGREHTV", mhc_allele="HLA-A*02:01")
        lib.iloc[:2, lib.columns.get_loc("peptide")] = "ITDFGLAKLL"
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(lib)

        assert m["n_negative"] < 0.2 * m["n_positive"]
        assert "Supply a background repertoire" in m["warning"]

    def test_unusable_hla_is_dropped_not_defaulted(self):
        lib = make_library()
        lib.loc[lib.index[:20], "mhc_allele"] = "HLA-DQA1*05:01"  # class II
        m = TCRAffinityPredictor(n_estimators=25).train_on_library(lib)
        assert m["n_dropped_unusable_hla"] == 20

    def test_prediction_returns_none_for_unusable_allele(self):
        pred = TCRAffinityPredictor(n_estimators=25)
        pred.train_on_library(make_library())
        assert pred.predict_affinity(
            "CASSLGETQYF", "GVYDGREHTV", "HLA-DQA1*05:01") is None
        score = pred.predict_affinity("CASSLGETQYF", "GVYDGREHTV", "HLA-A*02:01")
        assert 0.0 <= score <= 1.0

    def test_untrained_model_raises_rather_than_returning_a_neutral_score(self):
        with pytest.raises(RuntimeError):
            TCRAffinityPredictor().predict_affinity(
                "CASSLGETQYF", "GVYDGREHTV", "HLA-A*02:01")


class TestRepertoireAnalyzer:
    def setup_method(self):
        self.patient = pd.DataFrame({
            "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "CASSYSLGYTF"],
            "count": [500, 50, 10],
        })
        self.healthy = pd.DataFrame({
            "cdr3": ["CASSLGETQYF", "CASSLAPGTTNEKLFF", "OTHERSEQ"],
            "count": [1, 10, 100],
        })

    def test_does_not_mutate_caller_frames(self):
        pat, hel = self.patient.copy(), self.healthy.copy()
        RepertoireAnalyzer().calculate_expansion(pat, hel)
        pd.testing.assert_frame_equal(pat, self.patient)
        pd.testing.assert_frame_equal(hel, self.healthy)

    def test_expanded_clone_ranks_above_contracted_one(self):
        res = RepertoireAnalyzer().calculate_expansion(self.patient, self.healthy)
        idx = res.set_index("cdr3")["expansion_index"]
        assert idx["CASSLGETQYF"] > idx["CASSLAPGTTNEKLFF"]

    def test_repeated_clones_are_collapsed_not_multiplied(self):
        pat = pd.DataFrame({"cdr3": ["AAA", "AAA", "BBB"], "count": [10, 20, 5]})
        hel = pd.DataFrame({"cdr3": ["AAA", "AAA"], "count": [1, 1]})
        res = RepertoireAnalyzer().calculate_expansion(pat, hel)
        assert len(res) == 2
        assert res.set_index("cdr3").loc["AAA", "count_patient"] == 30

    def test_missing_column_is_reported_clearly(self):
        with pytest.raises(ValueError, match="count"):
            RepertoireAnalyzer().calculate_expansion(
                pd.DataFrame({"cdr3": ["AAA"]}), self.healthy)

    def test_scores_and_ranks_with_a_classifier(self):
        lib = make_library()
        clf = TCRClassifier(n_estimators=25)
        clf.train(lib)
        pat = pd.DataFrame({"cdr3": lib["cdr3"].head(20), "count": range(20, 40)})
        hel = pd.DataFrame({"cdr3": lib["cdr3"].tail(20), "count": [1] * 20})

        res = RepertoireAnalyzer(classifier=clf).identify_active_tcrs(pat, hel)
        assert "effectiveness_score" in res
        assert "best_antigen" in res
        assert res["effectiveness_score"].is_monotonic_decreasing
        assert res["specificity_score"].between(0, 1).all()


class TestSingleAntigenRanking:
    def test_one_antigen_model_does_not_fabricate_a_specificity_score(self):
        """A model fitted on one antigen returns 1.0 for everything; carrying
        that into the table would rank clones by a certainty about nothing."""
        lib = make_library()
        lib = lib[lib["epitope"] == "MAGE-A4"]
        clf = TCRClassifier(n_estimators=10)
        clf.train(lib)

        pat = pd.DataFrame({"cdr3": lib["cdr3"].head(10), "count": range(10, 20)})
        hel = pd.DataFrame({"cdr3": lib["cdr3"].tail(10), "count": [1] * 10})
        res = RepertoireAnalyzer(classifier=clf).identify_active_tcrs(pat, hel)

        assert res["specificity_score"].isna().all()
        assert res["effectiveness_score"].isna().all()
        assert res["expansion_index"].is_monotonic_decreasing


class TestPreprocessor:
    def test_lowercase_input_is_kept(self):
        df = pd.DataFrame({"cdr3": ["casslgetqyf"], "epitope": ["mage-a4"]})
        out = TCRPreprocessor().clean_sequences(df)
        assert len(out) == 1
        assert out.iloc[0]["cdr3"] == "CASSLGETQYF"

    def test_invalid_residues_and_lengths_are_dropped(self):
        df = pd.DataFrame({
            "cdr3": ["CASSLGETQYF", "CASS*GETQYF", "CAS", "X" * 40],
            "epitope": ["A"] * 4,
        })
        out = TCRPreprocessor().clean_sequences(df)
        assert out["cdr3"].tolist() == ["CASSLGETQYF"]

    def test_does_not_mutate_input(self):
        df = pd.DataFrame({"cdr3": ["casslgetqyf"], "epitope": ["mage-a4"]})
        before = df.copy()
        TCRPreprocessor().clean_sequences(df)
        pd.testing.assert_frame_equal(df, before)

    def test_an_unusable_alpha_is_emptied_and_the_row_kept(self):
        """The clone is still a valid β-only record. Left in place, an α of
        junk residues would featurise as a block of zeros — a receptor with no
        α chain, scored by the paired model as though it had one."""
        df = pd.DataFrame({
            "cdr3": ["CASSLGETQYF"] * 3,
            "epitope": ["MAGE-A4"] * 3,
            "cdr3_alpha": ["cavmdsnyqliw", "CAV*DSNYQLIW", "CAV"],
        })
        out = TCRPreprocessor().clean_sequences(df)

        assert len(out) == 3, "a bad α must not cost the β clone its row"
        assert out["cdr3_alpha"].tolist()[0] == "CAVMDSNYQLIW"
        assert out["cdr3_alpha"].isna().tolist() == [False, True, True]


def make_paired_library(n_per_class=60, seed=0):
    """The same library with an α chain per clone, as single-cell data gives."""
    rng = np.random.default_rng(seed + 100)
    lib = make_library(n_per_class=n_per_class, seed=seed)
    # One α per distinct β, so a clonotype is consistent wherever it recurs.
    alphas = {b: "CAV" + "".join(rng.choice(list(AA), size=8)) + "F"
              for b in lib["cdr3"].unique()}
    return lib.assign(cdr3_alpha=lib["cdr3"].map(alphas))


class TestPairedAffinityPredictor:
    """
    The α/β model exists because CDR3α contacts roughly half the peptide, which
    a β-only model cannot see. It is an addition rather than a replacement:
    only clones sequenced as pairs can train or score it, so what it must never
    do is invent an α for a clone that has none.
    """

    def test_the_alpha_chain_widens_the_feature_vector(self):
        lib = make_paired_library()
        beta = TCRAffinityPredictor(n_estimators=10).train_on_library(lib)
        paired = TCRAffinityPredictor(
            n_estimators=10, use_alpha=True).train_on_library(lib)

        chain_block = TCRAffinityPredictor().featurizer.get_features(
            ["CASSLGETQYF"], method="blosum62", length=20).shape[1]
        assert paired["n_features"] == beta["n_features"] + chain_block
        assert paired["chains"] == "paired α/β"
        assert beta["chains"] == "β only"

    def test_negatives_mismatch_receptors_not_chains(self):
        """Splitting a clonotype would invent a chimeric TCR and teach the
        model that chimeras are what non-binders look like."""
        lib = make_paired_library()
        neg = TCRAffinityPredictor(use_alpha=True)._make_negatives(
            lib, np.random.default_rng(0))

        real_receptors = set(zip(lib["cdr3"], lib["cdr3_alpha"]))
        assert all(pair in real_receptors
                   for pair in zip(neg["cdr3"], neg["cdr3_alpha"]))

    def test_rows_with_no_alpha_are_excluded_rather_than_filled_in(self):
        lib = make_paired_library()
        lib.loc[lib.index[:40], "cdr3_alpha"] = None
        m = TCRAffinityPredictor(
            n_estimators=10, use_alpha=True).train_on_library(lib)

        assert m["n_dropped_missing_alpha"] == 40
        assert m["n_positive"] == len(lib) - 40

    def test_a_beta_only_library_is_refused_with_a_usable_message(self):
        """Silently training on nothing, or on a column of NaN encoded as
        zeros, would produce a model that scores every receptor identically."""
        with pytest.raises(ValueError, match="paired α chain"):
            TCRAffinityPredictor(n_estimators=10, use_alpha=True).train_on_library(
                make_paired_library().assign(cdr3_alpha=None))

        with pytest.raises(ValueError, match="cdr3_alpha"):
            TCRAffinityPredictor(n_estimators=10, use_alpha=True).train_on_library(
                make_library())

    def test_scoring_without_an_alpha_raises_instead_of_guessing(self):
        pred = TCRAffinityPredictor(n_estimators=10, use_alpha=True)
        pred.train_on_library(make_paired_library())

        with pytest.raises(ValueError, match="CDR3α is required"):
            pred.predict_affinity("CASSLGETQYF", "GVYDGREHTV", "HLA-A*02:01")

    def test_an_unusable_alpha_returns_none_not_a_number(self):
        """An α of empty string or junk residues encodes as a block of zeros —
        a receptor with no α chain, scored as though it had one."""
        pred = TCRAffinityPredictor(n_estimators=10, use_alpha=True)
        pred.train_on_library(make_paired_library())

        assert pred.predict_affinity(
            "CASSLGETQYF", "GVYDGREHTV", "HLA-A*02:01", alpha="") is None
        score = pred.predict_affinity(
            "CASSLGETQYF", "GVYDGREHTV", "HLA-A*02:01", alpha="CAVNTPPFYF")
        assert 0.0 <= score <= 1.0

    def test_a_background_with_no_alpha_falls_back_to_shuffling(self):
        """Half a receptor is not a non-binder. Rather than pairing background
        β chains with α chains from the library, the sampler declines."""
        rng = np.random.default_rng(1)
        beta_only = ["C" + "".join(rng.choice(list(AA), size=12)) + "F"
                     for _ in range(200)]
        m = TCRAffinityPredictor(
            n_estimators=10, use_alpha=True).train_on_library(
                make_paired_library(), background_cdr3s=beta_only)

        assert m["negative_source"] == "within-library shuffle"

    def test_a_paired_background_is_used_as_whole_receptors(self):
        rng = np.random.default_rng(2)
        beta_bg = ["CASS" + "".join(rng.choice(list(AA), size=7)) + "F"
                   for _ in range(200)]
        alpha_bg = ["CAVS" + "".join(rng.choice(list(AA), size=7)) + "F"
                    for _ in range(200)]
        m = TCRAffinityPredictor(
            n_estimators=10, use_alpha=True).train_on_library(
                make_paired_library(), background_cdr3s=beta_bg,
                background_alpha_cdr3s=alpha_bg)

        assert m["negative_source"] == "background repertoire"
        # Independently generated chains are not a receptor any cell made, and
        # the probe that catches that has to cover both chain blocks.
        if m.get("tcr_only_auc") is not None and m["tcr_only_auc"] > 0.9:
            assert "independently" in m["warning"]

    def test_a_repeated_background_beta_does_not_shift_the_alpha_chains(self):
        """The β and α background lists are aligned by position, so collapsing
        duplicate β chains on their own slides every following α onto a β it
        was never sequenced with — fabricating the pairings the background was
        chosen to supply, and reintroducing exactly the artifact a background of
        real receptors exists to remove."""
        betas = ["CASSAAAAAAF", "CASSAAAAAAF", "CASSBBBBBBF", "CASSCCCCCCF"]
        alphas = ["CAVAAAAAAAF", "CAVZZZZZZZF", "CAVBBBBBBBF", "CAVCCCCCCCF"]
        lib = make_paired_library()

        neg = TCRAffinityPredictor(use_alpha=True)._make_background_negatives(
            lib, betas, np.random.default_rng(0),
            background_alpha_cdr3s=alphas)

        supplied = set(zip(betas, alphas))
        produced = set(zip(neg["cdr3"], neg["cdr3_alpha"]))
        assert produced <= supplied, f"fabricated pairings: {produced - supplied}"
        # The same β sequenced with two different α chains is two receptors,
        # so de-duplication must not collapse it to one.
        assert produced == supplied

    def test_a_beta_only_background_still_deduplicates_on_the_beta(self):
        """Pair-wise de-duplication is for the paired model. Without an α
        column a repeated β is the same background entry twice."""
        betas = ["CASSAAAAAAF", "CASSAAAAAAF", "CASSBBBBBBF"]
        neg = TCRAffinityPredictor()._make_background_negatives(
            make_library(), betas, np.random.default_rng(0))

        assert set(neg["cdr3"]) <= {"CASSAAAAAAF", "CASSBBBBBBF"}
        assert "cdr3_alpha" not in neg.columns


def make_background(n=120, seed=7):
    """Background CDR3s that are not in `make_library`: a different motif."""
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n):
        filler = "".join(rng.choice(list(AA), size=8))
        seqs.append("C" + filler + "WDTQ" + "F")
    return seqs


class TestOpenSetSpecificity:
    """A closed-set model spreads 1.0 across the trained antigens, so every
    sequence — including a non-binder — comes back with a confident antigen.
    The rejection class is what lets the probability leave the antigens."""

    def test_closed_set_probabilities_leave_no_room_for_a_non_binder(self):
        clf = TCRClassifier(n_estimators=25)
        clf.train(make_library())

        assert clf.is_open_set is False
        assert clf.metrics["open_set"] is False
        probs = clf.predict_specificity(make_background(5))
        # The complaint, demonstrated: sequences from a different population
        # still sum to 1 over the antigens.
        assert np.allclose(probs.sum(axis=1), 1.0)
        assert probs.max(axis=1).min() > 1 / 3

    def test_background_adds_a_rejection_class(self):
        clf = TCRClassifier(n_estimators=25)
        classes, metrics = clf.train(
            make_library(), background_cdr3s=make_background())

        assert REJECT_CLASS in classes
        assert clf.is_open_set is True
        assert set(clf.antigen_classes_) == {"MAGE-A4", "EGFR", "KRAS"}
        assert metrics["open_set"] is True
        assert metrics["n_background"] == len(set(make_background()))

    def test_non_binders_can_now_score_low_on_every_antigen(self):
        clf = TCRClassifier(n_estimators=50)
        clf.train(make_library(), background_cdr3s=make_background(200))

        probs = clf.predict_specificity(make_background(40, seed=99))
        antigen_mass = probs[clf.antigen_classes_].sum(axis=1)
        assert (antigen_mass < 0.5).mean() > 0.5
        assert probs[REJECT_CLASS].mean() > 0.5

    def test_binders_still_score_on_their_antigen(self):
        lib = make_library()
        clf = TCRClassifier(n_estimators=50)
        clf.train(lib, background_cdr3s=make_background(200))

        probs = clf.predict_specificity(lib["cdr3"].head(30).tolist())
        assert probs[REJECT_CLASS].mean() < 0.5

    def test_background_sequences_that_are_known_binders_are_dropped(self):
        """A CDR3 cannot be both a labelled binder and a non-binder, and an
        uploaded healthy repertoire genuinely overlaps a public library."""
        lib = make_library()
        overlap = lib["cdr3"].head(10).tolist()
        clf = TCRClassifier(n_estimators=10)
        _, metrics = clf.train(lib, background_cdr3s=overlap)

        assert metrics["open_set"] is False
        assert metrics["n_background"] == 0

    def test_rejection_class_is_capped_at_the_number_of_antigen_rows(self):
        lib = make_library(n_per_class=10)
        _, metrics = TCRClassifier(n_estimators=10).train(
            lib, background_cdr3s=make_background(5000))
        assert metrics["n_background"] <= metrics["n_antigen_rows"]

    def test_background_recall_and_antigen_only_f1_are_reported(self):
        """Binder-vs-background is the easy class, so it inflates macro F1;
        the antigen-only number is what says the antigens are separable."""
        _, metrics = TCRClassifier(n_estimators=50).train(
            make_library(), background_cdr3s=make_background(200))

        assert 0.0 <= metrics["background_recall"] <= 1.0
        assert 0.0 <= metrics["antigen_reject_rate"] <= 1.0
        assert metrics["antigen_macro_f1"] is not None
        assert metrics["n_background_test"] > 0

    def test_one_antigen_with_a_background_is_a_real_model(self):
        """One antigen alone has nothing to discriminate. One antigen against a
        background is binder-vs-non-binder — weaker, but a real question."""
        lib = make_library()
        lib = lib[lib["epitope"] == "MAGE-A4"]
        _, metrics = TCRClassifier(n_estimators=25).train(
            lib, background_cdr3s=make_background(200))

        assert metrics["single_class"] is False
        assert metrics["accuracy"] is not None

    def test_a_library_using_the_reserved_label_is_refused(self):
        lib = make_library(n_per_class=5)
        lib.loc[lib.index[0], "epitope"] = REJECT_CLASS
        with pytest.raises(ValueError, match="rejection class"):
            TCRClassifier(n_estimators=10).train(lib)


class TestExpansionSignificance:
    """An expansion index is a ratio of two sampled frequencies, so without a
    test it cannot tell a clone seen 2,000 times from one seen twice."""

    def setup_method(self):
        self.patient = pd.DataFrame({
            "cdr3": ["EXPANDED", "SINGLETON", "SHARED"],
            "count": [500, 1, 50],
        })
        self.healthy = pd.DataFrame({
            "cdr3": ["SHARED", "OTHER"],
            "count": [50, 9950],
        })

    def test_deep_baseline_makes_a_dominant_clone_significant(self):
        res = RepertoireAnalyzer().calculate_expansion(
            self.patient, self.healthy).set_index("cdr3")
        assert res.loc["EXPANDED", "expansion_q"] < 0.05
        assert bool(res.loc["EXPANDED", "expansion_significant"])

    def test_singleton_is_reported_but_never_tested(self):
        res = RepertoireAnalyzer().calculate_expansion(
            self.patient, self.healthy).set_index("cdr3")
        assert np.isnan(res.loc["SINGLETON", "expansion_p"])
        assert res.loc["SINGLETON", "expansion_tested"] == False  # noqa: E712
        assert res.loc["SINGLETON", "expansion_significant"] == False  # noqa: E712
        # ...and it still has the large index that made the test necessary.
        assert res.loc["SINGLETON", "expansion_index"] > 1

    def test_shallow_baseline_leaves_the_same_ratio_unsupported(self):
        """Absence from a 20-read baseline is weak evidence; the index does not
        change with depth and the q-value does."""
        shallow = pd.DataFrame({"cdr3": ["OTHER"], "count": [20]})
        deep = pd.DataFrame({"cdr3": ["OTHER"], "count": [200000]})
        pat = pd.DataFrame({"cdr3": ["CLONE", "REST"], "count": [30, 570]})

        res_shallow = RepertoireAnalyzer().calculate_expansion(
            pat, shallow).set_index("cdr3")
        res_deep = RepertoireAnalyzer().calculate_expansion(
            pat, deep).set_index("cdr3")

        assert not bool(res_shallow.loc["CLONE", "expansion_significant"])
        assert bool(res_deep.loc["CLONE", "expansion_significant"])

    def test_q_values_are_corrected_and_never_below_their_p(self):
        rng = np.random.default_rng(0)
        pat = pd.DataFrame({
            "cdr3": [f"CLONE{i}" for i in range(300)],
            "count": rng.integers(2, 50, size=300),
        })
        hel = pd.DataFrame({
            "cdr3": [f"CLONE{i}" for i in range(300)],
            "count": rng.integers(2, 50, size=300),
        })
        res = RepertoireAnalyzer().calculate_expansion(pat, hel)
        tested = res[res["expansion_tested"]]
        assert len(tested) == 300
        assert (tested["expansion_q"] >= tested["expansion_p"] - 1e-12).all()
        assert (tested["expansion_q"] <= 1.0).all()

    def test_min_count_is_configurable(self):
        res = RepertoireAnalyzer(min_count=100).calculate_expansion(
            self.patient, self.healthy).set_index("cdr3")
        assert res.loc["EXPANDED", "expansion_tested"]
        assert not res.loc["SHARED", "expansion_tested"]


class TestEffectivenessScore:
    """The score is a within-run ordering, not a quantity: percentile ranks,
    combined geometrically so one half cannot carry the ranking alone."""

    def setup_method(self):
        self.lib = make_library()
        self.clf = TCRClassifier(n_estimators=25)
        self.clf.train(self.lib, background_cdr3s=make_background(200))
        self.pat = pd.DataFrame({
            "cdr3": self.lib["cdr3"].head(30).tolist() + make_background(10),
            "count": list(range(50, 80)) + [40] * 10,
        })
        self.hel = pd.DataFrame({
            "cdr3": ["FILLER"] + self.lib["cdr3"].tail(20).tolist(),
            "count": [50000] + [5] * 20,
        })

    def test_score_is_a_bounded_ordering(self):
        res = RepertoireAnalyzer(classifier=self.clf).identify_active_tcrs(
            self.pat, self.hel)
        assert res["effectiveness_score"].between(0, 1).all()
        assert res["effectiveness_score"].is_monotonic_decreasing

    def test_untested_clones_carry_no_evidence_and_sink(self):
        pat = pd.DataFrame({
            "cdr3": ["DEEP", "SINGLE"] + self.lib["cdr3"].head(5).tolist(),
            "count": [400, 1] + [100] * 5,
        })
        res = RepertoireAnalyzer(classifier=self.clf).identify_active_tcrs(
            pat, self.hel).set_index("cdr3")
        assert res.loc["SINGLE", "effectiveness_score"] == 0.0

    def test_open_set_run_reports_the_withheld_probability(self):
        res = RepertoireAnalyzer(classifier=self.clf).identify_active_tcrs(
            self.pat, self.hel)
        assert "p_background" in res
        assert res["p_background"].notna().all()
        assert (~res["specificity_is_conditional"]).all()
        # The antigen columns no longer have to account for all of it.
        antigen_mass = res[self.clf.antigen_classes_].sum(axis=1)
        assert (antigen_mass < 0.99).any()

    def test_closed_set_run_says_the_score_is_conditional(self):
        clf = TCRClassifier(n_estimators=25)
        clf.train(self.lib)
        res = RepertoireAnalyzer(classifier=clf).identify_active_tcrs(
            self.pat, self.hel)
        assert res["specificity_is_conditional"].all()
        assert res["p_background"].isna().all()

    def test_both_halves_are_needed_to_rank_highly(self):
        """A clone with strong expansion evidence but no predicted specificity
        must not outrank one with both, which a sum would allow."""
        res = RepertoireAnalyzer(classifier=self.clf).identify_active_tcrs(
            self.pat, self.hel)
        top = res.iloc[0]
        assert top["specificity_score"] > 0
        assert top["expansion_tested"]
