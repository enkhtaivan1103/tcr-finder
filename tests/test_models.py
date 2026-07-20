import numpy as np
import pandas as pd
import pytest

from src.affinity_predictor import TCRAffinityPredictor
from src.classifier import TCRClassifier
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
