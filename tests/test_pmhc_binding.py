"""Peptide-MHC presentation: the question of whether the target exists at all."""

import pandas as pd
import pytest

from src import pmhc_binding

AVAILABLE, REASON = pmhc_binding.available()
needs_mhcflurry = pytest.mark.skipif(
    not AVAILABLE, reason=f"MHCflurry unavailable: {REASON}")


# --- Input handling, which needs no model --------------------------------

def test_classify_uses_the_conventional_rank_cuts():
    assert pmhc_binding.classify(0.1) == "strong"
    assert pmhc_binding.classify(0.5) == "strong"
    assert pmhc_binding.classify(1.9) == "weak"
    assert pmhc_binding.classify(2.0) == "weak"
    assert pmhc_binding.classify(2.1) == "non-binder"
    assert pmhc_binding.classify(None) is None


@needs_mhcflurry
@pytest.mark.parametrize("peptide,allele,fragment", [
    ("", "HLA-A*02:01", "no peptide"),
    ("ELAGIGILTX", "HLA-A*02:01", "non-standard"),
    ("ELAGIG", "HLA-A*02:01", "outside"),
    ("ELAGIGILTVELAGIGILTV", "HLA-A*02:01", "outside"),
    ("ELAGIGILTV", "HLA-DRB1*01:01", "class II"),
    ("ELAGIGILTV", "not-an-allele", "unrecognised"),
])
def test_unusable_inputs_are_named_not_coerced(peptide, allele, fragment):
    """
    Nothing is made valid. Trimming an over-length peptide or swapping a class
    II allele for a class I one returns a number about a different pMHC than
    the one asked about.
    """
    _, _, problem = pmhc_binding.check_inputs(peptide, allele)
    assert problem is not None and fragment in problem


@needs_mhcflurry
def test_allele_spellings_are_normalised():
    """VDJdb writes four-field alleles; they are the same groove."""
    _, allele, problem = pmhc_binding.check_inputs("ELAGIGILTV",
                                                   "HLA-A*02:01:48")
    assert problem is None and allele == "HLA-A*02:01"


# --- Predictions ----------------------------------------------------------

@needs_mhcflurry
def test_controls_land_where_they_should():
    frame = pmhc_binding.predict(["NLVPMVATV", "KKKKKKKKK"], "HLA-A*02:01")
    strong, negative = frame.iloc[0], frame.iloc[1]
    assert strong["binder_class"] == "strong"
    assert strong["affinity_nm"] < 100
    assert negative["binder_class"] == "non-binder"
    assert negative["affinity_nm"] > 10000


@needs_mhcflurry
def test_anchor_modified_epitopes_beat_their_natural_parents():
    """
    The independent check on the whole tool. Both of these analogues were
    engineered to sit better in the A*02:01 groove, and the improvement is a
    published, measured result — so a predictor that does not reproduce it
    from sequence should not be trusted on a peptide whose answer is unknown.
    """
    frame = pmhc_binding.predict(
        ["ELAGIGILTV", "EAAGIGILTV", "SLLMWITQV", "SLLMWITQC"],
        "HLA-A*02:01").set_index("peptide")

    # MART-1 A27L against the natural decamer.
    assert frame.loc["ELAGIGILTV", "affinity_nm"] < \
        frame.loc["EAAGIGILTV", "affinity_nm"] / 10
    # NY-ESO-1 9V against the native 9C.
    assert frame.loc["SLLMWITQV", "affinity_nm"] < \
        frame.loc["SLLMWITQC", "affinity_nm"] / 10


@needs_mhcflurry
def test_clinical_target_is_presented():
    """MAGE-A4 GVYDGREHTV is afami-cel's target; it had better be displayed."""
    row = pmhc_binding.predict(["GVYDGREHTV"], "HLA-A*02:01").iloc[0]
    assert row["binder_class"] in ("strong", "weak")
    assert row["presentation_score"] > 0.5


@needs_mhcflurry
def test_rows_are_returned_in_order_and_never_dropped():
    peptides = ["NLVPMVATV", "BADPEPTIDE!", "GVYDGREHTV"]
    frame = pmhc_binding.predict(peptides, "HLA-A*02:01")
    assert list(frame["peptide"]) == peptides
    # `problem` is NaN, not None, for a scored row: pandas coerces None on
    # frame construction. Checked with isna() the way summarise() does.
    assert isinstance(frame.iloc[1]["problem"], str)
    assert pd.isna(frame.iloc[1]["affinity_nm"])
    assert pd.isna(frame.iloc[0]["problem"])
    assert pd.isna(frame.iloc[2]["problem"])


@needs_mhcflurry
def test_per_peptide_alleles_are_paired_positionally():
    frame = pmhc_binding.predict(
        ["NLVPMVATV", "NLVPMVATV"], ["HLA-A*02:01", "HLA-B*07:02"])
    assert list(frame["allele"]) == ["HLA-A*02:01", "HLA-B*07:02"]
    # The same peptide on a groove that does not fit it should score worse.
    assert frame.iloc[0]["affinity_nm"] < frame.iloc[1]["affinity_nm"]


def test_mismatched_lengths_are_refused():
    with pytest.raises(ValueError, match="one allele, or one per peptide"):
        pmhc_binding.predict(["AAAAAAAAA", "CCCCCCCCC"], ["HLA-A*02:01"])


@needs_mhcflurry
def test_summary_counts_scored_and_unscorable_separately():
    frame = pmhc_binding.predict(
        ["NLVPMVATV", "KKKKKKKKK", "OOPS"], "HLA-A*02:01")
    summary = pmhc_binding.summarise(frame)
    assert summary == {"n": 3, "n_scored": 2, "n_unscorable": 1,
                       "strong": 1, "weak": 0, "non_binder": 1}
