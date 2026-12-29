"""Germline CDR1/CDR2 lookup, and the receptor pair that motivated it.

The regression at the bottom is the reason this module exists. PDB 6D78 and
6DKP are two engineered variants of DMF5 with different measured affinities.
They differ by a single residue, alpha-Y50A, which sits in CDR2 — so to a
model that reads only CDR3 they are the same receptor, byte for byte.
"""

import numpy as np
import pandas as pd
import pytest

from src.affinity_predictor import TCRAffinityPredictor
from src.germline import (
    UnknownVGeneError,
    chain_of,
    germline_loops,
    normalise_gene,
    resolve_frame_loops,
    resolve_loops,
)

# Read off the crystal structures by scripts/fetch_structures.py, which numbers
# each chain with ANARCI and slices the IMGT spans. Hardcoded so the test does
# not depend on data/ having been fetched.
DMF5_AD26Y_BL98W = dict(          # PDB 6D78
    cdr3="CASSWSFGTEAFF", cdr1_beta="MRHNA", cdr2_beta="SNTAGT",
    v_beta="TRBV6-4*01",
    cdr3_alpha="CAVNFGGGKLIF", cdr1_alpha="YRGSQS", cdr2_alpha="IYSNGD",
    v_alpha="TRAV12-2*01",
)
DMF5_AD26Y_AY50A_BL98W = dict(    # PDB 6DKP — alpha-Y50A, in CDR2
    **{**DMF5_AD26Y_BL98W, "cdr2_alpha": "IASNGD"}
)

PEPTIDE = "ELAGIGILTV"
HLA = "HLA-A*02:01"


# --- Lookup ---------------------------------------------------------------

def test_known_gene_returns_its_loops():
    assert germline_loops("TRAV12-2*01") == ("DRGSQS", "IYSNGD")
    assert germline_loops("TRBV6-4*01") == ("MRHNA", "SNTAGT")


def test_allele_suffix_defaults_to_01():
    assert germline_loops("TRAV12-2") == germline_loops("TRAV12-2*01")
    assert normalise_gene("trav12-2") == "TRAV12-2*01"


def test_chain_is_read_from_the_prefix():
    assert chain_of("TRAV12-2*01") == "A"
    assert chain_of("TRBV6-4*01") == "B"
    assert chain_of("IGHV1-2*01") is None


def test_ambiguous_call_is_refused_not_resolved():
    """VDJdb records candidate sets; picking one would invent a loop."""
    assert germline_loops("TRBV12-3*01,TRBV12-4*01") is None
    assert normalise_gene("TRBV12-3*01,TRBV12-4*01") is None


def test_unknown_gene_returns_none_and_strict_raises():
    assert germline_loops("NOTAGENE*01") is None
    assert germline_loops(None) is None
    with pytest.raises(UnknownVGeneError):
        germline_loops("NOTAGENE*01", strict=True)


def test_no_fallback_to_a_neighbouring_gene():
    """A different TRBV encodes a different loop; substituting is silent harm."""
    assert germline_loops("TRBV6-4*01") != germline_loops("TRBV6-5*01")


# --- Provenance -----------------------------------------------------------

def test_observed_loops_take_precedence_and_are_labelled():
    cdr1, cdr2, source = resolve_loops("TRAV12-2*01", "YRGSQS", "IASNGD")
    assert (cdr1, cdr2, source) == ("YRGSQS", "IASNGD", "observed")


def test_germline_is_used_only_when_nothing_was_observed():
    assert resolve_loops("TRAV12-2*01") == ("DRGSQS", "IYSNGD", "germline")
    assert resolve_loops("NOTAGENE") == (None, None, None)


def test_partial_observation_falls_back_rather_than_mixing():
    """One observed loop and one missing is not half an observation."""
    assert resolve_loops("TRAV12-2*01", "YRGSQS", None)[2] == "germline"


def test_frame_resolution_is_aligned_to_the_rows():
    frame = pd.DataFrame({
        "v_alpha": ["TRAV12-2*01", "NOTAGENE", "TRAV12-2*01"],
        "cdr1_alpha": [None, None, "YRGSQS"],
        "cdr2_alpha": [None, None, "IASNGD"],
    })
    cdr1s, cdr2s, sources = resolve_frame_loops(
        frame, "v_alpha", "cdr1_alpha", "cdr2_alpha")
    assert sources == ["germline", None, "observed"]
    assert cdr1s[1] is None and cdr2s[1] is None
    assert (cdr1s[2], cdr2s[2]) == ("YRGSQS", "IASNGD")


def test_germline_alone_cannot_separate_the_two_variants():
    """
    Both receptors are TRAV12-2*01, so the gene name is the same answer for
    each. This is why resolve_loops reports where a loop came from: a library
    row carrying only a V gene gets the germline loop, which is right for a
    sequenced clone and wrong for an engineered one.
    """
    a = resolve_loops(DMF5_AD26Y_BL98W["v_alpha"])
    b = resolve_loops(DMF5_AD26Y_AY50A_BL98W["v_alpha"])
    assert a == b
    assert a[2] == "germline"


# --- The regression -------------------------------------------------------

def _features(model, receptor):
    """Featurise one receptor against a fixed pMHC."""
    if model.use_loops:
        loops_beta = [(receptor["cdr1_beta"], receptor["cdr2_beta"])]
        loops_alpha = [(receptor["cdr1_alpha"], receptor["cdr2_alpha"])]
    else:
        loops_beta = loops_alpha = None
    features, keep = model.prepare_features(
        [receptor["cdr3"]], [PEPTIDE], [HLA],
        alpha_list=[receptor["cdr3_alpha"]],
        loops_beta=loops_beta, loops_alpha=loops_alpha)
    assert keep.all(), "receptor should be featurisable"
    return features


def test_cdr3_only_features_are_identical_for_6d78_and_6dkp():
    """
    The defect, stated as a test. Two receptors with different affinities are
    the same input to a CDR3-only model, so no amount of training separates
    them.
    """
    model = TCRAffinityPredictor(use_alpha=True, use_loops=False)
    a = _features(model, DMF5_AD26Y_BL98W)
    b = _features(model, DMF5_AD26Y_AY50A_BL98W)
    assert np.array_equal(a, b)


def test_loop_features_separate_6d78_and_6dkp():
    """The fix: with CDR1/CDR2 the alpha-Y50A substitution reaches the model."""
    model = TCRAffinityPredictor(use_alpha=True, use_loops=True)
    a = _features(model, DMF5_AD26Y_BL98W)
    b = _features(model, DMF5_AD26Y_AY50A_BL98W)
    assert not np.array_equal(a, b)
    assert a.shape == b.shape
    # Exactly one loop differs, so the vectors should agree nearly everywhere.
    differing = int((a != b).sum())
    assert 0 < differing < a.shape[1] // 2


def test_loops_widen_the_receptor_block_not_the_context():
    plain = TCRAffinityPredictor(use_alpha=True, use_loops=False)
    looped = TCRAffinityPredictor(use_alpha=True, use_loops=True)
    narrow = _features(plain, DMF5_AD26Y_BL98W).shape[1]
    wide = _features(looped, DMF5_AD26Y_BL98W).shape[1]
    # Two chains, each gaining a CDR1 and a CDR2 block.
    per_residue = wide - narrow
    expected = 2 * (looped.CDR1_LEN + looped.CDR2_LEN) * 20   # blosum62 width
    assert per_residue == expected


def test_probe_dimension_tracks_the_loop_blocks():
    """
    _tcr_only_auc slices the receptor block off the front of the matrix. If
    that width is computed as though the loops were absent, the probe silently
    reads part of the peptide and its warning stops meaning anything.
    """
    looped = TCRAffinityPredictor(use_alpha=True, use_loops=True)
    total = _features(looped, DMF5_AD26Y_BL98W).shape[1]
    receptor = looped._receptor_dim(DMF5_AD26Y_BL98W["cdr3"], "blosum62")
    context = (looped.PEPTIDE_LEN + looped.HLA_LEN) * 20
    assert receptor + context == total


# --- Missing data is dropped, never defaulted -----------------------------

def test_row_with_unusable_v_gene_is_dropped_not_given_a_default_loop():
    model = TCRAffinityPredictor(use_alpha=False, use_loops=True)
    frame = pd.DataFrame({"cdr3": ["CASSWSFGTEAFF", "CASSLSFGTEAFF"],
                          "v_beta": ["TRBV6-4*01", "TRBV12-3*01,TRBV12-4*01"]})
    loops, tally = model.resolve_loops(frame, "beta")
    assert loops[1] is None
    assert tally == {"germline": 1}

    features, keep = model.prepare_features(
        frame["cdr3"], [PEPTIDE] * 2, [HLA] * 2, loops_beta=loops)
    assert list(keep) == [True, False]
    assert features.shape[0] == 1


def test_loops_required_when_the_model_reads_them():
    model = TCRAffinityPredictor(use_loops=True)
    with pytest.raises(ValueError, match="CDR1/CDR2"):
        model.prepare_features(["CASSWSFGTEAFF"], [PEPTIDE], [HLA])


def test_chains_label_says_which_loops_were_read():
    assert TCRAffinityPredictor().chains == "β only"
    assert TCRAffinityPredictor(use_loops=True).chains == "β only, CDR1/2/3"
    assert (TCRAffinityPredictor(use_alpha=True, use_loops=True).chains
            == "paired α/β, CDR1/2/3")
