"""
Sequence encoding, and specifically where a residue lands in the vector.

A CDR3's length varies in its hypervariable middle while both ends stay
germline, so the column a residue occupies is a modelling decision rather than
a formatting one: the random forests downstream split one column at a time, and
a column that means "V stem" for one clone and "contact residue" for the next
cannot be split usefully.
"""

import numpy as np
import pytest

from src.featurizer import TCRFeaturizer


@pytest.fixture
def fz():
    return TCRFeaturizer(max_len=20)


def rows(vector, n_props):
    """The flat vector back as (position, properties)."""
    return vector.reshape(-1, n_props)


class TestPaddingIsSplitAcrossTheMiddle:
    """
    Padding goes in the middle, not on the right.

    Right padding slid the germline anchors by the sequence's length, which is
    the one property of a CDR3 guaranteed to vary.
    """

    def test_both_anchors_hold_the_same_rows_at_every_length(self, fz):
        # Same anchors, hypervariable middles of 9, 13 and 17 residues.
        seqs = ["CASS" + "G" * n + "EQYF" for n in (1, 5, 9)]
        encoded = [rows(fz.encode_sequence(s, method="one_hot"), 20)
                   for s in seqs]

        first = [e[0] for e in encoded]
        last = [e[19] for e in encoded]
        assert all(np.array_equal(r, first[0]) for r in first)
        assert all(np.array_equal(r, last[0]) for r in last)
        # And they are the residues they should be, not incidentally-equal pads.
        assert first[0][TCRFeaturizer.AMINO_ACIDS.index("C")] == 1
        assert last[0][TCRFeaturizer.AMINO_ACIDS.index("F")] == 1

    def test_the_gap_sits_in_the_middle_and_is_the_missing_length(self, fz):
        encoded = rows(fz.encode_sequence("CASSGEQYF", method="one_hot"), 20)
        empty = [i for i, row in enumerate(encoded) if not row.any()]

        assert empty == list(range(5, 16))          # 20 - 9 rows, centred
        assert len(empty) == 20 - len("CASSGEQYF")

    def test_a_full_length_sequence_leaves_no_gap(self, fz):
        encoded = rows(fz.encode_sequence("C" + "G" * 18 + "F",
                                          method="one_hot"), 20)
        assert all(row.any() for row in encoded)

    def test_an_odd_length_splits_the_extra_residue_to_the_left(self, fz):
        encoded = rows(fz.encode_sequence("CASGEQYF", method="one_hot"), 20)
        filled = [i for i, row in enumerate(encoded) if row.any()]
        assert filled == [0, 1, 2, 3, 16, 17, 18, 19]


class TestOverLengthSequences:
    """
    The library admits CDR3s up to 25 residues and the chain block is 20, so
    over-length is a real case rather than a defensive one. Losing the tail
    would cost the J anchor, which is the part worth keeping.
    """

    def test_the_middle_is_dropped_and_both_termini_survive(self, fz):
        long_cdr3 = "CASS" + "G" * 17 + "EQYF"       # 25 residues
        encoded = rows(fz.encode_sequence(long_cdr3, method="one_hot"), 20)

        assert encoded[0][TCRFeaturizer.AMINO_ACIDS.index("C")] == 1
        assert encoded[19][TCRFeaturizer.AMINO_ACIDS.index("F")] == 1
        assert all(row.any() for row in encoded)     # nothing padded

    def test_it_keeps_exactly_target_len_residues(self, fz):
        encoded = rows(fz.encode_sequence("C" * 25, method="one_hot"), 20)
        assert sum(row.sum() for row in encoded) == 20


class TestEncodingsAgree:
    """The alignment is a property of the layout, not of one encoding."""

    @pytest.mark.parametrize("method,width", [
        ("one_hot", 20), ("blosum62", 20), ("physicochemical", 5)])
    def test_every_method_pads_the_same_rows(self, fz, method, width):
        encoded = rows(fz.encode_sequence("CASSGEQYF", method=method), width)
        empty = [i for i, row in enumerate(encoded) if not row.any()]
        assert empty == list(range(5, 16))

    @pytest.mark.parametrize("method,width", [
        ("one_hot", 20), ("blosum62", 20), ("physicochemical", 5)])
    def test_widths_are_unchanged(self, fz, method, width):
        assert fz.encode_sequence("CASSGEQYF", method=method).shape == (20 * width,)

    def test_a_shorter_block_pads_around_its_own_centre(self, fz):
        # Peptides get a 15-row block, HLA pseudo-sequences 34.
        encoded = rows(fz.encode_sequence("GILGFVFTL", length=15,
                                          method="one_hot"), 20)
        filled = [i for i, row in enumerate(encoded) if row.any()]
        assert filled == [0, 1, 2, 3, 4, 11, 12, 13, 14]


class TestLegacyHelpers:
    """The three named encoders are the generic one under another name; they
    must not keep a second, right-padded layout alive behind it."""

    @pytest.mark.parametrize("name,method", [
        ("encode_one_hot", "one_hot"),
        ("encode_blosum62", "blosum62"),
        ("encode_physicochemical", "physicochemical")])
    def test_they_match_the_generic_encoder(self, fz, name, method):
        assert np.array_equal(
            getattr(fz, name)("CASSLGETQYF"),
            fz.encode_sequence("CASSLGETQYF", method=method))


class TestUnknownResidues:
    def test_a_non_standard_residue_leaves_its_row_empty_without_shifting(self, fz):
        encoded = rows(fz.encode_sequence("CASXGEQYF", method="one_hot"), 20)
        assert not encoded[3].any()                  # the X
        assert encoded[19][TCRFeaturizer.AMINO_ACIDS.index("F")] == 1


class TestBatch:
    def test_get_features_stacks_rows_of_equal_width(self, fz):
        out = fz.get_features(["CASSGEQYF", "CASSLGETQYF", "C" * 25],
                              method="blosum62", length=20)
        assert out.shape == (3, 400)
