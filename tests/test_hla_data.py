import pytest

from src.hla_data import (
    COMMON_ALLELES,
    HLA_PSEUDO_SEQUENCES,
    PSEUDO_LENGTH,
    UnknownAlleleError,
    get_pseudo_sequence,
    is_class_ii,
    normalize_allele,
)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def test_table_is_populated():
    assert len(HLA_PSEUDO_SEQUENCES) > 1000


def test_every_pseudosequence_is_34_valid_residues():
    """The 33-residue entries in the original hand-written table silently
    truncated the HLA feature block."""
    for allele, seq in HLA_PSEUDO_SEQUENCES.items():
        assert len(seq) == PSEUDO_LENGTH, f"{allele} has length {len(seq)}"
        assert set(seq) <= VALID_AA, f"{allele} has non-standard residues"


def test_known_reference_value():
    assert get_pseudo_sequence("HLA-A*02:01") == "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"


def test_distinct_alleles_are_not_duplicated():
    """Several alleles previously shared an identical string, which made the
    HLA block carry no information for those inputs."""
    a = get_pseudo_sequence("HLA-A*01:01")
    for other in ("HLA-A*02:01", "HLA-A*03:01", "HLA-A*24:02"):
        assert get_pseudo_sequence(other) != a


def test_related_alleles_are_similar_but_distinct():
    a3 = get_pseudo_sequence("HLA-A*03:01")
    a11 = get_pseudo_sequence("HLA-A*11:01")
    diff = sum(1 for x, y in zip(a3, a11) if x != y)
    assert 0 < diff <= 8


@pytest.mark.parametrize("spelling", [
    "HLA-A*02:01", "A*02:01", "HLA-A0201", "hla-a*02:01", "HLA-A*02:01:01:01",
])
def test_normalisation_accepts_common_spellings(spelling):
    assert normalize_allele(spelling) == "HLA-A*02:01"
    assert get_pseudo_sequence(spelling) == get_pseudo_sequence("HLA-A*02:01")


def test_class_ii_is_rejected_not_defaulted():
    assert is_class_ii("HLA-DQA1*05:01")
    with pytest.raises(UnknownAlleleError):
        get_pseudo_sequence("HLA-DQA1*05:01")


def test_unknown_allele_raises_rather_than_falling_back():
    """The previous implementation returned the A*02:01 sequence for anything
    it did not recognise, silently corrupting the affinity features."""
    a0201 = get_pseudo_sequence("HLA-A*02:01")
    for junk in ("garbage", "", None, "HLA-Z*99:99"):
        with pytest.raises(UnknownAlleleError):
            get_pseudo_sequence(junk)
        assert get_pseudo_sequence(junk, strict=False) != a0201
        assert get_pseudo_sequence(junk, strict=False) is None


def test_common_alleles_all_resolve():
    assert len(COMMON_ALLELES) > 20
    for allele in COMMON_ALLELES:
        assert len(get_pseudo_sequence(allele)) == PSEUDO_LENGTH
