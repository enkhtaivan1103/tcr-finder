"""Synonymous recoding: the protein must never move."""

import pytest
from Bio.Seq import Seq

from src.codon_recode import diverge_chains, recode
from src.construct_qc import (
    DEFAULT_RESTRICTION_SITES,
    longest_direct_repeat,
    restriction_sites,
    windowed_gc,
)


def _orf(length_codons=200, seed=11):
    """A random in-frame ORF with no stop codons."""
    import random
    rng = random.Random(seed)
    codons = []
    while len(codons) < length_codons:
        codon = "".join(rng.choice("ACGT") for _ in range(3))
        if codon in {"TAA", "TAG", "TGA"}:
            continue
        codons.append(codon)
    return "ATG" + "".join(codons)


ORF = _orf()


def test_protein_is_identical_after_recoding():
    recoded, report = recode(ORF)
    assert str(Seq(recoded).translate()) == str(Seq(ORF).translate())
    assert report["protein_identical"] is True


def test_length_is_unchanged():
    """Synonymous substitution is codon-for-codon; downstream slicing relies
    on the construct not moving."""
    recoded, _ = recode(ORF)
    assert len(recoded) == len(ORF)


def test_named_restriction_sites_are_removed():
    sites = {"EcoRI": "GAATTC", "BamHI": "GGATCC", "BsaI": "GGTCTC"}
    seq = ORF[:30] + "GAATTC" + ORF[36:120] + "GGATCC" + ORF[126:]
    assert restriction_sites(seq, sites)

    recoded, report = recode(seq, sites=sites)
    assert restriction_sites(recoded, sites) == {}
    assert report["sites_remaining"] == 0
    assert str(Seq(recoded).translate()) == str(Seq(seq).translate())


def test_repair_pass_clears_a_site_the_greedy_pass_cannot():
    """
    Coding left to right, a site is noticed only once its last base is
    written — and that base is usually a codon's first or second position,
    which has no synonym. The base that *is* free belongs to a codon already
    committed, so the repair pass retries every codon the site overlaps.

    Exercised directly: whether the greedy pass happens to catch a given site
    depends on where it falls relative to the reading frame, which makes it a
    poor thing to assert through the full path.
    """
    from src.codon_recode import _repair_sites

    seq = ORF[:61] + "GGATCC" + ORF[67:]
    seq = seq[:len(seq) - len(seq) % 3]
    assert "GGATCC" in seq

    repaired, report = _repair_sites(seq, ["GGATCC"], 0)
    assert "GGATCC" not in repaired
    assert report["sites_removed"] >= 1
    assert report["sites_remaining"] == 0
    assert str(Seq(repaired).translate()) == str(Seq(seq).translate())


def test_repair_pass_reports_rather_than_loops_when_a_site_cannot_go():
    """Met and Trp have one codon each; a site sitting entirely inside them is
    unremovable, and saying so beats spinning."""
    from src.codon_recode import _repair_sites

    seq = "ATGTGGATGTGG"          # M W M W — no synonyms anywhere
    repaired, report = _repair_sites(seq, ["GTGGAT"], 0)
    assert report["sites_remaining"] >= 1
    assert repaired == seq


def test_local_gc_extremes_are_pulled_back():
    seq = ORF[:150] + "GCCGCCGCCGCCGCCGCCGCCGCCGCCGCC" * 2 + ORF[210:]
    before = windowed_gc(seq, window=50)["max"]
    recoded, _ = recode(seq)
    after = windowed_gc(recoded, window=50)["max"]
    assert after < before
    assert str(Seq(recoded).translate()) == str(Seq(seq).translate())


def test_preserved_leading_codons_are_left_alone():
    """Keeps the leader and V domain germline when only the constant needs
    diverging."""
    recoded, report = recode(ORF, sites={"EcoRI": "GAATTC"},
                             preserve_leading_codons=40)
    assert recoded[:40 * 3] == ORF[:40 * 3]
    assert report["preserved_leading_codons"] == 40


def test_offset_leaves_a_five_prime_addition_untouched():
    kozak = "GCCACC"
    recoded, _ = recode(kozak + ORF, offset=len(kozak))
    assert recoded.startswith(kozak)
    assert str(Seq(recoded[len(kozak):]).translate()) == str(Seq(ORF).translate())


def test_diverging_one_chain_breaks_a_shared_stretch():
    shared = ORF[:90]
    alpha = ORF
    beta = "ATG" + shared + _orf(80, seed=5)[3:]
    before = longest_direct_repeat(alpha + beta, 20)
    assert before is not None and before["length"] >= 20

    recoded, report = diverge_chains(alpha, beta, min_repeat=20)
    assert str(Seq(recoded).translate()) == str(Seq(beta).translate())
    after = report["longest_repeat_after"]
    assert after is None or after < report["longest_repeat_before"]


def test_non_multiple_of_three_tail_is_carried_not_translated():
    recoded, _ = recode(ORF + "AC")
    assert recoded.endswith("AC")
    assert len(recoded) == len(ORF) + 2
