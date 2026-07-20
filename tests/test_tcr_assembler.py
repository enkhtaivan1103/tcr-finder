import pytest
from Bio.Seq import Seq

from src.tcr_assembler import StitchrError, TCRAssembler

ALPHA = ("TRAV12-1", "TRAJ33", "CAVMDSNYQLIW")
BETA = ("TRBV19", "TRBJ1-1", "CASSYSLGYTF")

assembler = TCRAssembler()
STITCHR_OK, STITCHR_MSG = assembler.check_available()
needs_stitchr = pytest.mark.skipif(
    not STITCHR_OK, reason=f"stitchr unavailable: {STITCHR_MSG}")


@needs_stitchr
def test_assembles_translatable_bicistronic_construct():
    r = assembler.assemble_full_construct(*ALPHA, *BETA)

    assert r["qc"]["passed"], r["qc"]["issues"]
    coding = r["full_dna"][len(assembler.KOZAK):]
    protein = str(Seq(coding).translate())

    assert protein.startswith("M")
    assert protein[:-1].count("*") == 0, "internal stop breaks the 2A construct"
    assert "GDVEENPGP" in protein, "2A ribosomal skip motif missing"
    assert ALPHA[2] in protein
    assert BETA[2] in protein


@needs_stitchr
def test_uses_germline_sequence_not_a_placeholder():
    """The previous implementation fell back to a fixed 69-base stub plus a
    one-codon-per-residue table whenever stitchr failed, and reported success."""
    alpha, _ = assembler.stitch_chain(*ALPHA, chain="alpha")
    beta, _ = assembler.stitch_chain(*BETA, chain="beta")

    assert alpha != beta
    assert len(alpha) > 700 and len(beta) > 700
    placeholder = "ATGGAAACTCTCCTGGGGGTATCAGTGCTGATTCTGTGGCTTCAGTTGGCCTGGGTCAGCAGCCAACAG"
    assert placeholder not in alpha and placeholder not in beta


@needs_stitchr
def test_invalid_gene_raises_instead_of_returning_fake_dna():
    with pytest.raises(StitchrError):
        assembler.stitch_chain("TRBV999", "TRBJ1-1", "CASSYSLGYTF", chain="beta")


@needs_stitchr
def test_kozak_and_stop_are_placed_once_across_the_construct():
    """The Kozak belongs on the 5' end of alpha and the stop on the 3' end of
    beta; a stop after alpha would truncate the beta chain."""
    r = assembler.assemble_full_construct(*ALPHA, *BETA, add_kozak=True, add_stop=True)
    dna = r["full_dna"]

    assert dna.startswith(assembler.KOZAK)
    assert r["alpha"].startswith(assembler.KOZAK)
    assert not r["beta"].startswith(assembler.KOZAK)

    protein = str(Seq(dna[len(assembler.KOZAK):]).translate())
    assert protein.endswith("*")
    assert protein.count("*") == 1, "only the 3' terminus may carry a stop codon"


def test_unknown_linker_is_rejected():
    with pytest.raises(StitchrError):
        assembler.assemble_full_construct(*ALPHA, *BETA, linker="NOT_A_LINKER")


def test_linker_table_has_canonical_2a_peptides():
    for name in ("T2A", "P2A"):
        assert name in assembler.linkers
        seq = assembler.linkers[name]
        assert len(seq) % 3 == 0
        assert "GDVEENPGP" in str(Seq(seq).translate()) or \
               "GDVESNPGP" in str(Seq(seq).translate())


class TestConstructQC:
    def test_detects_frameshift(self):
        qc = assembler.check_construct("GCCACC" + "ATGAA", add_kozak=True)
        assert not qc["passed"]
        assert any("multiple of 3" in i for i in qc["issues"])

    def test_detects_internal_stop(self):
        qc = assembler.check_construct("GCCACCATGAAATGACCCAAATAA", add_kozak=True)
        assert not qc["passed"]
        assert any("Internal stop" in i for i in qc["issues"])

    def test_detects_missing_start_codon(self):
        qc = assembler.check_construct("GCCACCCCCAAATAA", add_kozak=True)
        assert not qc["passed"]
        assert any("ATG" in i for i in qc["issues"])

    def test_accepts_a_clean_orf(self):
        # ATG + 4 sense codons + stop, GC balanced
        qc = assembler.check_construct("GCCACCATGGCCGAGCTGACCTGA", add_kozak=True)
        assert qc["passed"], qc["issues"]
