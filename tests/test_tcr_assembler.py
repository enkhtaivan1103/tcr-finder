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

    # `passed` now also covers manufacturability, and a germline construct
    # routinely carries a GC window a vendor would object to. This test is
    # about whether the thing translates, which is the narrower claim.
    assert r["qc"]["reading_frame_ok"], r["qc"]["reading_frame_issues"]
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


# --- Constant regions and the second interchain disulfide -----------------

def _constant_region(assembler, chain, constant=None, extra_genes=False):
    """
    The constant region as the installed reference actually emits it.

    Recovered as the common suffix of two chains built from different V and J
    genes: whatever they share at the C terminus is the constant region, with
    no assumption about where it starts.
    """
    pairs = {
        "alpha": (("TRAV12-1", "TRAJ33", "CAVMDSNYQLIW"),
                  ("TRAV10", "TRAJ6", "CVVNHSGGSYIPTF")),
        "beta": (("TRBV28", "TRBJ2-7", "CASSFLMTSGDPYEQYF"),
                 ("TRBV6-4", "TRBJ2-2", "CASSWSFGTGELFF")),
    }[chain]
    proteins = []
    for v, j, cdr3 in pairs:
        dna, _ = assembler.stitch_chain(v, j, cdr3, chain=chain,
                                        constant=constant,
                                        extra_genes=extra_genes)
        proteins.append(str(Seq(dna[:len(dna) - len(dna) % 3]).translate()))
    a, b = proteins
    i = 0
    while i < min(len(a), len(b)) and a[-1 - i] == b[-1 - i]:
        i += 1
    return a[len(a) - i:]


@needs_stitchr
@pytest.mark.parametrize("chain,species,constant,extra", [
    ("alpha", "human", None, False),
    ("beta", "human", None, False),
    ("alpha", "murine", "mTRAC", True),
    ("beta", "murine", "mTRBC2", True),
])
def test_cysteine_anchor_still_matches_the_installed_reference(
        chain, species, constant, extra):
    """
    The guard on the numbering.

    The modification is quoted in the literature as "TRAC T48C / TRBC S57C",
    and that numbering does not transfer: in the constant region stitchr
    emits, the beta serine really is at 57, but the alpha threonine is at 47.
    An index copied from a paper would substitute the neighbouring valine and
    produce a construct with no extra disulfide and no error.

    So the anchor is a motif, and this test re-derives the constant region from
    whatever reference is installed and checks the motif is still unique and
    still lands on the residue it is supposed to replace. If a reference update
    moves either, this fails instead of the construct being quietly wrong.
    """
    region = _constant_region(assembler, chain, constant, extra)
    motif, offset, expected, _ = assembler.INTERCHAIN_CYSTEINE[(chain, species)]

    assert region.count(motif) == 1, (
        f"anchor {motif!r} is not unique in the {species} {chain} constant "
        f"region")
    index = region.find(motif) + offset
    assert region[index] == expected, (
        f"anchor lands on {region[index]} at constant-domain position "
        f"{index + 1}, expected {expected}")


@needs_stitchr
def test_documented_positions_are_47_and_57_not_48_and_57():
    """The off-by-one, pinned so it cannot quietly come back."""
    alpha = _constant_region(assembler, "alpha")
    beta = _constant_region(assembler, "beta")
    assert alpha[46] == "T" and alpha[47] == "V"
    assert beta[56] == "S"


@needs_stitchr
def test_cysteine_preset_substitutes_exactly_one_residue_per_chain():
    plain = assembler.assemble_full_construct(*ALPHA, *BETA,
                                              constant_preset="human")
    modified = assembler.assemble_full_construct(*ALPHA, *BETA,
                                                 constant_preset="human_cys")
    offset = len(assembler.KOZAK)

    def protein(dna):
        coding = dna[offset:]
        return str(Seq(coding[:len(coding) - len(coding) % 3]).translate())

    before, after = protein(plain["full_dna"]), protein(modified["full_dna"])
    assert len(before) == len(after)
    differences = [(i, b, a) for i, (b, a) in enumerate(zip(before, after))
                   if b != a]
    assert len(differences) == 2, differences
    assert all(a == "C" for _, _, a in differences)
    assert [b for _, b, _ in differences] == ["T", "S"]
    assert len(modified["modifications"]) == 2


@needs_stitchr
def test_wrong_constant_region_refuses_rather_than_substituting():
    """A murine anchor against a human chain must not find a plausible site."""
    dna, _ = assembler.stitch_chain(*BETA, chain="beta")
    with pytest.raises(StitchrError, match="not determined|not the one"):
        assembler.add_interchain_cysteine(dna, "alpha", "murine")


@needs_stitchr
def test_murine_preset_uses_a_different_constant_region():
    human = assembler.assemble_full_construct(*ALPHA, *BETA,
                                              constant_preset="human")
    murine = assembler.assemble_full_construct(*ALPHA, *BETA,
                                               constant_preset="murine")
    assert human["full_dna"] != murine["full_dna"]
    assert murine["constant_alpha"] == "mTRAC"
    assert murine["constant_beta"] == "mTRBC2"


@needs_stitchr
def test_unknown_preset_is_refused():
    with pytest.raises(StitchrError, match="Unknown constant region preset"):
        assembler.assemble_full_construct(*ALPHA, *BETA,
                                          constant_preset="nonexistent")


# --- Signal peptide -------------------------------------------------------

@needs_stitchr
def test_both_chains_carry_a_leader():
    """
    stitchr emits the V gene's signal peptide unless -nl is passed, and it is
    never passed. Asserted rather than assumed: a construct with no leader
    expresses perfectly well and never reaches the surface, which no other
    check here would catch.
    """
    r = assembler.assemble_full_construct(*ALPHA, *BETA)
    assert len(r["leader"]) == 2
    assert all("leader present" in note for note in r["leader"])

    offset = len(assembler.KOZAK)
    protein = str(Seq(r["alpha"][offset:]).translate())
    assert protein.startswith("M")


def test_leader_check_rejects_a_chain_with_no_signal_peptide():
    mature = "DGGITQSPKYLFRKEGQNVTLSCEQNLNHDAMYWYRQ"
    ok, message = assembler.verify_signal_peptide(mature)
    assert not ok
    assert "methionine" in message


def test_leader_check_rejects_a_hydrophilic_n_terminus():
    ok, message = assembler.verify_signal_peptide("M" + "K" * 30)
    assert not ok
    assert "hydrophobic" in message


# --- Recoding through the assembler ---------------------------------------

@needs_stitchr
def test_recoding_clears_vendor_issues_without_touching_the_protein():
    sites = {"BamHI": "GGATCC", "XhoI": "CTCGAG", "BsaI": "GGTCTC"}
    plain = assembler.assemble_full_construct(*ALPHA, *BETA,
                                              restriction_sites=sites)
    recoded = assembler.assemble_full_construct(*ALPHA, *BETA,
                                                restriction_sites=sites,
                                                recode=True)
    offset = len(assembler.KOZAK)

    def protein(dna):
        coding = dna[offset:]
        return str(Seq(coding[:len(coding) - len(coding) % 3]).translate())

    assert protein(plain["full_dna"]) == protein(recoded["full_dna"])
    assert len(recoded["full_dna"]) == len(plain["full_dna"])
    assert len(recoded["qc"]["issues"]) < len(plain["qc"]["issues"])
    assert recoded["recoding"]["protein_identical"] is True


@needs_stitchr
def test_qc_separates_translatability_from_manufacturability():
    """
    A germline construct translates and still carries GC windows a vendor
    objects to. Collapsing both into one flag would either hide the second or
    make every real construct look broken.
    """
    r = assembler.assemble_full_construct(*ALPHA, *BETA)
    qc = r["qc"]
    assert qc["reading_frame_ok"] is True
    assert set(qc["issues"]) == set(qc["reading_frame_issues"]) | set(
        qc["vendor_issues"])
