import io
import os

import pytest

from src.complex_builder import (
    TEMPLATES,
    ComplexBuildError,
    _detect_chains,
    _residues,
    _sequence,
    build_complex,
    candidate_templates,
    fetch_template,
    templates_for_allele,
)
from src.hla_data import get_pseudo_sequence

# The 34 NetMHCpan pseudo-sequence positions, in mature heavy-chain numbering,
# as documented in src/resources/hla_pseudosequences.tsv.
PSEUDO_POSITIONS = [7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77,
                    80, 81, 84, 95, 97, 99, 114, 116, 118, 143, 147, 150, 152,
                    156, 158, 159, 163, 167, 171]


def _has_network():
    """Templates download from RCSB on first use; skip cleanly when offline."""
    try:
        fetch_template("2BNR", timeout=15)
        return True
    except ComplexBuildError:
        return False


needs_network = pytest.mark.skipif(
    not _has_network(), reason="RCSB template download unavailable")


# --- Template selection: what gets refused matters as much as what is built ---

def test_class_ii_allele_is_refused():
    with pytest.raises(ComplexBuildError):
        candidate_templates("HLA-DRB1*01:01", "SLLMWITQC")


def test_allele_without_a_matching_groove_is_refused():
    """No template must be substituted for an allele whose groove differs."""
    with pytest.raises(ComplexBuildError) as excinfo:
        candidate_templates("HLA-C*07:02", "SLLMWITQC")
    assert "groove" in str(excinfo.value)


def test_peptide_of_unsupported_length_is_refused_not_stretched():
    with pytest.raises(ComplexBuildError) as excinfo:
        candidate_templates("HLA-A*02:01", "SLLMWITQCAA")
    assert "11-residue" in str(excinfo.value)


def test_matching_peptide_uses_experimental_coordinates():
    candidates, source = candidate_templates("HLA-A*02:01", "SLLMWITQC")
    assert source == "experimental"
    assert all(t.peptide == "SLLMWITQC" for t in candidates)


def test_unmatched_peptide_of_supported_length_is_threaded():
    candidates, source = candidate_templates("HLA-A*02:01", "YLLEMLWRL")
    assert source == "threaded_backbone"
    assert all(t.peptide_length == 9 for t in candidates)


def test_templates_are_matched_by_groove_not_allele_name():
    """An allele absent from the template list is still served when its groove
    is identical to one that is present."""
    assert get_pseudo_sequence("HLA-A*02:09") == get_pseudo_sequence("HLA-A*02:01")
    assert templates_for_allele("HLA-A*02:09")


def test_invalid_peptide_is_rejected():
    with pytest.raises(ComplexBuildError):
        build_complex("", "HLA-A*02:01", "NOT-A-PEPTIDE")


# --- The template table must agree with the coordinates it points at ---

@needs_network
@pytest.mark.parametrize("template", TEMPLATES, ids=lambda t: t.pdb_id)
def test_template_allele_and_peptide_match_its_own_coordinates(template):
    """
    Guards the hand-written table against transcription errors.

    The allele is checked by pulling the 34 groove positions out of the
    template's own heavy chain and comparing them with the pseudo-sequence the
    project stores for that allele, so a mislabelled template cannot silently
    place the wrong MHC.
    """
    from Bio.PDB import PDBParser
    from Bio.PDB.Polypeptide import protein_letters_3to1

    path = fetch_template(template.pdb_id)
    model = next(iter(PDBParser(QUIET=True).get_structure(template.pdb_id, path)))
    parts = _detect_chains(model)

    assert _sequence(_residues(parts["peptide"])) == template.peptide

    numbered = {r.id[1]: r for r in parts["mhc"] if r.id[0] == " "}
    pseudo = "".join(
        protein_letters_3to1.get(numbered[p].get_resname(), "X")
        for p in PSEUDO_POSITIONS if p in numbered)
    assert pseudo == get_pseudo_sequence(template.allele)


# --- Assembly ---

@pytest.fixture(scope="module")
def predicted_like_tcr():
    """
    A stand-in for a TCRBuilder2 prediction: the TCR chains of a solved
    complex, renamed to A/B. Using real coordinates keeps the test independent
    of the 0.5 GB structure model.
    """
    from Bio.PDB import PDBIO, PDBParser

    path = fetch_template("1OGA")
    structure = PDBParser(QUIET=True).get_structure("1OGA", path)
    model = next(iter(structure))
    alpha, beta = _detect_chains(model)["tcr"]
    renames = {alpha.id: "A", beta.id: "B"}
    for chain in list(model):
        if chain.id not in renames:
            model.detach_child(chain.id)
    for old, new in renames.items():
        model[old].id = new
    for chain in model:
        for residue in list(chain):
            if residue.id[0] != " ":
                chain.detach_child(residue.id)
    handle = io.StringIO()
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(handle)
    return handle.getvalue()


@needs_network
def test_predicted_tcr_must_use_chains_a_and_b():
    with pytest.raises(ComplexBuildError):
        build_complex("ATOM      1  N   ALA Z   1       0.000   0.000   0.000\n",
                      "HLA-A*02:01", "SLLMWITQC")


@needs_network
def test_complex_contains_tcr_mhc_b2m_and_peptide(predicted_like_tcr):
    from Bio.PDB import PDBParser

    result = build_complex(predicted_like_tcr, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))

    assert sorted(c.id for c in model) == ["A", "B", "M", "N", "P"]
    assert len(_residues(model["P"])) == 9
    assert result["peptide_source"] == "experimental"
    # A template TCR identical to the query should superpose almost exactly.
    assert result["template_tcr_identity"] > 95
    assert result["superposition_rmsd"] < 1.0


@needs_network
def test_threaded_peptide_carries_the_requested_sequence_without_side_chains(
        predicted_like_tcr):
    from Bio.PDB import PDBParser

    result = build_complex(predicted_like_tcr, "HLA-A*02:01", "YLLEMLWRL")
    assert result["peptide_source"] == "threaded_backbone"

    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    assert _sequence(_residues(model["P"])) == "YLLEMLWRL"

    # Side chains are dropped rather than modelled, so only backbone plus CB
    # may be present. Inventing side-chain positions is the failure this avoids.
    atoms = {a.get_id() for a in model["P"].get_atoms()}
    assert atoms <= {"N", "CA", "C", "O", "CB"}


@needs_network
def test_peptide_sits_between_the_tcr_and_the_mhc_groove(predicted_like_tcr):
    """The canonical arrangement: a placement that got the pose wrong would put
    the peptide behind or beside the receptor instead of under it."""
    import numpy as np
    from Bio.PDB import PDBParser

    result = build_complex(predicted_like_tcr, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))

    def centre(atoms):
        return np.mean([a.coord for a in atoms], axis=0)

    tcr = centre([a for c in "AB" for a in model[c].get_atoms()])
    groove = centre([a for r in model["M"] if r.id[1] <= 180 for a in r])
    peptide = centre(list(model["P"].get_atoms()))

    assert np.linalg.norm(tcr - peptide) < np.linalg.norm(tcr - groove)


@needs_network
def test_cdr3_loops_are_what_contact_the_peptide(predicted_like_tcr):
    """CDR3 sits over the centre of the peptide in every solved complex; if the
    contacts came from framework instead, the pose would be wrong."""
    from Bio.PDB import PDBParser

    result = build_complex(predicted_like_tcr, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    peptide = list(model["P"].get_atoms())

    for chain_id in "AB":
        contacts = [r.id[1] for r in model[chain_id]
                    if min((a - b for a in r for b in peptide), default=99) < 4.5]
        assert contacts, f"chain {chain_id} does not touch the peptide"
        # The CDR3 loop lies around residues 95-115 of a TCR variable domain.
        assert any(95 <= n <= 120 for n in contacts), (
            f"chain {chain_id} contacts the peptide only outside CDR3: {contacts}")
