"""Tests for the CDR3alpha-vs-CDR3beta peptide interface measurement.

The load-bearing tests here compare the measurement against solved TCR-pMHC
complexes. A contact counter that is merely self-consistent is worthless; what
matters is whether the alpha/beta comparison it reports for a *modelled*
complex is the one the crystal structure gives.
"""
import copy
import io

import pytest
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.Model import Model

from src.complex_builder import (
    ComplexBuildError,
    _detect_chains,
    build_complex,
    fetch_template,
)
from src.interface_analysis import (
    CONTACT_CUTOFF,
    HBOND_WEIGHT,
    IMGT_REGIONS,
    SALT_BRIDGE_WEIGHT,
    InterfaceAnalysisError,
    analyse_tcr_peptide_interface,
    buried_peptide_area,
    contact_pairs,
    contacting_residues,
    is_imgt_numbered,
    key_interactions,
    peptide_residue_burial,
)
from src.structure_view import IMGT_CDR_SPANS


def _has_network():
    try:
        fetch_template("1OGA", timeout=15)
        return True
    except ComplexBuildError:
        return False


needs_network = pytest.mark.skipif(
    not _has_network(), reason="RCSB template download unavailable")


def _native_interface_model(pdb_id):
    """A solved complex reduced to chains A (alpha), B (beta) and P (peptide).

    Chain order follows `_detect_chains`, which returns the TCR chains in file
    order; the fixtures below assert the assignment rather than assume it.
    """
    model = next(iter(PDBParser(QUIET=True).get_structure(
        pdb_id, fetch_template(pdb_id))))
    parts = _detect_chains(model)
    out = Model(0)
    for source, new_id in ((parts["tcr"][0], "A"), (parts["tcr"][1], "B"),
                           (parts["peptide"], "P")):
        chain = copy.deepcopy(source)
        chain.detach_parent()
        for residue in list(chain):
            if residue.id[0] != " ":
                chain.detach_child(residue.id)
        chain.id = new_id
        out.add(chain)
    return out


@pytest.fixture(scope="module")
def jm22_tcr_pdb():
    """The 1OGA receptor's own coordinates, posing as a predicted structure."""
    structure = PDBParser(QUIET=True).get_structure("1OGA", fetch_template("1OGA"))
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


# --- Region definitions must not drift from the ones the viewer colours ---

def test_imgt_spans_match_the_viewer():
    """
    The measured loops and the highlighted loops have to be the same residues.

    They are declared separately - as numbers here, as 3Dmol range strings in
    structure_view - so a change to one would otherwise leave the picture
    disagreeing with the table beside it.
    """
    as_strings = {name: f"{start}-{end}"
                  for name, (start, end) in IMGT_REGIONS.items()}
    assert as_strings == IMGT_CDR_SPANS


# --- Numbering guard ---

@needs_network
def test_author_numbered_chains_are_not_reported_as_cdr_loops():
    """
    A solved complex is numbered by author convention, not IMGT.

    Reporting loops from those numbers would put the label CDR3 on whatever
    residues happen to fall in 105-117, so the analysis must refuse the
    breakdown and say why - while still returning per-chain totals, which do
    not depend on numbering.
    """
    result = analyse_tcr_peptide_interface(_native_interface_model("1OGA"))
    assert result["loops_available"] is False
    assert result["loops"] == {}
    assert "IMGT" in result["loops_unavailable_reason"]
    assert result["chains"]["alpha"]["atom_contacts"] > 0
    assert result["chains"]["beta"]["atom_contacts"] > 0


@needs_network
def test_imgt_numbering_is_detected_on_a_built_complex(jm22_tcr_pdb):
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    # The 1OGA chains are author-numbered, so this complex must report the same
    # refusal as the native model - the guard is not specific to one source.
    assert is_imgt_numbered(model["A"]) is False


# --- Agreement with the crystal structure ---

@needs_network
def test_modelled_interface_reproduces_the_native_one(jm22_tcr_pdb):
    """
    Rebuilding 1OGA's receptor onto 1OGA's own pMHC must recover 1OGA's
    interface. This is the ceiling case - same receptor, same template - and a
    failure here means the measurement, not the pose, is wrong.
    """
    native = analyse_tcr_peptide_interface(_native_interface_model("1OGA"))
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    modelled = result["interface"]

    for chain in ("alpha", "beta"):
        native_area = native["chains"][chain]["buried_peptide_area"]
        model_area = modelled["chains"][chain]["buried_peptide_area"]
        assert abs(model_area - native_area) < 0.25 * native_area, (
            f"{chain} buries {model_area} A^2, native buries {native_area}")

    assert (modelled["dominant_chain_by_area"]
            == native["dominant_chain_by_area"] == "beta")


@needs_network
def test_the_peptide_footprint_has_the_canonical_polarity(jm22_tcr_pdb):
    """
    TCRs dock diagonally: the alpha chain sits over the peptide's N-terminal
    half and the beta chain over its C-terminal half. A pose or a chain
    assignment that came out backwards would invert this.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    footprint = result["interface"]["per_peptide_residue"]
    assert [p["residue"] for p in footprint] == list("GILGFVFTL")

    def centre(chain):
        weights = [(p["position"], p[chain]) for p in footprint]
        total = sum(w for _, w in weights)
        assert total, f"{chain} makes no peptide contacts"
        return sum(pos * w for pos, w in weights) / total

    assert centre("alpha") < centre("beta")


# --- Buried area ---

@needs_network
def test_buried_area_is_subadditive_across_the_two_chains(jm22_tcr_pdb):
    """
    Each chain shields peptide surface the other would otherwise shield, so the
    per-chain areas overlap and must sum to at least the joint total. A total
    larger than the sum would mean the SASA calculation is not measuring what
    it claims.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    areas = result["interface"]["buried_peptide_area"]
    assert areas["total"] <= areas["alpha"] + areas["beta"] + 1e-6
    assert areas["total"] >= max(areas["alpha"], areas["beta"])
    assert 0 < areas["total"] < areas["peptide_free_area"]


@needs_network
def test_buried_area_is_not_silently_deflated_by_biopython_full_id_reuse():
    """
    Regression guard. ShrakeRupley's residue-level roll-up indexes atoms by
    `full_id`, which Bio.PDB caches at construction; atoms built for a scratch
    structure share ids, collide in that index and return roughly two thirds of
    the true area with no error. `_peptide_sasa` sums at atom level instead.
    """
    from Bio.PDB.SASA import ShrakeRupley

    from src.interface_analysis import _isolated, _peptide_sasa

    model = _native_interface_model("1OGA")
    chains = [model["P"], model["A"]]

    structure = _isolated(chains)
    ShrakeRupley().compute(structure, level="A")
    atom_level = sum(a.sasa for a in structure[0]["P"].get_atoms())

    assert _peptide_sasa(chains) == pytest.approx(atom_level)


# --- Threaded peptides carry a warning, because the surface is incomplete ---

@needs_network
def test_threaded_peptide_is_flagged_as_lacking_side_chains(jm22_tcr_pdb):
    """
    A peptide threaded onto a template backbone keeps no side chains, so every
    contact it can make is a backbone contact and the alpha/beta comparison is
    measured on a fraction of the real surface. That has to be visible in the
    result rather than left for the reader to infer.
    """
    threaded = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "YLLEMLWRL")
    assert threaded["peptide_source"] == "threaded_backbone"
    assert threaded["interface"]["peptide_side_chains_modelled"] is False

    experimental = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    assert experimental["interface"]["peptide_side_chains_modelled"] is True
    # Side chains are most of a peptide's exposed surface, so dropping them has
    # to cost contacts rather than leaving the count unchanged.
    assert (threaded["interface"]["total_atom_contacts"]
            < experimental["interface"]["total_atom_contacts"])


# --- Interaction categories ---

@needs_network
def test_contact_categories_are_subsets_of_the_contacts(jm22_tcr_pdb):
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    for tally in result["interface"]["chains"].values():
        assert tally["min_distance"] <= CONTACT_CUTOFF
        for key in ("polar_contacts", "hydrophobic_contacts", "salt_bridges"):
            assert 0 <= tally[key] <= tally["atom_contacts"]


@needs_network
def test_a_dominant_chain_is_named_only_when_both_measures_agree(jm22_tcr_pdb):
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    interface = result["interface"]
    if interface["measures_agree"]:
        assert (interface["dominant_chain"]
                == interface["dominant_chain_by_area"]
                == interface["dominant_chain_by_contacts"])
    else:
        assert interface["dominant_chain"] is None


# --- Refusals ---

def test_a_model_without_a_peptide_is_refused():
    model = Model(0)
    with pytest.raises(InterfaceAnalysisError):
        analyse_tcr_peptide_interface(model)


@needs_network
def test_a_model_without_tcr_chains_is_refused():
    model = _native_interface_model("1OGA")
    for chain_id in ("A", "B"):
        model.detach_child(chain_id)
    with pytest.raises(InterfaceAnalysisError):
        analyse_tcr_peptide_interface(model)


@needs_network
def test_buried_area_is_empty_without_a_peptide():
    model = _native_interface_model("1OGA")
    model.detach_child("P")
    assert buried_peptide_area(model) == {}


# --- The pairs behind the counts ---

@needs_network
def test_contact_pairs_are_the_same_contacts_the_tallies_counted(jm22_tcr_pdb):
    """
    The pairs and the counts have to be the same measurement seen twice. A
    viewer drawing one set of contacts under a table reporting a different
    count would be the worst kind of wrong: both look right on their own.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    tallies = analyse_tcr_peptide_interface(model)
    pairs = contact_pairs(model)

    assert len(pairs) == tallies["total_atom_contacts"]
    for kind, key in (("polar", "polar_contacts"),
                      ("hydrophobic", "hydrophobic_contacts"),
                      ("salt_bridge", "salt_bridges")):
        drawn = sum(1 for p in pairs if kind in p["kinds"])
        counted = sum(c[key] for c in tallies["chains"].values())
        assert drawn == counted, f"{kind}: {drawn} pairs vs {counted} counted"


@needs_network
def test_contact_pairs_are_sorted_so_truncation_keeps_the_tightest(jm22_tcr_pdb):
    """
    A viewer cannot draw a few hundred lines legibly, so some list gets cut.
    Sorted by distance, the cut is "the closest N", which is a statement; in
    residue order it would be "whichever residues are numbered lowest", which
    is not.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    pairs = contact_pairs(model)
    distances = [p["distance"] for p in pairs]
    assert distances == sorted(distances)
    assert max(distances) <= CONTACT_CUTOFF

    capped = contact_pairs(model, limit=5)
    assert capped == pairs[:5]


@needs_network
def test_contacts_against_the_mhc_are_available_and_are_more(jm22_tcr_pdb):
    """
    CDR1 and CDR2 lie over the MHC helices, so an interface measured against
    the peptide alone leaves most of what those loops do invisible. Including
    the MHC has to add contacts, never remove any.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    peptide_only = contact_pairs(model)
    with_mhc = contact_pairs(model, partner_chains=("P", "M"))

    assert len(with_mhc) > len(peptide_only)
    assert {p["partner_chain"] for p in with_mhc} == {"P", "M"}
    keyed = {(p["chain"], p["residue"], p["atom"], p["partner_atom"],
              p["partner_residue"]) for p in with_mhc}
    for pair in peptide_only:
        assert (pair["chain"], pair["residue"], pair["atom"],
                pair["partner_atom"], pair["partner_residue"]) in keyed


@needs_network
def test_contacting_residues_names_both_sides(jm22_tcr_pdb):
    """A loop highlighted alone does not show what it is touching."""
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    residues = contacting_residues(contact_pairs(model))

    assert set(residues) <= {"A", "B", "P"}
    assert "P" in residues, "the peptide side of the interface is missing"
    assert residues["P"] == sorted(residues["P"])


def test_contacts_without_a_partner_chain_are_refused():
    """
    Measuring a TCR against nothing must say so. Returning an empty list would
    read as "this receptor touches nothing", which is a result rather than a
    missing input.
    """
    model = Model(0)
    for chain_id in ("A", "B"):
        chain = copy.deepcopy(_blank_chain(chain_id))
        model.add(chain)
    with pytest.raises(InterfaceAnalysisError):
        contact_pairs(model)


def _blank_chain(chain_id):
    from Bio.PDB.Atom import Atom
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Residue import Residue

    chain = Chain(chain_id)
    residue = Residue((" ", 1, " "), "ALA", "")
    residue.add(Atom("CA", (0.0, 0.0, 0.0), 0.0, 1.0, " ", "CA", 1, element="C"))
    chain.add(residue)
    return chain


# --- The residue pairs that carry the interface ---

def _atom_pair(residue=107, partner=4, kinds=(), distance=3.4, chain="A",
               partner_chain="P", atom="CB", partner_atom="O"):
    return {"chain": chain, "residue": residue, "insertion": None,
            "residue_name": "TYR", "atom": atom, "region": "CDR3",
            "partner_chain": partner_chain, "partner_residue": partner,
            "partner_residue_name": "GLY", "partner_position": partner,
            "partner_atom": partner_atom, "distance": distance,
            "kinds": list(kinds), "start": [0.0, 0.0, 0.0],
            "end": [distance, 0.0, 0.0]}


def test_one_interaction_per_residue_pair_not_per_atom():
    """
    A salt bridge shows up in `contact_pairs` as half a dozen rows. Read as six
    interactions it would outrank everything else by simple repetition.
    """
    pairs = [_atom_pair(atom=f"N{i}") for i in range(6)] + [_atom_pair(partner=5)]
    grouped = key_interactions(pairs)
    assert len(grouped) == 2
    assert sorted(i["atom_contacts"] for i in grouped) == [1, 6]
    assert sum(i["atom_contacts"] for i in grouped) == len(pairs)


def test_the_score_is_the_documented_weighted_sum():
    """
    The weights are a stated convention, so the arithmetic has to be the one
    the docstring and the caption claim - a reader recomputing it from the
    columns must get the printed number back.
    """
    item = key_interactions(
        [_atom_pair(kinds=["polar"]), _atom_pair(atom="OD1",
                                                 kinds=["polar", "salt_bridge"]),
         _atom_pair(atom="CG", kinds=["hydrophobic"])])[0]
    assert item["atom_contacts"] == 3
    assert item["polar_contacts"] == 2 and item["salt_bridges"] == 1
    assert item["score"] == (3 + HBOND_WEIGHT * 2 + SALT_BRIDGE_WEIGHT * 1)


def test_a_charged_interaction_outranks_a_tighter_lone_contact():
    """
    Ranked by distance alone the top of the list is whichever atom happens to
    be closest, which is not the same question as which residue pair holds the
    interface together.
    """
    packing = [_atom_pair(residue=200, distance=2.6),
               _atom_pair(residue=200, atom="CG", distance=2.7)]
    bridge = [_atom_pair(residue=107, atom=a, kinds=["polar", "salt_bridge"],
                         distance=3.2) for a in ("NH1", "NH2", "NE")]
    ranked = key_interactions(packing + bridge)
    assert ranked[0]["residue"] == 107
    assert ranked[0]["kind"] == "salt bridge"
    assert ranked[1]["kind"] == "hydrophobic" or ranked[1]["kind"] == "contact"


def test_the_closest_atom_pair_stands_for_the_interaction():
    """
    One pair has to represent the interaction in the viewer and in the quoted
    distance. The closest is the one a reader would name, so it is the one the
    line is drawn between.
    """
    item = key_interactions([_atom_pair(distance=4.2, atom="CD"),
                             _atom_pair(distance=2.8, atom="OH"),
                             _atom_pair(distance=3.5, atom="CZ")])[0]
    assert item["min_distance"] == 2.8
    assert item["closest_atoms"] == ["OH", "O"]
    assert item["end"] == [2.8, 0.0, 0.0]
    assert item["midpoint"] == [1.4, 0.0, 0.0]


def test_burial_is_context_and_only_for_the_peptide():
    """
    The buried area belongs to the peptide residue, not to the pair, so an MHC
    partner has none to report and a peptide one carries the whole residue's -
    which is why it stays out of the score.
    """
    burial = {4: 61.2}
    peptide, mhc = key_interactions(
        [_atom_pair(), _atom_pair(partner_chain="M", partner=150)],
        burial=burial)
    assert peptide["partner_buried_area"] == 61.2
    assert mhc["partner_buried_area"] is None
    assert peptide["score"] == 1.0


def test_the_ranking_is_stable_for_the_same_model():
    """A truncated list has to be reproducible, so ties are broken, not left."""
    pairs = [_atom_pair(residue=r) for r in (300, 100, 200)]
    assert [i["residue"] for i in key_interactions(pairs)] == [100, 200, 300]
    assert key_interactions(pairs, limit=2) == key_interactions(pairs)[:2]


@needs_network
def test_key_interactions_account_for_every_contact_they_group(jm22_tcr_pdb):
    """
    The ranked list and the atom-pair list are one measurement at two
    resolutions. If the totals did not match, the table and the picture would
    be describing different interfaces while both looked right.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    pairs = contact_pairs(model)
    grouped = key_interactions(pairs)

    assert sum(i["atom_contacts"] for i in grouped) == len(pairs)
    for kind, key in (("polar", "polar_contacts"),
                      ("hydrophobic", "hydrophobic_contacts"),
                      ("salt_bridge", "salt_bridges")):
        assert (sum(i[key] for i in grouped)
                == sum(1 for p in pairs if kind in p["kinds"]))
    assert len({(i["chain"], i["residue"], i["partner_chain"],
                 i["partner_residue"]) for i in grouped}) == len(grouped)
    scores = [i["score"] for i in grouped]
    assert scores == sorted(scores, reverse=True)


@needs_network
def test_the_peptide_the_receptor_covers_is_the_peptide_it_touches(jm22_tcr_pdb):
    """
    Per-residue burial and the contact footprint are independent readings of
    the same interface: a residue the receptor covers must be one it contacts,
    and the pieces must add up to the total buried area the panel quotes.
    """
    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    interface = result["interface"]
    burial = peptide_residue_burial(model)

    assert set(burial) == {p["position"] for p in interface["per_peptide_residue"]}
    assert burial == {p["position"]: p["buried_area"]
                      for p in interface["per_peptide_residue"]}
    assert abs(sum(burial.values())
               - interface["buried_peptide_area"]["total"]) < 0.5
    for slot in interface["per_peptide_residue"]:
        contacts = slot["alpha"] + slot["beta"]
        if burial[slot["position"]] > 0:
            assert contacts > 0, (
                f"position {slot['position']} loses area to a receptor it "
                f"never comes within {CONTACT_CUTOFF} A of")


@needs_network
def test_the_leading_interactions_are_the_ones_the_crystal_makes(jm22_tcr_pdb):
    """
    The load-bearing check: rebuilt on 1OGA's own pMHC, the ranking must name
    the residue pairs the crystal structure names. A ranking that reordered the
    interface would still print a confident table.
    """
    native = _native_interface_model("1OGA")
    native_top = key_interactions(contact_pairs(native), limit=5)

    result = build_complex(jm22_tcr_pdb, "HLA-A*02:01", "GILGFVFTL")
    model = next(iter(PDBParser(QUIET=True).get_structure(
        "c", io.StringIO(result["pdb_content"]))))
    modelled_top = key_interactions(contact_pairs(model), limit=5)

    def named(items):
        return {(i["chain"], i["residue"], i["partner_position"])
                for i in items}

    assert len(named(native_top) & named(modelled_top)) >= 4
    # JM22 reads GILGFVFTL across its bulged middle, not its anchors: the
    # anchor residues at either end are buried in the groove.
    assert all(2 <= i["partner_position"] <= 8 for i in modelled_top)
