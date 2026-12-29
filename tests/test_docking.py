"""Pose refinement: what it must preserve, and whether its score means anything.

The tests that matter here are not "does it run". They are:

* the MHC's experimental coordinates come out unchanged, because that is the
  provenance `complex_builder` establishes and refinement must not quietly
  spend it;
* the IMGT numbering survives the trip through PDBFixer and OpenMM, because
  `interface_analysis` locates CDR loops by residue number and would mislabel
  framework as CDR3 if it drifted;
* the interaction energy prefers the pose that is actually right. A scoring
  function that does not is worse than no scoring function, and this is
  checkable: the receptor of a solved complex, refined on its own template,
  should score better where it belongs than 4 A away from it.
"""
import io

import numpy as np
import pytest

from src.complex_builder import (
    ComplexBuildError,
    _detect_chains,
    build_complex,
    fetch_template,
)
from src.docking import (
    DockingError,
    has_settled,
    pick_best,
    FROZEN_CHAINS,
    PMHC_CHAINS,
    TCR_CHAINS,
    _chain_indices,
    _EnergyModel,
    _prepare,
    best_platform,
    check_available,
    refine_docking,
)

_OPENMM_OK, _OPENMM_WHY = check_available()
needs_openmm = pytest.mark.skipif(not _OPENMM_OK, reason=_OPENMM_WHY)


def _has_network():
    try:
        fetch_template("1OGA", timeout=15)
        return True
    except ComplexBuildError:
        return False


needs_network = pytest.mark.skipif(
    not _has_network(), reason="RCSB template download unavailable")


@pytest.fixture(scope="module")
def native_complex():
    """
    The 1OGA receptor placed back onto its own template.

    Standing in for a TCRBuilder2 prediction with the TCR chains of a solved
    complex keeps the test independent of the 0.5 GB structure model, and using
    the receptor's *own* template means the starting pose is the crystal pose:
    the one case where the right answer is known.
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
    return build_complex(handle.getvalue(), "HLA-A*02:01", "GILGFVFTL")


@pytest.fixture(scope="module")
def refined(native_complex):
    """One refinement, reused. Each pose costs seconds of minimisation."""
    return refine_docking(native_complex, n_poses=2, seed=1, max_iterations=400)


# --- Refusals --------------------------------------------------------------

def test_refining_nothing_is_refused():
    with pytest.raises(DockingError):
        refine_docking({})


@needs_openmm
def test_a_tcr_without_its_pmhc_is_refused():
    """
    Refinement is defined against the pMHC. A TCR on its own has no interface
    to refine and no interaction energy to report, and must be told so rather
    than handed back a number computed against nothing.
    """
    with pytest.raises(DockingError) as excinfo:
        refine_docking({"pdb_content": _tcr_only_pdb()})
    assert "chain" in str(excinfo.value).lower()


def _tcr_only_pdb():
    return ("ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00"
            "           N\n"
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00"
            "           C\n")


# --- What refinement must not change --------------------------------------

@needs_network
@needs_openmm
def test_the_mhc_keeps_its_experimental_coordinates(native_complex, refined):
    """
    The MHC and beta-2m are frozen, so their atoms must come out where they
    went in. If they move, the complex no longer carries experimental MHC
    coordinates and `complex_builder`'s provenance is no longer true.
    """
    before = _atom_coords(native_complex["pdb_content"])
    after = _atom_coords(refined["refined_pdb"])
    shared = [key for key in before if key in after and key[0] in FROZEN_CHAINS]
    assert len(shared) > 1000
    moved = max(float(np.linalg.norm(before[k] - after[k])) for k in shared)
    assert moved < 1e-3, f"the frozen MHC moved by {moved:.3f} A"


@needs_network
@needs_openmm
def test_the_tcr_and_peptide_do_move(native_complex, refined):
    """The other half of the same statement: what is free must actually relax."""
    before = _atom_coords(native_complex["pdb_content"])
    after = _atom_coords(refined["refined_pdb"])
    for chain in ("A", "B", "P"):
        shared = [k for k in before if k in after and k[0] == chain]
        moved = max(float(np.linalg.norm(before[k] - after[k])) for k in shared)
        assert moved > 0.05, f"chain {chain} was not relaxed at all"


@needs_network
@needs_openmm
def test_residue_numbering_survives_refinement(native_complex, refined):
    """
    Residue numbers and insertion codes must round-trip through PDBFixer and
    OpenMM untouched. `interface_analysis` finds CDR1/2/3 by IMGT number, so a
    renumbering here would not fail loudly — it would relabel framework as CDR3
    and report a confident wrong answer.
    """
    assert _residue_ids(refined["refined_pdb"]) == \
        _residue_ids(native_complex["pdb_content"])


@needs_network
@needs_openmm
def test_refined_complex_still_reads_as_an_interface(refined):
    """The refined pose feeds straight back into interface analysis."""
    interface = refined["interface"]
    assert "error" not in interface
    assert interface["total_atom_contacts"] > 0
    assert interface["peptide_sequence"] == "GILGFVFTL"


# --- Which pose is allowed to win ------------------------------------------

def _pose(index, energy, relaxed=True):
    return {"pose": index, "interaction_energy": energy, "relaxed": relaxed}


def test_a_pose_that_still_clashes_cannot_win():
    """
    Residual overlap moves the energy by hundreds or thousands of kcal/mol, in
    either direction. A minimisation that ran out of iterations while a loop
    was still buried in the groove can therefore produce the best-looking
    number on the page, and it must not be allowed to select the pose that gets
    reported and downloaded.
    """
    best = pick_best([_pose(0, -50.0), _pose(1, -900.0, relaxed=False),
                      _pose(2, -60.0)])
    assert best["pose"] == 2


def test_when_nothing_settles_the_best_of_a_bad_set_is_returned_and_flagged():
    """
    There is no better answer available, and returning nothing would throw away
    a result the caller can still look at. What must not happen is the failure
    going unmentioned, so the pose carries its own flag.
    """
    best = pick_best([_pose(0, 3000.0, relaxed=False),
                      _pose(1, 12.0, relaxed=False)])
    assert best["pose"] == 1
    assert best["relaxed"] is False


def test_picking_from_nothing_is_an_error():
    with pytest.raises(DockingError):
        pick_best([])


def test_a_clash_free_pose_that_still_repels_has_not_settled():
    """
    Clearing the overlap criterion is not enough. Driven into a frozen MHC it
    cannot escape, a receptor ends up with its strain spread out until no
    single pair is under 2 Å — and hundreds of kcal/mol of repulsion across the
    interface. Positive means the two bodies push each other apart, which is
    not a bound arrangement whatever the geometry looks like.
    """
    assert not has_settled({"steric_clashes": 0}, 539.3)


def test_settling_is_not_the_score_judging_itself():
    """
    The sign is the criterion, not the magnitude. A merely mediocre pose stays
    in the comparison — excluding poses for scoring badly would leave the
    winner unopposed by construction.
    """
    assert has_settled({"steric_clashes": 0}, -0.4)
    assert has_settled({"steric_clashes": 0}, -20.0)
    assert not has_settled({"steric_clashes": 3}, -60.0)


# --- Whether the score means anything -------------------------------------

@needs_network
@needs_openmm
def test_the_crystal_pose_beats_displaced_ones(native_complex):
    """
    The discriminating test, and the reason to trust anything else here. The
    receptor of a solved complex refined on its own template starts in the
    crystal pose. Slide it across the groove or lift it off the interface and
    the pose is wrong by construction; relax both the same way, score both the
    same way, and the crystal pose has to win. A score that cannot do this is
    worse than no score, because it would still produce a confident number.

    Run against the energy model directly rather than through
    `refine_docking`, so the displacements are exact rather than drawn at
    random, and along axes defined by the complex itself rather than by the
    coordinate frame the template happened to be deposited in.
    """
    topology, start, _ = _prepare(native_complex["pdb_content"])
    energies = _EnergyModel(topology, start, best_platform())
    tcr = _chain_indices(topology, TCR_CHAINS)
    pmhc = _chain_indices(topology, PMHC_CHAINS)

    # Away from the pMHC, and across it at right angles to that.
    lift = start[tcr].mean(axis=0) - start[pmhc].mean(axis=0)
    lift = lift / np.linalg.norm(lift)
    slide = np.cross(lift, np.array([1.0, 0.0, 0.0]))
    slide = slide / np.linalg.norm(slide)

    _, native = energies.relax(start)
    assert native["relaxed"], "the crystal pose itself did not settle"
    assert native["terms"]["total"] < 0

    for name, axis in (("lifted off", lift), ("slid across", slide)):
        moved = start.copy()
        moved[tcr] = moved[tcr] + axis * 0.4                      # nm, = 4 A
        _, wrong = energies.relax(moved)
        assert native["terms"]["total"] < wrong["terms"]["total"], (
            f"a pose {name} by 4 A scored better "
            f"({wrong['terms']['total']:.1f}) than the crystal pose "
            f"({native['terms']['total']:.1f}); the score does not rank poses")


@needs_network
@needs_openmm
def test_the_interaction_energy_splits_into_opposing_halves(refined):
    """
    Burying an interface is favourable in vacuum and costly in solvent. A
    result where both terms point the same way means the split is wrong, not
    that a remarkable interface was found.
    """
    terms = refined["interaction_energy_terms"]
    assert terms["gas"] < 0
    assert terms["solvation"] > 0
    assert terms["total"] == pytest.approx(terms["gas"] + terms["solvation"],
                                           abs=0.2)


@needs_network
@needs_openmm
def test_every_pose_is_reported_not_just_the_best(refined):
    """
    The spread across poses is what says whether the winner is meaningfully
    better or won by noise, so it must not be hidden.
    """
    assert len(refined["poses"]) == refined["n_poses"] == 2
    assert refined["poses"][0]["is_template_pose"]
    assert refined["poses"][0]["perturbation"]["translation_A"] == 0.0
    assert refined["best_pose"] in {p["pose"] for p in refined["poses"]}
    assert refined["interaction_energy"] == min(
        p["interaction_energy"] for p in refined["poses"])


@needs_network
@needs_openmm
def test_result_says_what_the_score_is_not(refined):
    """
    The number invites being read as a binding free energy. The result has to
    carry the correction with it, because it travels into the API and the UI
    detached from this module's docstring.
    """
    provenance = refined["provenance"]
    assert "not a binding free energy" in provenance["score"].lower()
    assert "no global search" in provenance["search"].lower()
    assert refined["peptide_side_chains"] == "experimental"


@needs_network
@needs_openmm
def test_the_reported_pose_settled(refined):
    """
    The refined complex that gets shown and downloaded must be one with no
    heavy atoms on top of each other — that is the whole reason for refining
    the copied placement, which routinely has some.
    """
    assert refined["relaxed"]
    assert refined["steric_clashes"] == 0
    assert refined["relaxed_poses"] >= 1
    assert refined["interaction_energy"] < 0


# --- Helpers ---------------------------------------------------------------

def _model(pdb_text):
    from Bio.PDB import PDBParser
    return next(iter(PDBParser(QUIET=True).get_structure(
        "x", io.StringIO(pdb_text))))


def _atom_coords(pdb_text):
    return {(c.id, r.id, a.get_id()): a.coord
            for c in _model(pdb_text) for r in c for a in r
            if a.element != "H"}


def _residue_ids(pdb_text):
    return [(c.id, r.id, r.get_resname())
            for c in _model(pdb_text) for r in c if r.id[0] == " "]
