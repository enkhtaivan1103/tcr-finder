"""Locally refine a TCR-pMHC pose and score the interface it settles into.

`complex_builder` places a predicted TCR into the docking geometry of a solved
complex and stops there. The result is a rigid superposition: the two halves
were never relaxed against each other, so the interface carries atom pairs
closer than van der Waals contact, side chains point wherever the template and
the prediction happened to leave them, and a threaded peptide has no side
chains at all. `interface_analysis` refuses to report an energy on that
geometry for exactly this reason, and it is right to.

This module removes that objection. It perturbs the copied pose, relaxes each
perturbation with a real molecular mechanics force field, and scores the
relaxed interfaces, keeping the best one. What comes out is a pose that is
physically self-consistent — no residual clashes, side chains packed against
each other — and an interaction energy that is a property of the model rather
than an artefact of how the superposition happened to collide.

What is searched, and what is not
---------------------------------
The search is **local**. Poses are drawn from a small neighbourhood of the
template placement (translations of about an angstrom, rotations of a few
degrees) and refined; nothing here explores the surface of the MHC looking for
a binding site. That is a deliberate restriction rather than a shortcut. TCRs
engage class I pMHC in a conserved diagonal mode, so the template pose is a
good starting point and a global search would spend its time on placements no
receptor adopts. The cost of the restriction is that this cannot discover that
a receptor binds somewhere else, and it cannot conclude that a receptor does
not bind at all: a non-binder refined against a pMHC still produces a relaxed
pose and a negative interaction energy, because two proteins pressed together
always find some favourable contacts.

So the question this answers is "is the copied pose physically viable for this
receptor, and how much does it have to move to become so", not "does this TCR
bind this peptide". The second question is what the affinity model and the
presentation model are for.

What moves
----------
The MHC heavy chain and beta-2-microglobulin are held rigid. Their coordinates
are experimental, they are the frame the whole assembly is expressed in, and
freezing them keeps `complex_builder`'s provenance intact: what comes out of
here still has an experimental MHC. The TCR and the peptide are free. The TCR
is a prediction to begin with, so relaxing it costs nothing that was not
already modelled, and the peptide has to be free because a threaded peptide's
side chains are rebuilt here and start in an arbitrary rotamer.

The score
---------
Interaction energy is single-trajectory MM-GBSA: the complex, the TCR alone and
the pMHC alone are all evaluated at the *bound* coordinates, and

    dE = E(complex) - E(TCR) - E(pMHC)

Because the geometry is identical in all three, every bonded term cancels
exactly and what survives is the intermolecular van der Waals and electrostatic
energy plus the desolvation penalty for burying the interface. Both halves are
reported separately, since they pull in opposite directions and their balance
says more than the sum.

This is an interaction energy, not a binding free energy. It has no entropy
term, no explicit water, and no reorganisation term for the conformational
change each partner undergoes on binding, and single-trajectory MM-GBSA is
known to separate poses far better than it separates binders from non-binders.
Use it to compare poses of one complex — which is what it is used for here, to
pick among the refined perturbations — and treat comparisons across different
receptors or peptides as weak evidence at best.

How finely it ranks is measurable, and `scripts/validate_docking.py` measures
it: a solved complex's own receptor, placed back on its own template, starts in
the crystal pose, and displacing it from there in known directions says where
the score puts its minimum. On 1OGA, pulling the receptor off the interface or
sliding it across the groove costs 40-60 kcal/mol by 4 A, as it should. Pressing
it 1-2 A *into* the groove gains about 10, because burying more surface is
rewarded and a rigid MHC cannot push back the way a real one would. So the
crystal pose is not quite the score's minimum, and the resolution that follows
is the thing to hold on to: poses within a couple of angstroms of each other
are not separable, and only displacements of several angstroms are told apart
reliably.

Which is worth stating plainly, because the perturbations here are smaller than
that - about an angstrom and a few degrees - so the whole ensemble sits inside
the resolution limit. Whichever perturbed pose comes out ahead is therefore not
a better geometry in any meaningful sense, and this module does not claim it
is. The ensemble earns its cost the other way round: the spread of scores
across it is the error bar on the number that gets reported.

The energy is only a reading of the interface once the interface has actually
settled, which is not guaranteed: a perturbation that drives a loop into the
groove can leave a pair of heavy atoms on top of each other that the minimiser
does not work out within its iteration budget, and one such pair puts the
number in the thousands of kcal/mol. Poses are therefore re-minimised while
hard clashes remain, and one that still clashes at the end is reported with its
number but excluded from the comparison — it is a statement about the minimiser
rather than about the receptor.

Cost
----
Roughly 5-15 seconds per pose on a GPU platform and a minute or two per pose on
CPU, for a system of about 13,000 atoms. The dependency is optional and shared
with structure prediction: OpenMM and PDBFixer are already what TCRBuilder2
uses for its own refinement step, so a machine that can predict a TCR structure
can run this.
"""
import io
import math
import os

import numpy as np
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree

from .complex_builder import (
    CHAIN_B2M,
    CHAIN_MHC,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
)
from .interface_analysis import (
    InterfaceAnalysisError,
    analyse_tcr_peptide_interface,
)

# The two halves of the interaction. The peptide belongs to the pMHC side: what
# the receptor recognises is the peptide sitting in the groove, not either one
# on its own.
TCR_CHAINS = (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA)
PMHC_CHAINS = (CHAIN_MHC, CHAIN_B2M, CHAIN_PEPTIDE)

# What is held rigid. Deliberately *not* the whole pMHC side: the peptide is
# part of the pMHC for the purpose of splitting the interaction energy, but it
# has to be free to move, because a threaded peptide's side chains are rebuilt
# here and start in an arbitrary rotamer. Freezing the MHC and beta-2m keeps
# their experimental coordinates untouched and fixes the frame every
# displacement in the result is measured in.
FROZEN_CHAINS = (CHAIN_MHC, CHAIN_B2M)

# ff14SB with the GBn2 implicit solvent model, which is the Amber combination
# these systems are parameterised for. Explicit water would be more faithful and
# is not affordable here: it needs equilibration and sampling, not minimisation.
FORCE_FIELD_FILES = ("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")

# Long enough that the electrostatics of a buried interface are not truncated
# through it; short enough to keep an energy evaluation interactive.
NONBONDED_CUTOFF_NM = 1.8

# Force groups, so the interaction energy can be split into the part that comes
# from the force field in vacuum and the part that comes from implicit solvent.
GROUP_GAS = 0
GROUP_SOLVATION = 1

# Perturbation sizes. These are local moves - the pose is being refined, not
# searched for - and are comparable to the rigid-body steps a docking protocol
# takes during its refinement stage.
TRANSLATION_SIGMA_A = 1.0
ROTATION_SIGMA_DEG = 4.0

DEFAULT_POSES = 8
DEFAULT_MAX_ITERATIONS = 1000
# A perturbation that drives a backbone into the groove can need more than one
# pass of the minimiser to work its way out. Poses are re-minimised while hard
# clashes remain, up to this many passes in total.
MAX_RELAX_ROUNDS = 3
MINIMISER_TOLERANCE_KJ_PER_NM = 10.0

# A heavy-atom pair closer than this is a hard clash. Same rule as
# `complex_builder._contact_metrics`, so before-and-after counts are comparable.
CLASH_DISTANCE_A = 2.0
# Heavy-atom pairs within this are interface contacts, matching
# `interface_analysis.CONTACT_CUTOFF`.
CONTACT_DISTANCE_A = 4.5

# Atoms this far from the other partner cannot reach it after a perturbation of
# a few angstroms, so they are ignored when counting clashes and contacts.
NEIGHBOUR_SEARCH_A = 12.0

KJ_PER_KCAL = 4.184


class DockingError(RuntimeError):
    """Raised when a pose cannot be refined."""


def check_available():
    """Return (ok, message) describing whether refinement can run."""
    try:
        import openmm                              # noqa: F401
        from openmm import app                     # noqa: F401
    except Exception as e:
        return False, (
            "OpenMM is not installed. Install with `pip install openmm "
            f"pdbfixer`; it is the same dependency TCRBuilder2 uses. ({e})")
    try:
        import pdbfixer                            # noqa: F401
    except Exception as e:
        return False, f"pdbfixer is not installed (`pip install pdbfixer`). ({e})"
    try:
        from openmm import app
        app.ForceField(*FORCE_FIELD_FILES)
    except Exception as e:                         # pragma: no cover - install drift
        return False, (
            f"OpenMM is installed but its force field data is not usable: {e}")
    return True, f"Pose refinement is available on the {best_platform()} platform."


def best_platform():
    """The fastest OpenMM platform present, by name."""
    import openmm
    available = {openmm.Platform.getPlatform(i).getName()
                 for i in range(openmm.Platform.getNumPlatforms())}
    for name in ("CUDA", "HIP", "OpenCL", "CPU", "Reference"):
        if name in available:
            return name
    raise DockingError("OpenMM reports no usable platform.")


# --- Preparation -----------------------------------------------------------

def _prepare(pdb_text, ph=7.0):
    """
    Complete the model's chemistry so a force field can be applied to it.

    A complex out of `complex_builder` is missing everything a force field
    needs and a crystallographic model does not carry: hydrogens throughout,
    terminal oxygens, and - where the peptide was threaded onto a template
    backbone - entire side chains. PDBFixer builds them.

    Whole missing *residues* are explicitly not built. Where a template's chain
    breaks because residues were disordered, that gap is real information and
    filling it would invent backbone that nobody observed.
    """
    from openmm import unit
    from pdbfixer import PDBFixer

    try:
        fixer = PDBFixer(pdbfile=io.StringIO(pdb_text))
    except Exception as e:
        raise DockingError(f"Could not read the complex: {e}")

    try:
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.removeHeterogens(False)
        fixer.findMissingAtoms()
        rebuilt = sum(len(atoms) for atoms in fixer.missingAtoms.values())
        rebuilt_residues = len(fixer.missingAtoms)
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(ph)
    except Exception as e:
        raise DockingError(f"Could not complete the model's chemistry: {e}")

    chains = {c.id for c in fixer.topology.chains()}
    missing = [c for c in TCR_CHAINS + PMHC_CHAINS if c not in chains]
    if missing:
        raise DockingError(
            f"The complex is missing chain(s) {', '.join(missing)}. Pose "
            f"refinement needs the assembled complex from complex_builder, "
            f"with chains {'/'.join(TCR_CHAINS + PMHC_CHAINS)}.")

    positions = np.array(
        fixer.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    return fixer.topology, positions, {
        "rebuilt_heavy_atoms": rebuilt,
        "rebuilt_residues": rebuilt_residues,
    }


def _chain_indices(topology, chain_ids):
    """Atom indices belonging to the given chains, in topology order."""
    wanted = set(chain_ids)
    return np.array([a.index for a in topology.atoms()
                     if a.residue.chain.id in wanted], dtype=int)


def _heavy_mask(topology):
    return np.array([a.element is None or a.element.symbol != "H"
                     for a in topology.atoms()])


# --- Energies --------------------------------------------------------------

def _is_solvation_force(force):
    import openmm
    return isinstance(force, (openmm.CustomGBForce, openmm.GBSAOBCForce))


def _tag_forces(system):
    """
    Split the force field into its vacuum and implicit-solvent halves.

    Also drops the reaction field out of the direct Coulomb term. OpenMM's
    non-periodic cutoff applies a reaction field at the solvent dielectric by
    default; with an implicit solvent model already accounting for screening,
    leaving it in would count the solvent twice. Amber's own implicit-solvent
    convention is Coulomb in vacuum plus GB, which is what setting the
    dielectric to 1 restores.
    """
    import openmm
    for force in system.getForces():
        force.setForceGroup(
            GROUP_SOLVATION if _is_solvation_force(force) else GROUP_GAS)
        if isinstance(force, openmm.NonbondedForce):
            force.setReactionFieldDielectric(1.0)


def _make_system(forcefield, topology):
    from openmm import app, unit
    try:
        system = forcefield.createSystem(
            topology,
            nonbondedMethod=app.CutoffNonPeriodic,
            nonbondedCutoff=NONBONDED_CUTOFF_NM * unit.nanometer,
            # Minimisation only, so nothing needs constraining, and constraints
            # spanning a frozen atom are an error rather than a saving.
            constraints=None,
            rigidWater=False)
    except Exception as e:
        raise DockingError(
            f"The force field could not be applied to the complex: {e}. This "
            f"usually means a residue the model contains is not a standard "
            f"amino acid.")
    _tag_forces(system)
    return system


def _make_context(system, platform_name):
    import openmm
    from openmm import unit
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    return openmm.Context(system, integrator,
                          openmm.Platform.getPlatformByName(platform_name))


class _EnergyModel:
    """
    The three systems a single-trajectory interaction energy needs.

    The complex, the TCR on its own and the pMHC on its own are built once and
    evaluated repeatedly at whatever coordinates a pose has settled into. The
    two isolated halves are never minimised - that is the whole point of the
    single-trajectory approximation, and it is what makes the bonded terms
    cancel.
    """

    def __init__(self, topology, positions, platform_name):
        from openmm import app

        forcefield = app.ForceField(*FORCE_FIELD_FILES)
        self.topology = topology
        self.tcr_idx = _chain_indices(topology, TCR_CHAINS)
        self.pmhc_idx = _chain_indices(topology, PMHC_CHAINS)
        self.peptide_idx = _chain_indices(topology, (CHAIN_PEPTIDE,))
        heavy = _heavy_mask(topology)
        self.tcr_heavy = np.array([i for i in self.tcr_idx if heavy[i]])
        self.pmhc_heavy = np.array([i for i in self.pmhc_idx if heavy[i]])
        if not len(self.tcr_idx) or not len(self.pmhc_idx):
            raise DockingError("The complex has no TCR or no pMHC atoms.")

        self.system = _make_system(forcefield, topology)
        # Zero mass pins an atom in place during minimisation without affecting
        # any energy it contributes to.
        self.frozen_idx = _chain_indices(topology, FROZEN_CHAINS)
        for index in self.frozen_idx:
            self.system.setParticleMass(int(index), 0.0)
        self.context = _make_context(self.system, platform_name)

        self._parts = {}
        for name, chain_ids, indices in (
                ("tcr", TCR_CHAINS, self.tcr_idx),
                ("pmhc", PMHC_CHAINS, self.pmhc_idx)):
            sub_topology = self._subset(topology, positions, chain_ids, indices)
            system = _make_system(forcefield, sub_topology)
            self._parts[name] = (indices, _make_context(system, platform_name))

    @staticmethod
    def _subset(topology, positions, chain_ids, indices):
        """
        A topology holding only the given chains.

        Modeller preserves the order of what it keeps, so index *i* of the
        result is `indices[i]` of the original. That correspondence is what
        lets one coordinate array serve all three systems, and it is checked
        rather than assumed.
        """
        from openmm import app, unit

        modeller = app.Modeller(
            topology, unit.Quantity(positions, unit.nanometer))
        modeller.delete([c for c in modeller.topology.chains()
                         if c.id not in set(chain_ids)])
        kept = list(modeller.topology.atoms())
        if len(kept) != len(indices):
            raise DockingError(                    # pragma: no cover
                "Splitting the complex lost atoms; the model's chains are not "
                "what was expected.")
        original = list(topology.atoms())
        for sub_atom, index in zip(kept, indices):
            if sub_atom.name != original[index].name:
                raise DockingError(                # pragma: no cover
                    "Splitting the complex reordered its atoms.")
        return modeller.topology

    def _energy(self, context, positions):
        from openmm import unit
        context.setPositions(unit.Quantity(positions, unit.nanometer))
        terms = {}
        for name, group in (("gas", GROUP_GAS), ("solvation", GROUP_SOLVATION)):
            state = context.getState(getEnergy=True, groups={group})
            terms[name] = state.getPotentialEnergy().value_in_unit(
                unit.kilojoule_per_mole)
        return terms

    def minimise(self, positions, max_iterations):
        """Relax the free atoms and return the coordinates they settle into."""
        from openmm import LocalEnergyMinimizer, unit

        self.context.setPositions(unit.Quantity(positions, unit.nanometer))
        try:
            LocalEnergyMinimizer.minimize(
                self.context,
                tolerance=(MINIMISER_TOLERANCE_KJ_PER_NM
                           * unit.kilojoule_per_mole / unit.nanometer),
                maxIterations=max_iterations)
        except Exception as e:
            raise DockingError(f"Energy minimisation failed: {e}")
        state = self.context.getState(getPositions=True)
        return np.array(state.getPositions(asNumpy=True).value_in_unit(
            unit.nanometer), dtype=np.float64)

    def geometry(self, positions):
        return _pose_geometry(positions, self.tcr_heavy, self.pmhc_heavy)

    def relax(self, positions, max_iterations=DEFAULT_MAX_ITERATIONS,
              max_rounds=MAX_RELAX_ROUNDS):
        """
        Minimise until the interface settles, and say whether it did.

        Overlapping heavy atoms are re-minimised rather than accepted, since
        one pair is worth thousands of kcal/mol. `has_settled` decides what
        counts as having got there.
        """
        refined = self.minimise(positions, max_iterations)
        geometry = self.geometry(refined)
        rounds = 1
        while geometry["steric_clashes"] and rounds < max_rounds:
            refined = self.minimise(refined, max_iterations)
            geometry = self.geometry(refined)
            rounds += 1
        terms = self.interaction_energy(refined)
        return refined, {
            "terms": terms,
            "relax_rounds": rounds,
            "relaxed": has_settled(geometry, terms["total"]),
            **geometry,
        }

    def interaction_energy(self, positions):
        """
        dE = E(complex) - E(TCR) - E(pMHC), in kcal/mol, split by origin.

        Negative is favourable. `gas` is van der Waals plus Coulomb across the
        interface; `solvation` is the desolvation cost of burying it, which is
        positive for any real interface.
        """
        whole = self._energy(self.context, positions)
        parts = {name: self._energy(context, positions[indices])
                 for name, (indices, context) in self._parts.items()}
        terms = {}
        for key in ("gas", "solvation"):
            delta = whole[key] - parts["tcr"][key] - parts["pmhc"][key]
            terms[key] = delta / KJ_PER_KCAL
        terms["total"] = terms["gas"] + terms["solvation"]
        return terms


# --- Rigid-body moves ------------------------------------------------------

def _rotation_matrix(axis, angle):
    """Rodrigues' rotation formula."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (np.eye(3) + math.sin(angle) * cross
            + (1.0 - math.cos(angle)) * (cross @ cross))


def _perturb(positions, moving_idx, pivot, rng,
             translation_sigma_nm, rotation_sigma_rad):
    """
    Move one partner as a rigid body about `pivot`.

    Rotating about the interface rather than the receptor's own centre of mass
    is what makes a few degrees a small move: the same rotation applied about a
    distant centre would sweep the contact region several angstroms and stop
    being a local perturbation.
    """
    axis = rng.normal(size=3)
    norm = np.linalg.norm(axis)
    axis = axis / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0])
    angle = rng.normal(0.0, rotation_sigma_rad)
    shift = rng.normal(0.0, translation_sigma_nm, size=3)

    moved = positions.copy()
    rotation = _rotation_matrix(axis, angle)
    moved[moving_idx] = (positions[moving_idx] - pivot) @ rotation.T + pivot + shift
    return moved, {"rotation_deg": round(float(abs(math.degrees(angle))), 2),
                   "translation_A": round(float(np.linalg.norm(shift) * 10.0), 2)}


def _interface_pivot(positions, moving_idx, static_idx):
    """
    Centroid of the moving partner's atoms that are near the other one.

    Falls back to the whole partner when the two are not in contact at all,
    which only happens if the assembled complex was already broken.
    """
    tree = cKDTree(positions[static_idx])
    near = tree.query_ball_point(positions[moving_idx],
                                 r=NEIGHBOUR_SEARCH_A / 10.0)
    contact = [i for i, hits in zip(moving_idx, near) if hits]
    return positions[contact or moving_idx].mean(axis=0)


# --- Geometry read off a pose ----------------------------------------------

def _cross_pairs(positions, a_idx, b_idx, cutoff_a):
    """Heavy-atom pairs across the interface within a cutoff, as a count."""
    tree = cKDTree(positions[b_idx])
    hits = tree.query_ball_point(positions[a_idx], r=cutoff_a / 10.0)
    return sum(len(h) for h in hits)


def _min_distance(positions, a_idx, b_idx):
    tree = cKDTree(positions[b_idx])
    distances, _ = tree.query(positions[a_idx], k=1)
    return float(distances.min()) * 10.0


def _pose_geometry(positions, tcr_heavy, pmhc_heavy):
    return {
        "steric_clashes": _cross_pairs(
            positions, tcr_heavy, pmhc_heavy, CLASH_DISTANCE_A),
        # TCR against the whole pMHC, which is a wider interface than the
        # TCR-against-peptide count `interface_analysis` reports.
        "tcr_pmhc_contacts": _cross_pairs(
            positions, tcr_heavy, pmhc_heavy, CONTACT_DISTANCE_A),
        "min_tcr_pmhc_distance": round(
            _min_distance(positions, tcr_heavy, pmhc_heavy), 2),
    }


def _displacement(start, end, indices):
    """
    RMSD of a set of atoms between two poses, in angstroms.

    No superposition is applied and none is wanted: the MHC is frozen, so both
    poses are already in the same frame and this measures how far the atoms
    actually travelled rather than how much their internal geometry changed.
    """
    diff = end[indices] - start[indices]
    return float(np.sqrt((diff ** 2).sum(axis=1).mean())) * 10.0


# --- Output ----------------------------------------------------------------

def _to_pdb(topology, positions, keep_hydrogens=False):
    from openmm import app, unit

    modeller = app.Modeller(topology, unit.Quantity(positions, unit.nanometer))
    if not keep_hydrogens:
        modeller.delete([a for a in modeller.topology.atoms()
                         if a.element is not None and a.element.symbol == "H"])
    handle = io.StringIO()
    # keepIds preserves chain letters, residue numbers and insertion codes, so
    # the IMGT numbering the CDR loops are located by survives the round trip.
    app.PDBFile.writeFile(modeller.topology, modeller.positions, handle,
                          keepIds=True)
    return handle.getvalue()


def _interface_of(pdb_text):
    try:
        model = next(iter(PDBParser(QUIET=True).get_structure(
            "refined", io.StringIO(pdb_text))))
        return analyse_tcr_peptide_interface(model)
    except InterfaceAnalysisError as e:
        return {"error": str(e)}
    except Exception as e:                         # pragma: no cover
        return {"error": f"The refined interface could not be measured: {e}"}


def has_settled(geometry, interaction_energy):
    """
    Whether a minimised pose is one whose energy means anything.

    Two conditions, and a pose has to meet both.

    No heavy atoms on top of each other. A single overlapping pair left behind
    by a minimisation that ran out of iterations puts the number in the
    thousands of kcal/mol, and that is a statement about the minimiser.

    And a *favourable* interaction energy. A pose can clear the overlap
    criterion and still be a receptor pressed into a frozen MHC it cannot
    escape: minimisation spreads the strain out until no single pair is under
    2 A, leaving hundreds of kcal/mol of repulsion distributed across the whole
    interface. Positive means the two bodies repel each other, which is not a
    bound arrangement whatever the geometry looks like.

    The second condition is not the score judging itself. It is not "this pose
    scored badly so ignore it" — a pose scoring -20 against another at -60 is
    kept and reported. It is the sign change that matters, because a repulsive
    interface is not an interface.
    """
    return geometry["steric_clashes"] == 0 and interaction_energy < 0


def pick_best(poses):
    """
    The best-scoring pose among those that actually settled.

    A pose that did not settle — see `has_settled` — is excluded from the
    comparison however good its number looks, because the number is not a
    reading of the interface. If nothing settled there is no better answer to
    give than the best of a bad set, so one is returned and its own `relaxed`
    flag says what it is.
    """
    if not poses:
        raise DockingError("No poses were refined.")
    settled = [p for p in poses if p["relaxed"]]
    return min(settled or poses, key=lambda p: p["interaction_energy"])


# --- Entry point -----------------------------------------------------------

def refine_docking(complex_result, n_poses=DEFAULT_POSES, seed=0,
                   perturbation_scale=1.0, max_iterations=DEFAULT_MAX_ITERATIONS,
                   platform=None, keep_hydrogens=False, progress=None):
    """
    Refine the pose in a built complex and score the interface it settles into.

    `complex_result` is what `complex_builder.build_complex` returns. The first
    pose refined is always the copied template placement itself, unperturbed,
    so every other pose can be compared against the thing it is trying to
    improve on; the rest are random rigid-body perturbations of it.

    Returns the best-scoring refined pose, the score of every pose tried, how
    far the receptor moved to reach it, and the interface measured on the
    refined coordinates rather than on the rigid superposition. Only poses that
    settled compete for best — `has_settled` says what that means — though
    every pose tried is reported either way.
    """
    ok, message = check_available()
    if not ok:
        raise DockingError(message)

    pdb_text = (complex_result or {}).get("pdb_content")
    if not pdb_text:
        raise DockingError(
            "No complex to refine. Pose refinement takes the assembled complex "
            "from complex_builder.build_complex().")
    n_poses = max(1, int(n_poses))

    platform_name = platform or best_platform()
    topology, start, preparation = _prepare(pdb_text)
    energies = _EnergyModel(topology, start, platform_name)

    pivot = _interface_pivot(start, energies.tcr_idx, energies.pmhc_idx)

    rng = np.random.default_rng(seed)
    translation_sigma = TRANSLATION_SIGMA_A * perturbation_scale / 10.0
    rotation_sigma = math.radians(ROTATION_SIGMA_DEG * perturbation_scale)

    poses = []
    coordinates = []
    for index in range(n_poses):
        if progress is not None:
            progress(index, n_poses)
        if index == 0:
            trial, move = start, {"rotation_deg": 0.0, "translation_A": 0.0}
        else:
            trial, move = _perturb(start, energies.tcr_idx, pivot, rng,
                                   translation_sigma, rotation_sigma)

        refined, outcome = energies.relax(trial, max_iterations)
        terms = outcome.pop("terms")
        record = {
            "pose": index,
            "is_template_pose": index == 0,
            "perturbation": move,
            "interaction_energy": round(terms["total"], 1),
            "interaction_energy_terms": {k: round(v, 1) for k, v in terms.items()},
            "tcr_displacement": round(
                _displacement(start, refined, energies.tcr_idx), 2),
            "peptide_displacement": round(
                _displacement(start, refined, energies.peptide_idx), 2),
            # A pose that did not settle is reported rather than dropped — what
            # was tried is part of the result — but it does not compete.
            **outcome,
        }
        poses.append(record)
        coordinates.append(refined)

    if progress is not None:
        progress(n_poses, n_poses)

    settled = [p for p in poses if p["relaxed"]]
    best_record = pick_best(poses)
    best_positions = coordinates[best_record["pose"]]
    refined_pdb = _to_pdb(topology, best_positions, keep_hydrogens)
    scores = sorted(p["interaction_energy"] for p in settled)
    template_pose = poses[0]
    started = {
        "steric_clashes": complex_result.get("steric_clashes"),
        "min_tcr_pmhc_distance": complex_result.get("min_tcr_pmhc_distance"),
    }

    threaded = complex_result.get("peptide_source") == "threaded_backbone"
    return {
        "refined_pdb": refined_pdb,
        "best_pose": best_record["pose"],
        "interaction_energy": best_record["interaction_energy"],
        "interaction_energy_terms": best_record["interaction_energy_terms"],
        "tcr_displacement": best_record["tcr_displacement"],
        "peptide_displacement": best_record["peptide_displacement"],
        "steric_clashes": best_record["steric_clashes"],
        "tcr_pmhc_contacts": best_record["tcr_pmhc_contacts"],
        "min_tcr_pmhc_distance": best_record["min_tcr_pmhc_distance"],
        "before_refinement": started,
        "relaxed": best_record["relaxed"],
        "template_pose_energy": template_pose["interaction_energy"],
        "template_pose_relaxed": template_pose["relaxed"],
        "improved_on_template_pose": (
            template_pose["relaxed"]
            and best_record["interaction_energy"]
            < template_pose["interaction_energy"]),
        "poses": poses,
        "n_poses": len(poses),
        "relaxed_poses": len(settled),
        # Across the poses that settled, so a single unconverged pose cannot
        # inflate the spread into meaninglessness.
        "energy_spread": (round(scores[-1] - scores[0], 1)
                          if len(scores) > 1 else None),
        "interface": _interface_of(refined_pdb),
        "platform": platform_name,
        # interface_analysis reports `peptide_side_chains_modelled` True for a
        # refined complex whether the side chains were solved or rebuilt here.
        # This says which, so the distinction is not lost downstream.
        "peptide_side_chains": "rebuilt" if threaded else "experimental",
        "rebuilt_heavy_atoms": preparation["rebuilt_heavy_atoms"],
        "rebuilt_residues": preparation["rebuilt_residues"],
        "settings": {
            "n_poses": n_poses,
            "seed": seed,
            "perturbation_scale": perturbation_scale,
            "translation_sigma_A": TRANSLATION_SIGMA_A * perturbation_scale,
            "rotation_sigma_deg": ROTATION_SIGMA_DEG * perturbation_scale,
            "max_iterations": max_iterations,
            "force_field": " + ".join(FORCE_FIELD_FILES),
        },
        "provenance": {
            "search": (
                f"local refinement of the pose copied from PDB "
                f"{complex_result.get('template_pdb_id', '?')}: "
                f"{n_poses} rigid-body perturbations of up to a few angstroms "
                f"and degrees, each relaxed with {FORCE_FIELD_FILES[0]} and "
                f"GBn2 implicit solvent. No global search was performed, so "
                f"this cannot find a different binding mode and cannot show "
                f"that the receptor does not bind"),
            "mhc": (
                "held rigid throughout; its experimental coordinates are "
                "unchanged by refinement"),
            "tcr": "free to relax against the pMHC",
            "peptide": (
                "side chains rebuilt here and minimised — they are modelled, "
                "not experimental" if threaded else
                "experimental coordinates, free to relax"),
            "score": (
                "single-trajectory MM-GBSA interaction energy. Not a binding "
                "free energy: no entropy, no explicit water, no reorganisation "
                "term. It ranks poses of one complex; it does not tell binders "
                "from non-binders"),
        },
    }


if __name__ == "__main__":                         # pragma: no cover
    import sys
    import time

    from .complex_builder import build_complex

    ok, message = check_available()
    print(f"available: {ok} — {message}")
    if not ok:
        sys.exit(1)
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path or not os.path.exists(path):
        print("usage: python -m src.docking <predicted_tcr.pdb> "
              "[allele] [peptide]")
        sys.exit(2)
    allele = sys.argv[2] if len(sys.argv) > 2 else "HLA-A*02:01"
    peptide = sys.argv[3] if len(sys.argv) > 3 else "GILGFVFTL"

    complex_result = build_complex(open(path).read(), allele, peptide)
    print(f"built {complex_result['n_atoms']} atoms on template "
          f"{complex_result['template_pdb_id']}, "
          f"{complex_result['steric_clashes']} clashes")
    started = time.time()
    result = refine_docking(complex_result)
    print(f"refined {result['n_poses']} poses in {time.time() - started:.0f}s "
          f"on {result['platform']}")
    for pose in result["poses"]:
        print(f"  pose {pose['pose']}: {pose['interaction_energy']:9.1f} kcal/mol "
              f"moved {pose['tcr_displacement']:.2f} A, "
              f"{pose['steric_clashes']} clashes")
    print(f"best {result['interaction_energy']} kcal/mol "
          f"({result['interaction_energy_terms']}), "
          f"template pose {result['template_pose_energy']}")
