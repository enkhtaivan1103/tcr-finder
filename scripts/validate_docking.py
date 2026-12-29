"""Check that the pose score prefers the pose that is actually right.

`src/docking.py` relaxes a TCR-pMHC pose and scores the interface it settles
into with a single-trajectory MM-GBSA interaction energy. That number is only
worth reporting if it ranks poses correctly, and there is one case where the
right answer is known: a solved complex's own receptor, placed back onto its
own template, starts in the crystal pose.

Method. The TCR chains are lifted out of a solved complex and handed to
`build_complex` as though they had been predicted, which reproduces the crystal
pose. The receptor is then displaced along three axes defined by the complex
itself - away from the pMHC, across it, and into it - relaxed with the same
protocol at every offset, and scored the same way. What the output shows is
where the score puts its minimum relative to the crystal pose, which is the
honest way to state the score's resolution.

On 1OGA the answer is not a clean pass. Pulled off the interface or slid across
the groove, the score falls off exactly as it should. Pressed 1-2 A *into* the
groove it improves on the crystal pose by about 10 kcal/mol, because burying
more surface is rewarded and the rigid MHC cannot push back the way a real one
would. That is an ordinary and well-documented property of MM-GBSA rather than
a bug here - a crystal pose optimises a free energy with entropy and explicit
solvent in it, and this does not - but it bounds what the number can be used
for: poses within ~2 A of each other are not separable, and only displacements
of several angstroms are told apart reliably.

What this does not test at all is whether the score can tell a binder from a
non-binder. It cannot, and no amount of this would show otherwise: every pose
here is the same receptor on the same peptide, and the only thing varying is
where it sits.

    python scripts/validate_docking.py
    python scripts/validate_docking.py --pdb-id 2BNR --offsets 0 1 2 4
"""
import argparse
import copy
import io
import os
import sys

import numpy as np
from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.Model import Model
from Bio.PDB.Structure import Structure

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.complex_builder as cb                                  # noqa: E402
from src.docking import (                                         # noqa: E402
    PMHC_CHAINS,
    TCR_CHAINS,
    _chain_indices,
    _EnergyModel,
    _prepare,
    best_platform,
    check_available,
)

PARSER = PDBParser(QUIET=True)


def predicted_like_tcr(pdb_id):
    """A solved complex's TCR chains, renamed A/B, as if freshly predicted."""
    model = next(iter(PARSER.get_structure(pdb_id, cb.fetch_template(pdb_id))))
    alpha, beta = cb._detect_chains(model)["tcr"]
    out = Model(0)
    for chain, new_id in ((alpha, "A"), (beta, "B")):
        chain = copy.deepcopy(chain)
        chain.detach_parent()
        for residue in list(chain):
            if residue.id[0] != " ":
                chain.detach_child(residue.id)
        chain.id = new_id
        out.add(chain)
    structure = Structure(pdb_id)
    structure.add(out)
    handle = io.StringIO()
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(handle)
    return handle.getvalue()


def axes(positions, tcr, pmhc):
    """Three directions defined by the complex, not by the deposition frame."""
    off = positions[tcr].mean(axis=0) - positions[pmhc].mean(axis=0)
    off = off / np.linalg.norm(off)
    across = np.cross(off, np.array([1.0, 0.0, 0.0]))
    across = across / np.linalg.norm(across)
    return {"off the interface": off,
            "across the groove": across,
            "into the groove": -off}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-id", default="1OGA",
                        help="template to use as both receptor and pMHC")
    parser.add_argument("--offsets", type=float, nargs="+",
                        default=[0.0, 1.0, 2.0, 4.0],
                        help="displacements in angstroms")
    args = parser.parse_args()

    ok, message = check_available()
    if not ok:
        print(message)
        return 1

    template = next(t for t in cb.TEMPLATES if t.pdb_id == args.pdb_id.upper())
    complex_result = cb.build_complex(
        predicted_like_tcr(template.pdb_id), template.allele, template.peptide)
    topology, start, _ = _prepare(complex_result["pdb_content"])
    platform = best_platform()
    energies = _EnergyModel(topology, start, platform)
    tcr = _chain_indices(topology, TCR_CHAINS)
    pmhc = _chain_indices(topology, PMHC_CHAINS)

    print(f"{template.pdb_id} {template.allele} {template.peptide} on the "
          f"{platform} platform")
    print(f"{'direction':20s} {'offset':>7s} {'total':>9s} {'gas':>9s} "
          f"{'solv':>8s} {'contacts':>9s} {'clashes':>8s}  settled")

    reference = None
    minima = {}
    for name, axis in axes(start, tcr, pmhc).items():
        for offset in args.offsets:
            positions = start.copy()
            positions[tcr] = positions[tcr] + axis * (offset / 10.0)
            _, outcome = energies.relax(positions)
            terms = outcome["terms"]
            if offset == 0.0 and reference is None:
                reference = terms["total"]
            better = outcome["relaxed"] and terms["total"] < reference
            if better and offset:
                best = minima.get(name)
                if best is None or terms["total"] < best[1]:
                    minima[name] = (offset, terms["total"])
            print(f"{name:20s} {offset:6.1f}Å {terms['total']:9.1f} "
                  f"{terms['gas']:9.1f} {terms['solvation']:8.1f} "
                  f"{outcome['tcr_pmhc_contacts']:9d} "
                  f"{outcome['steric_clashes']:8d}  "
                  f"{'yes' if outcome['relaxed'] else 'NO'}"
                  f"{'' if not (better and offset) else '   <- better than the crystal pose'}")

    print()
    print(f"crystal pose: {reference:.1f} kcal/mol")
    if not minima:
        print("the crystal pose scored best in every direction tried")
        return 0
    worst = max(minima.items(), key=lambda kv: reference - kv[1][1])
    name, (offset, energy) = worst
    print(f"the score's minimum is not the crystal pose: {offset:.0f} Å "
          f"{name} scores {energy:.1f}, {reference - energy:.1f} kcal/mol "
          f"better")
    print(f"so poses within ~{offset:.0f} Å of each other are not separable by "
          f"this score, and differences of ~{abs(reference - energy):.0f} "
          f"kcal/mol at that range are noise, not ranking")
    return 0


if __name__ == "__main__":
    sys.exit(main())
