"""Calibrate the CDR3alpha/CDR3beta interface comparison against solved complexes.

The Affinity tab reports how much of the peptide each TCR chain touches, using
a complex whose pose is copied from a template rather than docked. The question
this script answers is what that measurement is worth: how much of a solved
complex's own interface survives being rebuilt on a *different* template.

Method. Each of the project's templates is used as a query in turn. Its TCR
coordinates are lifted out and handed to `build_complex` as though they had
been predicted, and the complex is rebuilt on every other template that shares
the query's MHC groove and peptide length. The rebuilt interface is then
compared with the one measured on the query's own crystal structure.

This isolates the cost of the borrowed pose. The "predicted" TCR here is the
native receptor, so its loop conformations are exactly right and the only thing
that changed is the docking geometry. A real run also carries TCRBuilder2's
error in the loops, so these figures are the optimistic end.

    python scripts/validate_interface_analysis.py
"""
import argparse
import copy
import io
import os
import sys

from Bio.PDB import PDBIO, PDBParser
from Bio.PDB.Model import Model

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.complex_builder as cb                                # noqa: E402
from src.interface_analysis import (                            # noqa: E402
    analyse_tcr_peptide_interface, contact_pairs, key_interactions)

PARSER = PDBParser(QUIET=True)

# How many of the ranked residue-residue interactions are compared. The app
# draws ten and tabulates ten; five is the head of that list, which is what a
# reader actually reads off it.
TOP_N = 5


def _stripped(chain, new_id):
    chain = copy.deepcopy(chain)
    chain.detach_parent()
    for residue in list(chain):
        if residue.id[0] != " ":
            chain.detach_child(residue.id)
    chain.id = new_id
    return chain


def native_model(pdb_id):
    """The solved complex, reduced to chains A, B and P."""
    model = next(iter(PARSER.get_structure(pdb_id, cb.fetch_template(pdb_id))))
    parts = cb._detect_chains(model)
    native = Model(0)
    for source, new_id in ((parts["tcr"][0], "A"), (parts["tcr"][1], "B"),
                           (parts["peptide"], "P")):
        native.add(_stripped(source, new_id))
    return native


def native_interface(pdb_id):
    """The interface measured on the solved complex itself."""
    return analyse_tcr_peptide_interface(native_model(pdb_id))


def top_interactions(model, limit=TOP_N):
    """
    The leading residue-residue interactions, as comparable identities.

    A TCR residue is named by its own number, which the query's coordinates
    carry into the rebuilt complex unchanged, and a peptide residue by its
    position along the chain, since templates do not agree on how a peptide is
    numbered. So the same physical pair has the same identity in the crystal
    structure and in the rebuild, and set overlap means what it looks like.
    """
    return {(i["chain"], i["residue"], i["partner_position"])
            for i in key_interactions(contact_pairs(model), limit=limit)}


def tcr_only_pdb(pdb_id):
    """The template's TCR chains alone, as a stand-in for a prediction."""
    structure = PARSER.get_structure(pdb_id, cb.fetch_template(pdb_id))
    model = next(iter(structure))
    alpha, beta = cb._detect_chains(model)["tcr"]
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


def rebuild_on(template, query):
    """Build `query`'s complex using only `template`, and measure it."""
    original = cb.TEMPLATES
    cb.TEMPLATES = (template,)
    try:
        result = cb.build_complex(tcr_only_pdb(query.pdb_id), query.allele,
                                  query.peptide)
    finally:
        cb.TEMPLATES = original
    return result


def _leader(interface, key):
    a = interface["chains"]["alpha"][key] or 0
    b = interface["chains"]["beta"][key] or 0
    return None if a == b else ("alpha" if a > b else "beta")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()

    header = (f"{'query':6s} {'pose from':10s} {'id%':>4s} "
              f"{'area a':>7s} {'area b':>7s} {'cts a':>6s} {'cts b':>6s}  "
              f"{'leads':26s} {'top' + str(TOP_N):>5s}")
    print(header)
    print("-" * len(header))

    area_hits = contact_hits = trials = 0
    native_split = 0
    top_recovered = 0
    for query in cb.TEMPLATES:
        native_complex = native_model(query.pdb_id)
        native = analyse_tcr_peptide_interface(native_complex)
        native_top = top_interactions(native_complex)
        n_area, n_contacts = _leader(native, "buried_peptide_area"), \
            _leader(native, "atom_contacts")
        native_split += n_area != n_contacts
        na, nb = native["chains"]["alpha"], native["chains"]["beta"]
        print(f"{query.pdb_id:6s} {'(crystal)':10s} {'':>4s} "
              f"{na['buried_peptide_area']:7.0f} {nb['buried_peptide_area']:7.0f} "
              f"{na['atom_contacts']:6d} {nb['atom_contacts']:6d}  "
              f"area:{n_area or '-':5s} cts:{n_contacts or '-':5s}")

        others = [t for t in cb.TEMPLATES
                  if t.pdb_id != query.pdb_id
                  and cb._groove(t.allele) == cb._groove(query.allele)
                  and t.peptide_length == query.peptide_length]
        for template in others:
            try:
                result = rebuild_on(template, query)
            except cb.ComplexBuildError as e:
                print(f"{'':6s} {template.pdb_id:10s} failed: {e}")
                continue
            interface = result["interface"]
            rebuilt = next(iter(PARSER.get_structure(
                "rebuilt", io.StringIO(result["pdb_content"]))))
            recovered = len(native_top & top_interactions(rebuilt))
            top_recovered += recovered
            a, b = interface["chains"]["alpha"], interface["chains"]["beta"]
            r_area = _leader(interface, "buried_peptide_area")
            r_contacts = _leader(interface, "atom_contacts")
            trials += 1
            area_hits += r_area == n_area
            contact_hits += r_contacts == n_contacts
            print(f"{'':6s} {template.pdb_id:10s} "
                  f"{result['template_tcr_identity']:4.0f} "
                  f"{a['buried_peptide_area']:7.0f} {b['buried_peptide_area']:7.0f} "
                  f"{a['atom_contacts']:6d} {b['atom_contacts']:6d}  "
                  f"area:{r_area or '-':5s}{'' if r_area == n_area else '<-'} "
                  f"cts:{r_contacts or '-':5s}{'' if r_contacts == n_contacts else '<-'}"
                  f" {recovered:d}/{len(native_top):d}")

    print()
    print(f"solved complexes where buried area and contact count disagree with "
          f"each other: {native_split}/{len(cb.TEMPLATES)}")
    if trials:
        print(f"rebuilt on an unrelated template, the leading chain is "
              f"recovered by buried area {area_hits}/{trials} and by contact "
              f"count {contact_hits}/{trials}")
        print(f"of the crystal structure's top {TOP_N} residue-residue "
              f"interactions, a rebuild recovers "
              f"{top_recovered / trials:.1f} on average "
              f"({100.0 * top_recovered / (TOP_N * trials):.0f}%)")


if __name__ == "__main__":
    main()
