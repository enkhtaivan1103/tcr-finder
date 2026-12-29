"""Measure how CDR3-alpha and CDR3-beta engage the peptide in a built complex.

`complex_builder` produces a model in which the two TCR chains are predicted
from the entered sequence and the pMHC is carried over from a solved template.
This module reads the geometry of that model and reports, loop by loop, how
much of the peptide each chain actually touches — so "which chain reads this
peptide, and where" can be answered with a number instead of by eye.

What is measured, and what is deliberately not
---------------------------------------------
Everything here is **geometry**: heavy-atom contacts, buried surface area, and
distances. Nothing is an energy and nothing is a force.

Reporting an interaction energy would be the natural thing to ask for and is
the one thing this model cannot support. The two halves of the complex are
placed rigidly from a template and never minimised together, so the interface
carries atom pairs closer than van der Waals contact. A Lennard-Jones term
evaluated on that geometry is dominated by those overlaps: it would swing by
hundreds of kcal/mol on clashes that are an artefact of the placement, and the
number would rank receptors by how badly the rigid superposition happened to
collide rather than by how well they bind. Contact counts degrade gracefully
where an energy does not — a clashing pair is still a contact — which is why
the output stops at counts and areas.

The comparison is also *within one model*, not across models. CDR3beta touching
more of the peptide than CDR3alpha is a statement about this complex. It is not
evidence that the receptor binds, because the pose came from a complex that was
bound; see `complex_builder` for what that does and does not license.

Regions
-------
Loops are located by IMGT residue number, which is what TCRBuilder2 writes and
`complex_builder` copies through untouched. The numbering is verified against
the scheme's own conserved anchors (C23, W41, C104, F118) before any loop is
reported: chains numbered some other way would silently put the label "CDR3" on
a stretch of framework. When the anchors are absent the per-chain totals are
still returned, since those need no numbering at all, and the per-loop
breakdown is reported as unavailable.
"""
from Bio.PDB import NeighborSearch
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.Residue import Residue
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.Structure import Structure

CHAIN_TCR_ALPHA = "A"
CHAIN_TCR_BETA = "B"
CHAIN_PEPTIDE = "P"

# A heavy-atom pair within this distance is in contact. 4.5 A is the usual
# cutoff for a van der Waals contact between non-hydrogen atoms.
CONTACT_CUTOFF = 4.5
# Donor/acceptor heavy atoms this close are compatible with a hydrogen bond.
# The models carry no usable hydrogen positions at the interface and are not
# minimised, so no angular criterion is applied and these stay "potential".
HBOND_CUTOFF = 3.5
# Oppositely charged side-chain groups within this distance form a salt bridge.
SALT_BRIDGE_CUTOFF = 4.0

# What one salt bridge and one hydrogen-bond-compatible atom pair are worth,
# in atom contacts, when `key_interactions` ranks one residue pair against
# another. These are a stated convention rather than a fit to anything: they
# encode that a charged or polar contact is individually removable by mutation
# while van der Waals packing acts in bulk, which is the usual reason one
# contact matters more than another. Every term of the score is returned
# beside it so the ranking can be redone by any other rule.
SALT_BRIDGE_WEIGHT = 4.0
HBOND_WEIGHT = 2.0

# IMGT residue spans, inclusive. CDR3 is 105-117: the conserved C104 and F/W118
# that close the loop are framework, so the span is one residue shorter at each
# end than the CDR3 string a user types.
IMGT_REGIONS = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}
# Positions that must carry these residues for a chain to be IMGT-numbered.
IMGT_ANCHORS = {23: "C", 41: "W", 104: "C", 118: ("F", "W")}

_ANIONIC = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
_CATIONIC = {"ARG": ("NE", "NH1", "NH2"), "LYS": ("NZ",),
             "HIS": ("ND1", "NE2")}
_BACKBONE = {"N", "CA", "C", "O", "OXT"}

# Interaction kinds from `_classify`, mapped to the tally key each increments.
_KIND_KEYS = {"polar": "polar_contacts",
              "hydrophobic": "hydrophobic_contacts",
              "salt_bridge": "salt_bridges"}


class InterfaceAnalysisError(RuntimeError):
    """Raised when an interface cannot be measured."""


def _heavy_atoms(entity):
    return [a for a in entity.get_atoms() if a.element != "H"]


def _standard_residues(chain):
    return [r for r in chain if r.id[0] == " "]


def _region_of(residue):
    """The IMGT region a residue belongs to: a CDR name, or 'framework'."""
    number = residue.id[1]
    for name, (start, end) in IMGT_REGIONS.items():
        if start <= number <= end:
            return name
    return "framework"


def is_imgt_numbered(chain):
    """
    Whether a chain carries IMGT numbering, judged by the scheme's anchors.

    IMGT fixes the two cysteines of the domain disulphide at 23 and 104, the
    tryptophan after CDR1 at 41, and the J-segment F/W at 118. A chain numbered
    sequentially or by author convention will fail this, which is the point:
    the loop spans are only meaningful under IMGT, and mislabelled loops would
    otherwise look like a result.
    """
    residues = {r.id[1]: protein_letters_3to1.get(r.get_resname(), "X")
                for r in _standard_residues(chain)}
    for position, expected in IMGT_ANCHORS.items():
        found = residues.get(position)
        if found is None or found not in expected:
            return False
    return True


def _is_polar(atom):
    return atom.element in ("N", "O")


def _charged_atoms(residue):
    """(anionic, cationic) side-chain atom ids of a residue."""
    name = residue.get_resname()
    return _ANIONIC.get(name, ()), _CATIONIC.get(name, ())


def _classify(tcr_atom, peptide_atom, distance):
    """Which interaction categories a contacting atom pair falls into."""
    kinds = []
    if _is_polar(tcr_atom) and _is_polar(peptide_atom) and distance <= HBOND_CUTOFF:
        kinds.append("polar")
    if (tcr_atom.element == "C" and peptide_atom.element == "C"
            and tcr_atom.get_id() not in _BACKBONE
            and peptide_atom.get_id() not in _BACKBONE):
        kinds.append("hydrophobic")
    if distance <= SALT_BRIDGE_CUTOFF:
        t_anion, t_cation = _charged_atoms(tcr_atom.get_parent())
        p_anion, p_cation = _charged_atoms(peptide_atom.get_parent())
        t_id, p_id = tcr_atom.get_id(), peptide_atom.get_id()
        if ((t_id in t_anion and p_id in p_cation)
                or (t_id in t_cation and p_id in p_anion)):
            kinds.append("salt_bridge")
    return kinds


def _blank_tally():
    return {"atom_contacts": 0, "residue_contacts": 0, "polar_contacts": 0,
            "hydrophobic_contacts": 0, "salt_bridges": 0,
            "min_distance": None, "residues": []}


def _finish(tally, contacting_residues):
    tally["residues"] = sorted(contacting_residues)
    tally["residue_contacts"] = len(contacting_residues)
    if tally["min_distance"] is not None:
        tally["min_distance"] = round(float(tally["min_distance"]), 2)
    return tally


def _peptide_side_chains_present(peptide_chain):
    """
    Whether the peptide has side chains at all.

    A peptide threaded onto a template backbone keeps only N, CA, C, O and CB,
    so every contact it can make is a backbone contact and the comparison
    between the two chains is measured on a fraction of the real surface. Glycine
    and alanine are excluded from the test because neither has anything beyond
    CB to begin with.
    """
    for residue in _standard_residues(peptide_chain):
        if residue.get_resname() in ("GLY", "ALA"):
            continue
        if any(a.get_id() not in _BACKBONE | {"CB"} for a in residue):
            return True
    return False


def _isolated(chains):
    """
    A Structure holding heavy-atom copies of the given chains.

    Atoms are rebuilt rather than deep-copied. Bio.PDB entities hold a
    back-reference to their parent, so `deepcopy` on a residue that is still
    attached drags in the entire structure it came from — copying one chain
    that way costs tens of seconds per call, and this runs four times per
    analysis.
    """
    structure = Structure("part")
    model = Model(0)
    structure.add(model)
    for chain in chains:
        new_chain = Chain(chain.id)
        model.add(new_chain)
        for residue in _standard_residues(chain):
            new_residue = Residue(residue.id, residue.get_resname(),
                                  residue.get_segid())
            for atom in residue:
                if atom.element == "H":
                    continue
                new_residue.add(Atom(
                    atom.get_id(), atom.coord, atom.get_bfactor(),
                    atom.get_occupancy(), atom.get_altloc(),
                    atom.get_fullname(), atom.serial_number,
                    element=atom.element))
            new_chain.add(new_residue)
    return structure


def _peptide_sasa_by_residue(chains, peptide_id=CHAIN_PEPTIDE):
    """
    Accessible area of each peptide residue in the company of `chains`.

    Computed at atom level and summed here rather than asking ShrakeRupley to
    aggregate per residue. Its residue-level roll-up indexes atoms by
    `full_id`, which Bio.PDB caches when an atom is created and never refreshes
    when the atom is added to a chain; atoms built for this scratch structure
    therefore share ids, collide in that index and yield a silently low area.

    Keyed by position along the chain rather than by residue number, matching
    `contact_pairs` and `analyse_tcr_peptide_interface`: a template's peptide
    is not always numbered from 1, and insertion codes would let two residues
    share a number.
    """
    structure = _isolated(chains)
    ShrakeRupley().compute(structure, level="A")
    return {index + 1: sum(a.sasa for a in residue)
            for index, residue in enumerate(structure[0][peptide_id])}


def _peptide_sasa(chains, peptide_id=CHAIN_PEPTIDE):
    """Total solvent-accessible area of the peptide, in the company of `chains`."""
    return sum(_peptide_sasa_by_residue(chains, peptide_id).values())


def _burial(model):
    """
    (per-chain buried areas, buried area per peptide position).

    Both come out of the same SASA runs because they are one measurement at two
    resolutions, and ShrakeRupley is the expensive step of the analysis —
    computing the breakdown separately would run it a second time over the same
    coordinates.
    """
    present = [c.id for c in model]
    if CHAIN_PEPTIDE not in present:
        return {}, {}
    peptide = model[CHAIN_PEPTIDE]
    free_by_residue = _peptide_sasa_by_residue([peptide])
    free = sum(free_by_residue.values())
    areas = {"peptide_free_area": round(float(free), 1)}
    for chain_id, key in ((CHAIN_TCR_ALPHA, "alpha"), (CHAIN_TCR_BETA, "beta")):
        if chain_id not in present:
            continue
        bound = _peptide_sasa([peptide, model[chain_id]])
        areas[key] = round(float(free - bound), 1)
    both = [model[c] for c in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA) if c in present]
    per_position = {}
    if both:
        bound_by_residue = _peptide_sasa_by_residue([peptide] + both)
        areas["total"] = round(float(free - sum(bound_by_residue.values())), 1)
        per_position = {position: round(float(area - bound_by_residue[position]), 1)
                        for position, area in free_by_residue.items()}
    return areas, per_position


def peptide_residue_burial(model):
    """
    Peptide surface buried by the intact receptor, position by position.

    The complement of `analyse_tcr_peptide_interface`'s contact footprint: the
    footprint says how many atom pairs each peptide residue is involved in,
    this says how much of that residue the receptor covers. They disagree
    usefully — a residue that lies flat under a loop makes few close approaches
    and loses a lot of area, and one poking into a gap between the loops does
    the reverse.

    Buried by both chains together, not split between them, because the split
    is not additive: where the loops of both chains sit over one peptide
    residue each shields area the other would otherwise have shielded.
    """
    return _burial(model)[1]


def buried_peptide_area(model):
    """
    Peptide surface buried by each TCR chain, in square angstroms.

    Measured per chain by the drop in the peptide's own accessible area when
    that chain is present. The two are *not* additive: where the loops of both
    chains sit over the same peptide residue each one shields area the other
    would otherwise have shielded, so alpha + beta exceeds the area buried by
    the intact receptor. Both are reported, and the total is the one to quote.
    """
    return _burial(model)[0]


def _leader(chains, key):
    """
    Which chain is ahead on one measure, or None if neither is or they tie.

    Buried area and contact count are separate opinions about the same
    interface and they do not always agree — on the project's own template set
    they disagree for 4 of 18 solved complexes. Each is resolved on its own
    here, and `analyse_tcr_peptide_interface` reports a single dominant chain
    only when both point the same way.
    """
    scored = [(name, tally.get(key)) for name, tally in chains.items()]
    scored = [(name, value) for name, value in scored if value]
    if len(scored) < 2:
        return scored[0][0] if scored else None
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[0][0] if scored[0][1] > scored[1][1] else None


def contact_pairs(model, partner_chains=(CHAIN_PEPTIDE,),
                  cutoff=CONTACT_CUTOFF, limit=None):
    """
    Every contacting heavy-atom pair across the interface, with its geometry.

    `analyse_tcr_peptide_interface` counts these pairs and throws them away;
    this returns them, because a count answers "how much" and only the pairs
    themselves answer "where". Each record carries both atoms' identities, the
    distance between them, the interaction kinds `_classify` assigns, the CDR
    loop the TCR atom belongs to, and both coordinates — enough to draw the
    contact in a viewer without the caller parsing the structure again.

    `partner_chains` is what the TCR is measured against. The peptide alone is
    the default because that is the question the rest of this module asks, but
    the MHC helices are where CDR1 and CDR2 do their work, and a viewer that
    can show those contacts is showing something real.

    Pairs come back **sorted by distance**, closest first, so that `limit`
    truncates to the tightest contacts rather than to an arbitrary subset. A
    truncated list is still an honest one — it says the closest N — where a
    list cut off in residue order would silently be about whichever residues
    happen to be numbered lowest.
    """
    present = {c.id: c for c in model}
    tcr_ids = [c for c in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA) if c in present]
    if not tcr_ids:
        raise InterfaceAnalysisError(
            "The model has neither TCR chain (expected A and B).")

    partners = [present[c] for c in partner_chains if c in present]
    if not partners:
        raise InterfaceAnalysisError(
            f"The model has none of the chains {', '.join(partner_chains)}, "
            f"so there is no interface to measure.")

    partner_atoms = [a for chain in partners for a in _heavy_atoms(chain)]
    if not partner_atoms:
        raise InterfaceAnalysisError("The partner chains have no atoms.")
    search = NeighborSearch(partner_atoms)

    # Peptide positions are counted from the start of the chain, matching
    # `analyse_tcr_peptide_interface`, because a template's peptide is not
    # always numbered from 1 and "position 4" has to mean the fourth residue.
    positions = {}
    for chain in partners:
        for index, residue in enumerate(_standard_residues(chain)):
            positions[(chain.id, residue.id)] = index + 1

    pairs = []
    for chain_id in tcr_ids:
        chain = present[chain_id]
        numbered = is_imgt_numbered(chain)
        for residue in _standard_residues(chain):
            region = _region_of(residue) if numbered else None
            for atom in residue:
                if atom.element == "H":
                    continue
                for near in search.search(atom.coord, cutoff):
                    partner_residue = near.get_parent()
                    partner_chain = partner_residue.get_parent()
                    distance = atom - near
                    pairs.append({
                        "chain": chain_id,
                        "residue": residue.id[1],
                        "insertion": residue.id[2].strip() or None,
                        "residue_name": residue.get_resname(),
                        "atom": atom.get_id(),
                        "region": region,
                        "partner_chain": partner_chain.id,
                        "partner_residue": partner_residue.id[1],
                        "partner_residue_name": partner_residue.get_resname(),
                        "partner_position": positions.get(
                            (partner_chain.id, partner_residue.id)),
                        "partner_atom": near.get_id(),
                        "distance": round(float(distance), 2),
                        "kinds": _classify(atom, near, distance),
                        "start": [round(float(v), 3) for v in atom.coord],
                        "end": [round(float(v), 3) for v in near.coord],
                    })

    pairs.sort(key=lambda p: p["distance"])
    return pairs[:limit] if limit else pairs


def contacting_residues(pairs):
    """
    The residues involved in a set of contact pairs, grouped by chain.

    Both sides are returned: which TCR residues reach across, and which
    peptide or MHC residues are reached. A viewer needs the second half as
    much as the first — a loop highlighted alone does not show what it is
    touching.
    """
    residues = {}
    for pair in pairs:
        residues.setdefault(pair["chain"], set()).add(pair["residue"])
        residues.setdefault(pair["partner_chain"], set()).add(
            pair["partner_residue"])
    return {chain: sorted(numbers) for chain, numbers in residues.items()}


def key_interactions(pairs, burial=None, limit=None):
    """
    The residue-residue interactions carrying an interface, strongest first.

    `contact_pairs` returns atom pairs, which is the right unit to draw and the
    wrong one to read. One arginine-glutamate salt bridge appears there as half
    a dozen separate rows, and a list sorted by distance is led by whichever
    atom happens to be closest regardless of what its residue is doing. This
    groups the pairs by the two residues involved, so "what is holding this
    interface together" is answered by a dozen rows rather than four hundred.

    Ranking. Each interaction scores its atom contacts, with a salt bridge
    worth `SALT_BRIDGE_WEIGHT` of them and a hydrogen-bond-compatible atom pair
    worth `HBOND_WEIGHT` — a convention, documented at those constants, not a
    fit to data. Every term is returned beside the score, so a reader who would
    rather rank by contact count alone can; nothing else in the module depends
    on the order.

    What the score is not. It is not an energy and not a prediction of what
    mutating the residue would do. The two halves of a built complex are placed
    rigidly from a template and never minimised together, so which side chains
    end up near each other is partly an artefact of that placement, and a
    contact that survives it is evidence about the pose rather than about
    binding. It ranks *within one model*: "this pair is the most prominent
    thing in this interface", not "this pair matters more than one in some
    other complex".

    How much it survives a borrowed pose is measured, and the answer is: much
    less than the chain-level comparison does. Rebuilding each solved complex
    on an unrelated template (`scripts/validate_interface_analysis.py`, 35-55%
    receptor identity) recovers on average 1.2 of the crystal structure's top
    five pairs, and none at all in 7 of 18 trials -- against 16/18 for which
    chain leads. The named residues are the least transferable thing this
    module reports, and callers are expected to say so.

    `burial`, from `peptide_residue_burial`, adds how much area the receptor
    covers on each peptide residue. It is reported as context and deliberately
    kept out of the score: two TCR residues over one peptide residue would each
    be credited with all of it.
    """
    grouped = {}
    for pair in pairs:
        key = (pair["chain"], pair["residue"], pair.get("insertion"),
               pair["partner_chain"], pair["partner_residue"])
        item = grouped.get(key)
        if item is None:
            item = grouped[key] = {
                "chain": pair["chain"],
                "residue": pair["residue"],
                "insertion": pair.get("insertion"),
                "residue_name": pair["residue_name"],
                "residue_code": protein_letters_3to1.get(
                    pair["residue_name"], "X"),
                "region": pair.get("region"),
                "partner_chain": pair["partner_chain"],
                "partner_residue": pair["partner_residue"],
                "partner_residue_name": pair["partner_residue_name"],
                "partner_code": protein_letters_3to1.get(
                    pair["partner_residue_name"], "X"),
                "partner_position": pair.get("partner_position"),
                "atom_contacts": 0, "polar_contacts": 0,
                "hydrophobic_contacts": 0, "salt_bridges": 0,
                "min_distance": None, "closest_atoms": None,
                "start": None, "end": None,
            }
        item["atom_contacts"] += 1
        for kind in pair.get("kinds") or ():
            item[_KIND_KEYS[kind]] += 1
        # The closest pair stands for the interaction wherever one atom pair
        # has to: it is the line a viewer draws and the distance worth quoting.
        if item["min_distance"] is None or pair["distance"] < item["min_distance"]:
            item["min_distance"] = pair["distance"]
            item["closest_atoms"] = [pair["atom"], pair["partner_atom"]]
            item["start"] = list(pair["start"])
            item["end"] = list(pair["end"])

    interactions = []
    for item in grouped.values():
        # The strongest thing present names the interaction. A salt bridge is
        # also polar and is not counted twice in the label; both counts stay in
        # the record.
        item["kind"] = ("salt bridge" if item["salt_bridges"] else
                        "hydrogen bond" if item["polar_contacts"] else
                        "hydrophobic" if item["hydrophobic_contacts"] else
                        "contact")
        item["score"] = round(
            item["atom_contacts"]
            + HBOND_WEIGHT * item["polar_contacts"]
            + SALT_BRIDGE_WEIGHT * item["salt_bridges"], 1)
        item["partner_buried_area"] = (
            (burial or {}).get(item["partner_position"])
            if item["partner_chain"] == CHAIN_PEPTIDE else None)
        item["midpoint"] = [round((a + b) / 2.0, 3)
                            for a, b in zip(item["start"], item["end"])]
        interactions.append(item)

    # Ties broken by distance, then by chain and residue, so the same model
    # always produces the same order and a truncated list is reproducible.
    interactions.sort(key=lambda i: (-i["score"], i["min_distance"],
                                     i["chain"], i["residue"]))
    return interactions[:limit] if limit else interactions


def analyse_tcr_peptide_interface(model):
    """
    Compare how the alpha and beta chains engage the peptide.

    `model` is a Bio.PDB Model with the chain IDs `complex_builder` assigns:
    A and B for the predicted TCR chains, P for the peptide. Returns per-chain
    totals, a per-CDR-loop breakdown (when the TCR chains are IMGT-numbered),
    and a per-peptide-residue split showing which chain reads which position.
    """
    present = {c.id: c for c in model}
    if CHAIN_PEPTIDE not in present:
        raise InterfaceAnalysisError(
            "The model has no peptide chain, so there is no TCR-peptide "
            "interface to measure.")
    tcr_ids = [c for c in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA) if c in present]
    if not tcr_ids:
        raise InterfaceAnalysisError(
            "The model has neither TCR chain (expected A and B).")

    peptide = present[CHAIN_PEPTIDE]
    peptide_residues = _standard_residues(peptide)
    peptide_atoms = _heavy_atoms(peptide)
    if not peptide_atoms:
        raise InterfaceAnalysisError("The peptide chain has no atoms.")
    search = NeighborSearch(peptide_atoms)

    numbering_ok = all(is_imgt_numbered(present[c]) for c in tcr_ids)

    chains, loops = {}, {}
    # Kept in chain order and indexed by the residue's own id, so "position 4"
    # always means the fourth residue of the peptide. Keying on the residue
    # number instead would reorder the footprint for any template whose peptide
    # is not numbered from 1 upwards.
    areas, burial = _burial(model)
    per_peptide = [{"position": i + 1,
                    "residue": protein_letters_3to1.get(r.get_resname(), "X"),
                    "alpha": 0, "beta": 0,
                    "buried_area": burial.get(i + 1)}
                   for i, r in enumerate(peptide_residues)]
    slot_of = {r.id: per_peptide[i] for i, r in enumerate(peptide_residues)}
    chain_names = {CHAIN_TCR_ALPHA: "alpha", CHAIN_TCR_BETA: "beta"}

    for chain_id in tcr_ids:
        name = chain_names[chain_id]
        chain_tally = _blank_tally()
        chain_residues = set()
        loop_tallies, loop_residues = {}, {}

        for residue in _standard_residues(present[chain_id]):
            region = _region_of(residue) if numbering_ok else None
            label = f"{region}_{name}" if region else None
            if label and label not in loop_tallies:
                loop_tallies[label] = _blank_tally()
                loop_residues[label] = set()

            for atom in residue:
                if atom.element == "H":
                    continue
                for near in search.search(atom.coord, CONTACT_CUTOFF):
                    distance = atom - near
                    kinds = _classify(atom, near, distance)
                    targets = [chain_tally]
                    if label:
                        targets.append(loop_tallies[label])
                    for tally in targets:
                        tally["atom_contacts"] += 1
                        for kind in kinds:
                            tally[_KIND_KEYS[kind]] += 1
                        if (tally["min_distance"] is None
                                or distance < tally["min_distance"]):
                            tally["min_distance"] = distance
                    chain_residues.add(residue.id[1])
                    if label:
                        loop_residues[label].add(residue.id[1])
                    slot = slot_of.get(near.get_parent().id)
                    if slot is not None:
                        slot[name] += 1

        chains[name] = _finish(chain_tally, chain_residues)
        for label, tally in loop_tallies.items():
            if tally["atom_contacts"]:
                loops[label] = _finish(tally, loop_residues[label])

    for name in chains:
        chains[name]["buried_peptide_area"] = areas.get(name)

    total_contacts = sum(c["atom_contacts"] for c in chains.values())
    for name, tally in chains.items():
        tally["contact_share"] = (round(100.0 * tally["atom_contacts"]
                                        / total_contacts, 1)
                                  if total_contacts else None)

    by_area = _leader(chains, "buried_peptide_area")
    by_contacts = _leader(chains, "atom_contacts")
    agree = by_area is not None and by_area == by_contacts

    return {
        "chains": chains,
        "loops": loops,
        "per_peptide_residue": per_peptide,
        "peptide_sequence": "".join(
            protein_letters_3to1.get(r.get_resname(), "X")
            for r in peptide_residues),
        "buried_peptide_area": areas,
        "total_atom_contacts": total_contacts,
        "dominant_chain_by_area": by_area,
        "dominant_chain_by_contacts": by_contacts,
        "measures_agree": agree,
        "dominant_chain": by_area if agree else None,
        "loops_available": numbering_ok,
        "loops_unavailable_reason": (
            None if numbering_ok else
            "The TCR chains are not IMGT-numbered, so CDR loops cannot be "
            "located by residue number. Per-chain totals are unaffected."),
        "peptide_side_chains_modelled": _peptide_side_chains_present(peptide),
        "peptide_residue_burial": burial,
        "contact_cutoff": CONTACT_CUTOFF,
    }
