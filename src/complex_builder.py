"""Assemble a TCR-pMHC complex around a predicted TCR structure.

TCRBuilder2 models the receptor alone. To show the receptor together with the
peptide and MHC, this module places the predicted TCR into the docking geometry
of an experimentally solved TCR-pMHC complex: the template's TCR is superposed
onto the predicted one, and the same transform carries the template's MHC,
beta-2-microglobulin and peptide into the predicted TCR's frame.

What each part of the result actually is:

* TCR alpha/beta   - predicted from the entered sequence (TCRBuilder2).
* MHC and beta-2m  - experimental coordinates from the template structure.
* Peptide          - experimental when the template's peptide matches the
                     requested one, otherwise the requested sequence threaded
                     onto the template's peptide backbone with side chains
                     omitted rather than invented.
* Relative pose    - copied from the template.

The pose is therefore *not* a docking prediction. TCR-pMHC complexes share a
conserved diagonal binding mode, which is what makes the template placement a
reasonable depiction of the assembly, but the model looks like a bound complex
whether or not the entered TCR binds the entered peptide. Nothing here scores
binding; that is what the affinity model is for.

Templates are matched on the MHC groove itself - the 34-residue pseudo-sequence
from `hla_data` - rather than on the allele string, so any allele sharing a
template's groove is served by it. An allele with no matching groove is
rejected instead of being served a different MHC.
"""
import copy
import io
import os
from dataclasses import dataclass

import requests
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import NeighborSearch, PDBIO, PDBParser, Superimposer
from Bio.PDB.Model import Model
from Bio.Data.IUPACData import protein_letters_1to3
from Bio.PDB.Polypeptide import protein_letters_3to1
from Bio.PDB.Structure import Structure

from .hla_data import UnknownAlleleError, get_pseudo_sequence, normalize_allele
from .interface_analysis import (
    InterfaceAnalysisError,
    analyse_tcr_peptide_interface,
)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "structure_templates")
RCSB_URL = "https://files.rcsb.org/download/{}.pdb"

# Chain IDs in the assembled output.
CHAIN_TCR_ALPHA = "A"
CHAIN_TCR_BETA = "B"
CHAIN_MHC = "M"
CHAIN_B2M = "N"
CHAIN_PEPTIDE = "P"

# Motifs that identify the invariant components of a class I complex. The
# class I heavy chain begins GSHSMRYF; beta-2-microglobulin is monomorphic.
_MHC_MOTIF = "SHSMRY"
_B2M_MOTIFS = ("RHPAENGKSNFL", "IQRTPKIQVYSRHPAE")

# Backbone atoms kept when threading a different peptide onto a template
# backbone. CB is determined by the backbone, so it survives; every other
# side-chain atom would be guesswork and is dropped.
_THREADABLE_ATOMS = ("N", "CA", "C", "O", "CB")

# Only the variable domains are used to place the pMHC. They are what contacts
# the peptide and MHC, and they sit at the N-terminus of each chain. Letting the
# constant domains into the fit is actively harmful: the elbow angle between the
# V and C modules varies widely between receptors, so including them tilts the
# whole frame and can throw the MHC tens of angstroms out of position. TCR V
# domains run ~110-120 residues.
_V_DOMAIN_RESIDUES = 120


class ComplexBuildError(RuntimeError):
    """Raised when a TCR-pMHC complex cannot be assembled."""


@dataclass(frozen=True)
class Template:
    """A solved TCR-pMHC complex used purely for its geometry.

    `peptide` is the peptide *as resolved in the coordinates*, which can be
    shorter than the construct that was crystallised when terminal residues are
    disordered. Matching uses the resolved form because that is what gets
    placed into the model.
    """
    pdb_id: str
    allele: str
    peptide: str

    @property
    def peptide_length(self):
        return len(self.peptide)


# Every entry was verified against its own coordinates: the allele is the one
# whose pseudo-sequence matches the 34 groove positions extracted from the
# template's heavy chain, and the peptide is the resolved sequence.
TEMPLATES = (
    Template("1OGA", "HLA-A*02:01", "GILGFVFTL"),
    Template("2BNR", "HLA-A*02:01", "SLLMWITQC"),
    Template("5NME", "HLA-A*02:01", "SLYNTVATL"),
    Template("5D2N", "HLA-A*02:01", "NLVPMVATV"),
    Template("3QDG", "HLA-A*02:01", "ELAGIGILTV"),
    Template("3UTS", "HLA-A*02:01", "ALWGPDPAAA"),
    Template("5BRZ", "HLA-A*01:01", "EVDPIGHLY"),
    Template("5WKH", "HLA-A*11:01", "GTSGSPIINR"),
    Template("3VXM", "HLA-A*24:02", "RFPLTFGWCF"),
    Template("5XOV", "HLA-A*24:02", "RYPLTFGWCF"),
    Template("6AVF", "HLA-B*07:02", "APRGPHGGAASGL"),
    Template("1MI5", "HLA-B*08:01", "FLRGRAYGL"),
    Template("4QRP", "HLA-B*08:01", "HSKKKCDEL"),
    Template("4G8G", "HLA-B*27:05", "KRWIILGLNK"),
    Template("2NX5", "HLA-B*35:01", "EPLPQGQLTAY"),
    Template("2AK4", "HLA-B*35:08", "LPEPLPQGQLTAY"),
    Template("6MTM", "HLA-B*37:01", "FEDLRVLSF"),
    Template("3DXA", "HLA-B*44:05", "EENLLDFVRF"),
)


def _groove(allele):
    """The 34-residue pseudo-sequence identifying an allele's peptide groove."""
    return get_pseudo_sequence(allele, strict=True)


def _residues(chain):
    """Standard amino-acid residues of a chain, in order."""
    return [r for r in chain if r.id[0] == " " and "CA" in r]


def _sequence(residues):
    return "".join(protein_letters_3to1.get(r.get_resname(), "X")
                   for r in residues)


def _variable_domain(residues):
    """The N-terminal variable domain, which is the part that engages pMHC."""
    return residues[:_V_DOMAIN_RESIDUES]


def available_grooves():
    """Map each servable groove to the templates covering it.

    Alleles are grouped by groove, so the keys are pseudo-sequences rather than
    allele names.
    """
    grooves = {}
    for t in TEMPLATES:
        try:
            grooves.setdefault(_groove(t.allele), []).append(t)
        except UnknownAlleleError:            # pragma: no cover - table drift
            continue
    return grooves


def templates_for_allele(allele):
    """Templates whose MHC groove is identical to this allele's."""
    try:
        groove = _groove(allele)
    except UnknownAlleleError as e:
        raise ComplexBuildError(str(e))
    return available_grooves().get(groove, [])


def candidate_templates(allele, peptide):
    """
    Templates eligible for this allele and peptide, or an explanation of why
    none are.

    Eligibility is tiered: templates carrying the same peptide in the same
    groove give fully experimental peptide coordinates and win outright;
    otherwise any template in that groove with a peptide of the same length is
    usable by threading. A different length is refused, because stretching or
    trimming a peptide would fabricate its position in the groove.
    """
    candidates = templates_for_allele(allele)
    norm = normalize_allele(allele) or allele
    if not candidates:
        raise ComplexBuildError(
            f"No TCR-pMHC template has the same peptide groove as {norm}. "
            f"The TCR structure is still predicted; only the pMHC context is "
            f"unavailable. Templates cover: "
            f"{', '.join(sorted({t.allele for t in TEMPLATES}))}.")

    exact = [t for t in candidates if t.peptide == peptide]
    if exact:
        return exact, "experimental"

    same_length = [t for t in candidates if t.peptide_length == len(peptide)]
    if same_length:
        return same_length, "threaded_backbone"

    lengths = sorted({t.peptide_length for t in candidates})
    raise ComplexBuildError(
        f"No template for the {norm} groove carries a {len(peptide)}-residue "
        f"peptide (available lengths: {', '.join(map(str, lengths))}). "
        f"Stretching a peptide to a different length would fabricate its "
        f"position in the groove, so the pMHC context is not built.")


def _template_path(pdb_id, cache_dir=None):
    cache_dir = cache_dir or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{pdb_id.upper()}.pdb")


def fetch_template(pdb_id, cache_dir=None, timeout=30):
    """Return a local path to the template PDB, downloading it once."""
    path = _template_path(pdb_id, cache_dir)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    try:
        resp = requests.get(RCSB_URL.format(pdb_id.upper()), timeout=timeout)
    except requests.RequestException as e:
        raise ComplexBuildError(
            f"Could not download template {pdb_id} from RCSB: {e}. The pMHC "
            f"context needs network access on first use; it is cached "
            f"afterwards.")
    if resp.status_code != 200:
        raise ComplexBuildError(
            f"RCSB returned {resp.status_code} for template {pdb_id}.")

    tmp = path + ".part"
    with open(tmp, "w") as f:
        f.write(resp.text)
    os.replace(tmp, path)
    return path


def _detect_chains(model):
    """
    Identify the components of a class I complex by sequence, not chain ID.

    Template entries do not agree on chain naming, so roles are assigned from
    conserved motifs (heavy chain, beta-2m), length (peptide) and exclusion
    (the two TCR chains).
    """
    heavy = b2m = peptide = None
    tcr = []
    for chain in model:
        residues = _residues(chain)
        seq = _sequence(residues)
        if len(seq) < 4:
            continue
        if _MHC_MOTIF in seq:
            if heavy is None:
                heavy = chain
        elif any(m in seq for m in _B2M_MOTIFS):
            if b2m is None:
                b2m = chain
        elif len(seq) <= 20:
            if peptide is None:
                peptide = chain
        elif 95 <= len(seq) <= 280 and len(tcr) < 2:
            tcr.append(chain)

    missing = [name for name, part in
               (("MHC heavy chain", heavy), ("beta-2-microglobulin", b2m),
                ("peptide", peptide)) if part is None]
    if missing or len(tcr) != 2:
        if len(tcr) != 2:
            missing.append(f"two TCR chains (found {len(tcr)})")
        raise ComplexBuildError(
            "Template structure is missing " + ", ".join(missing) + ".")
    return {"mhc": heavy, "b2m": b2m, "peptide": peptide, "tcr": tcr}


def _aligner():
    aligner = PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    aligner.mode = "local"
    return aligner


def _matched_ca_pairs(pred_residues, tmpl_residues, aligner):
    """CA atom pairs for aligned positions of two chains, plus identity."""
    pred_seq = _sequence(pred_residues)
    tmpl_seq = _sequence(tmpl_residues)
    alignment = aligner.align(pred_seq, tmpl_seq)[0]
    pairs = []
    identical = 0
    for (p_start, p_end), (t_start, t_end) in zip(*alignment.aligned):
        for offset in range(p_end - p_start):
            pairs.append((pred_residues[p_start + offset]["CA"],
                          tmpl_residues[t_start + offset]["CA"]))
            identical += pred_seq[p_start + offset] == tmpl_seq[t_start + offset]
    return pairs, alignment.score, identical


def _assign_tcr_chains(pred_alpha, pred_beta, tmpl_chains, aligner):
    """
    Work out which template chain is alpha and which is beta.

    Decided by alignment score against the predicted chains rather than by
    chain ID, which varies between entries.
    """
    first, second = tmpl_chains
    pred_a = _variable_domain(_residues(pred_alpha))
    pred_b = _variable_domain(_residues(pred_beta))
    res_first = _variable_domain(_residues(first))
    res_second = _variable_domain(_residues(second))

    straight = (_matched_ca_pairs(pred_a, res_first, aligner),
                _matched_ca_pairs(pred_b, res_second, aligner))
    swapped = (_matched_ca_pairs(pred_a, res_second, aligner),
               _matched_ca_pairs(pred_b, res_first, aligner))

    best, order = ((straight, (first, second))
                   if sum(s for _, s, _ in straight) >= sum(s for _, s, _ in swapped)
                   else (swapped, (second, first)))
    pairs = best[0][0] + best[1][0]
    identical = best[0][2] + best[1][2]
    identity = 100.0 * identical / len(pairs) if pairs else 0.0
    return pairs, order, identity


def _thread_peptide(peptide_chain, target_peptide):
    """
    Put the requested peptide onto the template peptide's backbone.

    Side chains are removed rather than modelled: their conformation is not
    something this placement can determine. CB is kept because it follows from
    the backbone.
    """
    residues = _residues(peptide_chain)
    for residue, aa in zip(residues, target_peptide):
        for atom in list(residue):
            keep = atom.get_id() in _THREADABLE_ATOMS
            if aa == "G" and atom.get_id() == "CB":
                keep = False
            if not keep:
                residue.detach_child(atom.get_id())
        residue.resname = protein_letters_1to3[aa].upper()


def _strip_to_standard(chain):
    for residue in list(chain):
        if residue.id[0] != " ":
            chain.detach_child(residue.id)


def _contact_metrics(model):
    """Closest approach and hard clashes between the TCR and the pMHC."""
    tcr_atoms, pmhc_atoms, peptide_atoms = [], [], []
    for chain in model:
        atoms = [a for a in chain.get_atoms() if a.element != "H"]
        if chain.id in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA):
            tcr_atoms.extend(atoms)
        else:
            pmhc_atoms.extend(atoms)
            if chain.id == CHAIN_PEPTIDE:
                peptide_atoms.extend(atoms)

    if not tcr_atoms or not pmhc_atoms:
        return {}

    search = NeighborSearch(pmhc_atoms)
    clashes = 0
    closest_pmhc = float("inf")
    for atom in tcr_atoms:
        for near in search.search(atom.coord, 4.0):
            distance = atom - near
            closest_pmhc = min(closest_pmhc, distance)
            if distance < 2.0:
                clashes += 1

    closest_peptide = float("inf")
    if peptide_atoms:
        peptide_search = NeighborSearch(peptide_atoms)
        for atom in tcr_atoms:
            for near in peptide_search.search(atom.coord, 8.0):
                closest_peptide = min(closest_peptide, atom - near)

    # Distances come back as numpy floats, which are not JSON serialisable.
    return {
        "min_tcr_pmhc_distance": (
            round(float(closest_pmhc), 2) if closest_pmhc < float("inf") else None),
        "min_tcr_peptide_distance": (
            round(float(closest_peptide), 2)
            if closest_peptide < float("inf") else None),
        "steric_clashes": int(clashes),
    }


def build_complex(predicted_pdb, hla_allele, peptide, cache_dir=None):
    """
    Place a predicted TCR structure into a template TCR-pMHC complex.

    `predicted_pdb` is the PDB text from `TCRStructurePredictor`, with the
    alpha chain as A and the beta chain as B. Returns the assembled complex
    plus the provenance of every component, so the caller can say what is
    predicted, what is experimental and what is neither.
    """
    peptide = str(peptide or "").strip().upper()
    if not peptide or set(peptide) - set("ACDEFGHIKLMNPQRSTVWY"):
        raise ComplexBuildError(
            f"'{peptide}' is not a valid peptide sequence.")

    candidates, peptide_source = candidate_templates(hla_allele, peptide)

    parser = PDBParser(QUIET=True)
    try:
        pred_model = next(iter(parser.get_structure(
            "predicted", io.StringIO(predicted_pdb))))
    except Exception as e:
        raise ComplexBuildError(f"Could not parse the predicted TCR: {e}")

    for chain_id in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA):
        if chain_id not in [c.id for c in pred_model]:
            raise ComplexBuildError(
                f"The predicted TCR has no chain '{chain_id}'; expected the "
                f"alpha chain as A and the beta chain as B.")

    # The docking angle varies from receptor to receptor, so among equally
    # eligible templates the one whose own TCR is closest to this one gives the
    # most representative pose. The identity is reported, because it is the
    # honest indicator of how much the pose can be trusted.
    aligner = _aligner()
    best = None
    failures = []
    for template in candidates:
        try:
            path = fetch_template(template.pdb_id, cache_dir)
            tmpl_model = next(iter(parser.get_structure(template.pdb_id, path)))
            parts = _detect_chains(tmpl_model)
            observed = _sequence(_residues(parts["peptide"]))
            if observed != template.peptide:
                raise ComplexBuildError(
                    f"resolves peptide '{observed}', expected "
                    f"'{template.peptide}'")
            matched, _, identity = _assign_tcr_chains(
                pred_model[CHAIN_TCR_ALPHA], pred_model[CHAIN_TCR_BETA],
                parts["tcr"], aligner)
            if len(matched) < 50:
                raise ComplexBuildError(
                    f"only {len(matched)} residues aligned to the predicted TCR")
        except ComplexBuildError as e:
            failures.append(f"{template.pdb_id}: {e}")
            continue
        if best is None or identity > best[0]:
            best = (identity, template, tmpl_model, parts, matched)

    if best is None:
        raise ComplexBuildError(
            "No usable template could be prepared. " + " ".join(failures))

    tcr_identity, template, tmpl_model, parts, matched = best

    # Superpose the template's TCR onto the predicted one, then move the whole
    # template by that transform so its pMHC lands in the predicted TCR's frame.
    superimposer = Superimposer()
    superimposer.set_atoms([p for p, _ in matched], [t for _, t in matched])
    superimposer.apply(list(tmpl_model.get_atoms()))

    complex_model = Model(0)
    for chain_id in (CHAIN_TCR_ALPHA, CHAIN_TCR_BETA):
        chain = copy.deepcopy(pred_model[chain_id])
        chain.detach_parent()
        complex_model.add(chain)

    for source, new_id in ((parts["mhc"], CHAIN_MHC),
                           (parts["b2m"], CHAIN_B2M),
                           (parts["peptide"], CHAIN_PEPTIDE)):
        chain = copy.deepcopy(source)
        chain.detach_parent()
        _strip_to_standard(chain)
        if new_id == CHAIN_PEPTIDE and peptide_source == "threaded_backbone":
            _thread_peptide(chain, peptide)
        chain.id = new_id
        complex_model.add(chain)

    structure = Structure("tcr_pmhc")
    structure.add(complex_model)

    handle = io.StringIO()
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(handle)
    pdb_text = handle.getvalue()

    metrics = _contact_metrics(complex_model)
    n_atoms = sum(1 for line in pdb_text.splitlines() if line.startswith("ATOM"))

    # The chain-by-chain reading of the peptide. It describes this model's
    # geometry, so it inherits the pose's provenance: a failure to measure it
    # must not discard an otherwise valid complex.
    try:
        interface = analyse_tcr_peptide_interface(complex_model)
    except InterfaceAnalysisError as e:
        interface = {"error": str(e)}

    return {
        "pdb_content": pdb_text,
        "n_atoms": n_atoms,
        "template_pdb_id": template.pdb_id,
        "template_allele": template.allele,
        "template_peptide": template.peptide,
        "requested_allele": normalize_allele(hla_allele) or hla_allele,
        "requested_peptide": peptide,
        "peptide_source": peptide_source,
        "interface": interface,
        "superposition_rmsd": round(float(superimposer.rms), 2),
        "superposed_residues": len(matched),
        "template_tcr_identity": round(tcr_identity, 1),
        "chains": {
            "tcr_alpha": CHAIN_TCR_ALPHA,
            "tcr_beta": CHAIN_TCR_BETA,
            "mhc": CHAIN_MHC,
            "b2m": CHAIN_B2M,
            "peptide": CHAIN_PEPTIDE,
        },
        "provenance": {
            "tcr": "predicted from the entered sequence (TCRBuilder2)",
            "mhc": f"experimental coordinates from PDB {template.pdb_id}",
            "peptide": (
                f"experimental coordinates from PDB {template.pdb_id}"
                if peptide_source == "experimental" else
                f"requested sequence threaded onto the {template.pdb_id} "
                f"peptide backbone; side chains not modelled"),
            "pose": (
                f"docking geometry copied from PDB {template.pdb_id}, whose "
                f"TCR is {tcr_identity:.0f}% identical to this one over the "
                f"variable domains. It is not a docking prediction and does "
                f"not indicate that this TCR binds this peptide"),
        },
        **metrics,
    }


if __name__ == "__main__":
    grooves = available_grooves()
    print(f"{len(TEMPLATES)} templates covering {len(grooves)} distinct grooves")
    for groove, templates in sorted(grooves.items()):
        alleles = sorted({t.allele for t in templates})
        lengths = sorted({t.peptide_length for t in templates})
        print(f"  {'/'.join(alleles):14s} peptide lengths {lengths} "
              f"({', '.join(t.pdb_id for t in templates)})")
