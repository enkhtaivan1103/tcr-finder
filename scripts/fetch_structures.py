"""Fetch solved TCR-pMHC structures and extract their receptors.

The public databases have almost nothing for the therapeutic targets this
project cares about: MAGE-A4 has one receptor in VDJdb, NY-ESO-1 has nine
paired ones. What they do have is crystal structures. Every receptor below was
solved bound to its peptide-MHC, which makes each one three things at once:

  * a sequence, for the library;
  * a scaffold, so the structure tab can work from experimental coordinates
    instead of a predicted domain superposed onto a borrowed template;
  * a benchmark, because several are engineered high-affinity variants of a
    receptor whose wild-type is also here. A pipeline that claims to propose
    better binders should first recover the ones that are already known.

Two files are written. `data/airr_library.csv` follows the library schema and
is read by the `airr` source in src/library_sources.py.
`data/benchmark_receptors.csv` carries the same receptors plus where each one
came from — organisation, programme, publication, PDB entry — because
`load_source` reindexes onto LIBRARY_COLUMNS and would drop those columns.
A receptor whose provenance is a company's clinical programme should not
become an anonymous row in a training set.

Usage:
    python scripts/fetch_structures.py
    python scripts/fetch_structures.py --only 3QDJ,6TRO --force
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

RCSB_ENTRY = "https://data.rcsb.org/rest/v1/core/entry/{pdb}"
RCSB_ENTITY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{n}"
RCSB_FILE = "https://files.rcsb.org/download/{pdb}.cif"
RCSB_PAGE = "https://www.rcsb.org/structure/{pdb}"

# A peptide sits in the groove; anything this short is the antigen, not a
# domain. MHC class I peptides run 8-15, and the longest here is 13.
MAX_PEPTIDE_LEN = 20

# CDR3 by the library's convention: the conserved C104 through the J-side
# F/W118 inclusive, which is what VDJdb records and what the featurizer's
# split-padding assumes at either end.
IMGT_CDR3_FIRST, IMGT_CDR3_LAST = 104, 118

# Fallback when ANARCI is unavailable: the loop between the second conserved
# cysteine and the J-segment's FGxG motif. Kept non-greedy and bounded, and
# the last match wins — an earlier cysteine in framework 1 does not sit 4-30
# residues from an FGxG, but the constraint is cheap insurance.
CDR3_FALLBACK = re.compile(r"C[A-Z]{4,30}?[FW]G[A-Z]G")


# --- What to fetch --------------------------------------------------------
#
# `organisation` and `programme` are curated by hand: the PDB records authors
# and a citation, not which company ran the trial. They are the fields to
# check against the citation before quoting them anywhere. Everything else in
# the output is read from the entry.

MANIFEST = (
    # --- MART-1 / Melan-A, HLA-A*02:01 -----------------------------------
    # The only TAA in the local library with a genuine polyclonal repertoire
    # (1,596 distinct beta chains, dominant-family fraction 0.035), and the
    # only one whose engineered variants were solved alongside their parent.
    dict(pdb="3QDJ", tcr="DMF5", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="NCI Surgery Branch (TIL-derived clone)",
         programme="First-generation MART-1 TCR gene therapy"),
    dict(pdb="3QDG", tcr="DMF5", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="NCI Surgery Branch (TIL-derived clone)",
         programme="First-generation MART-1 TCR gene therapy"),
    dict(pdb="3QEQ", tcr="DMF4", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="NCI Surgery Branch (TIL-derived clone)",
         programme="First-generation MART-1 TCR gene therapy"),
    dict(pdb="3QDM", tcr="DMF4", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="NCI Surgery Branch (TIL-derived clone)",
         programme="First-generation MART-1 TCR gene therapy"),
    dict(pdb="4L3E", tcr="DMF5 alpha-D26Y/beta-L98W", antigen="MART-1",
         variant="affinity-enhanced", hla="HLA-A*02:01",
         organisation="Baker lab, University of Notre Dame",
         programme="Computationally designed high-affinity DMF5 variant"),
    dict(pdb="6D78", tcr="DMF5 alpha-D26Y/beta-L98W", antigen="MART-1",
         variant="affinity-enhanced", hla="HLA-A*02:01",
         organisation="Baker lab, University of Notre Dame",
         programme="Computationally designed high-affinity DMF5 variant"),
    dict(pdb="6DKP", tcr="DMF5 alpha-D26Y/alpha-Y50A/beta-L98W",
         antigen="MART-1", variant="affinity-enhanced", hla="HLA-A*02:01",
         organisation="Baker lab, University of Notre Dame",
         programme="Computationally designed high-affinity DMF5 variant"),
    dict(pdb="4EUP", tcr="JKF6", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01", organisation="see citation",
         programme="Patient-derived MART-1 TCR"),
    # 6D7G (5F3) is deliberately absent. Its pMHC is a single-chain
    # peptide-beta2m-HLA trimer, and its second receptor chain is a T-cell
    # receptor *gamma* variable domain, not beta. Parsing it would put a gamma
    # chain in the beta column, which nothing downstream would catch.
    dict(pdb="5E9D", tcr="RD-1", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01", organisation="see citation",
         programme="Patient-derived MART-1 TCR"),
    dict(pdb="5NQK", tcr="199.16", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01", organisation="see citation",
         programme="Patient-derived MART-1 TCR"),
    dict(pdb="5NHT", tcr="199.54-16", antigen="MART-1", variant="wild-type",
         hla="HLA-A*02:01", organisation="see citation",
         programme="Patient-derived MART-1 TCR"),

    # --- NY-ESO-1, HLA-A*02:01 -------------------------------------------
    # 2BNQ/2BNR are 1G4 on the native 9C peptide and its 9V heteroclitic
    # analogue; 2P5E/2P5W are engineered high-affinity derivatives. Together
    # they are a maturation ladder with structures at both ends, which is
    # what the local library's 29,698 NY-ESO-1 rows cannot provide: those are
    # one confidence-0 study with nine paired receptors in total.
    dict(pdb="2BNQ", tcr="1G4", antigen="NY-ESO-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="Ludwig Institute for Cancer Research (clone origin)",
         programme="NY-ESO-1 TCR; parent of later engineered receptors"),
    dict(pdb="2BNR", tcr="1G4", antigen="NY-ESO-1", variant="wild-type",
         hla="HLA-A*02:01",
         organisation="Ludwig Institute for Cancer Research (clone origin)",
         programme="NY-ESO-1 TCR; parent of later engineered receptors"),
    dict(pdb="2P5E", tcr="1G4 high-affinity variant", antigen="NY-ESO-1",
         variant="affinity-enhanced", hla="HLA-A*02:01",
         organisation="Avidex/Immunocore lineage (see citation)",
         programme="Engineered high-affinity NY-ESO-1 TCR"),
    dict(pdb="2P5W", tcr="1G4 high-affinity variant", antigen="NY-ESO-1",
         variant="affinity-enhanced", hla="HLA-A*02:01",
         organisation="Avidex/Immunocore lineage (see citation)",
         programme="Engineered high-affinity NY-ESO-1 TCR"),

    # --- MAGE-A4, HLA-A*02:01 --------------------------------------------
    # The receptor already in the local library: its CDR3a/CDR3b match this
    # entry's chains exactly. Fetching it turns a single VDJdb row into a
    # scaffold with experimental coordinates.
    dict(pdb="6TRO", tcr="GVY01", antigen="MAGE-A4", variant="wild-type",
         hla="HLA-A*02:01", organisation="see citation",
         programme="MAGE-A4 GVYDGREHTV TCR (cf. afami-cel target peptide)"),
)


# --- RCSB access ----------------------------------------------------------

def fetch_json(url, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                return json.load(fh)
        except (urllib.error.URLError, json.JSONDecodeError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"{url} failed after {retries} tries: {e}")
            time.sleep(1.5 * (attempt + 1))


def download_structure(pdb, out_dir, force=False):
    """Save the mmCIF next to the project's other structure templates."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{pdb}.cif")
    if os.path.exists(path) and os.path.getsize(path) > 0 and not force:
        return path, False
    url = RCSB_FILE.format(pdb=pdb)
    try:
        with urllib.request.urlopen(url, timeout=60) as fh:
            data = fh.read()
    except urllib.error.URLError as e:
        raise RuntimeError(f"could not download {url}: {e}")
    with open(path, "wb") as fh:
        fh.write(data)
    return path, True


def entry_metadata(pdb):
    """Title, resolution and primary citation, as the entry records them."""
    d = fetch_json(RCSB_ENTRY.format(pdb=pdb))
    res = (d.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0]
    cite = (d.get("citation") or [{}])[0]
    primary = d.get("rcsb_primary_citation", {})
    doi = (cite.get("pdbx_database_id_DOI")
           or primary.get("pdbx_database_id_DOI"))
    pmid = (cite.get("pdbx_database_id_PubMed")
            or primary.get("pdbx_database_id_PubMed"))
    authors = cite.get("rcsb_authors") or primary.get("rcsb_authors") or []
    return {
        "structure_title": d.get("struct", {}).get("title", ""),
        "resolution_a": res,
        "n_entities": d["rcsb_entry_info"]["polymer_entity_count"],
        "citation_title": cite.get("title", ""),
        "citation_journal": cite.get("journal_abbrev", ""),
        "citation_year": cite.get("year", ""),
        "citation_authors": "; ".join(authors),
        "citation_doi": f"https://doi.org/{doi}" if doi else "",
        "citation_pubmed": (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                            if pmid else ""),
        "rcsb_url": RCSB_PAGE.format(pdb=pdb),
    }


def entity_sequences(pdb, n_entities):
    out = []
    for i in range(1, n_entities + 1):
        d = fetch_json(RCSB_ENTITY.format(pdb=pdb, n=i))
        seq = d["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "")
        out.append({
            "n": i,
            "description": d["rcsb_polymer_entity"].get("pdbx_description", ""),
            "sequence": seq.upper(),
        })
    return out


# --- Receptor extraction --------------------------------------------------

def anarci_domain(sequence):
    """
    Number a chain with ANARCI and read the CDR3, chain type and germlines.

    ANARCI is preferred over pattern matching for one specific reason: it
    reports whether a chain is alpha or beta. The PDB descriptions do not
    reliably say — 2P5E labels its beta chain "Hypothetical protein" — and a
    receptor with its chains swapped is exactly the silent corruption this
    project refuses elsewhere.
    """
    from anarci import run_anarci

    from src.germline import IMGT_CDR1, IMGT_CDR2

    _, numbered, details, _ = run_anarci(
        [("q", sequence)], scheme="imgt", assign_germline=True)
    if not numbered or not numbered[0]:
        return None
    domain = numbered[0][0][0]
    info = details[0][0]
    def span(first, last):
        return "".join(aa for (pos, _), aa in domain
                       if first <= pos <= last and aa != "-")

    cdr3 = span(IMGT_CDR3_FIRST, IMGT_CDR3_LAST)
    # Read off the structure, not looked up from the V gene. These receptors
    # are the reason src/germline.py distinguishes the two: DMF5 and both of
    # its matured variants are TRAV12-2*01, and the mutations that separate
    # them sit in CDR1 and CDR2.
    cdr1, cdr2 = span(*IMGT_CDR1), span(*IMGT_CDR2)

    def germline(key):
        hit = info.get("germlines", {}).get(key)
        if not hit:
            return "", None
        return hit[0][1], round(float(hit[1]), 3)

    v_gene, v_identity = germline("v_gene")
    j_gene, j_identity = germline("j_gene")
    return {
        "chain_type": info.get("chain_type"),   # 'A' or 'B'
        "cdr3": cdr3, "cdr1": cdr1, "cdr2": cdr2,
        "v_gene": v_gene, "v_identity": v_identity,
        "j_gene": j_gene, "j_identity": j_identity,
        "method": "anarci-imgt",
    }


def regex_domain(sequence, description):
    """
    Last-resort CDR3 when ANARCI (and its HMMER dependency) is absent.

    Chain type then has to come from the entity description, which is why the
    result records how it was obtained: a row typed this way is a guess that
    happened to be checkable, not a numbering.
    """
    matches = list(CDR3_FALLBACK.finditer(sequence))
    if not matches:
        return None
    cdr3 = matches[-1].group()[:-3]          # drop the G-x-G of FGxG
    text = description.lower()
    if "alpha" in text and "beta-2" not in text:
        chain_type = "A"
    elif "beta" in text and "beta-2" not in text:
        chain_type = "B"
    else:
        chain_type = None
    return {
        # No numbering, so no CDR1/CDR2: the framework offsets that locate them
        # are exactly what the FGxG pattern does not provide, and a guessed
        # loop is worse than an absent one.
        "chain_type": chain_type, "cdr3": cdr3, "cdr1": "", "cdr2": "",
        "v_gene": "", "v_identity": None, "j_gene": "", "j_identity": None,
        "method": "regex-fgxg",
    }


def analyse_entry(pdb, spec, use_anarci):
    """Pull one structure apart into a peptide and an alpha/beta receptor."""
    meta = entry_metadata(pdb)
    entities = entity_sequences(pdb, meta["n_entities"])

    peptides = [e for e in entities if len(e["sequence"]) <= MAX_PEPTIDE_LEN]
    if not peptides:
        raise RuntimeError("no chain short enough to be the antigen peptide")
    # Longest short chain: some entries also carry a tag or a linker.
    peptide = max(peptides, key=lambda e: len(e["sequence"]))["sequence"]

    chains = {}
    for entity in entities:
        seq = entity["sequence"]
        if len(seq) <= MAX_PEPTIDE_LEN or "microglobulin" in entity["description"].lower():
            continue
        domain = None
        if use_anarci:
            try:
                domain = anarci_domain(seq)
            except Exception:
                domain = None
        if domain is None:
            domain = regex_domain(seq, entity["description"])
        if not domain or not domain["cdr3"] or domain["chain_type"] not in ("A", "B"):
            continue
        # An entry with two copies of a chain in the asymmetric unit yields the
        # same receptor twice; the first is kept and the second must agree.
        existing = chains.get(domain["chain_type"])
        if existing and existing["cdr3"] != domain["cdr3"]:
            raise RuntimeError(
                f"two different CDR3s for chain {domain['chain_type']}: "
                f"{existing['cdr3']} and {domain['cdr3']}")
        chains.setdefault(domain["chain_type"], domain)

    if "A" not in chains or "B" not in chains:
        got = ",".join(sorted(chains)) or "none"
        raise RuntimeError(
            f"did not recover both receptor chains (found: {got}). "
            f"{'Install HMMER so ANARCI can type the chains.' if not use_anarci else ''}")

    alpha, beta = chains["A"], chains["B"]
    return {
        "cdr3": beta["cdr3"], "cdr3_alpha": alpha["cdr3"],
        "cdr1_beta": beta["cdr1"], "cdr2_beta": beta["cdr2"],
        "cdr1_alpha": alpha["cdr1"], "cdr2_alpha": alpha["cdr2"],
        "v_beta": beta["v_gene"], "j_beta": beta["j_gene"],
        "v_alpha": alpha["v_gene"], "j_alpha": alpha["j_gene"],
        "peptide": peptide, "epitope": spec["antigen"],
        "antigen": spec["antigen"],
        "mhc_allele": spec["hla"], "mhc_class": "MHCI",
        "chain_pairing": "paired",
        "pdb_id": pdb, "tcr_name": spec["tcr"], "variant": spec["variant"],
        "source_organisation": spec["organisation"],
        "programme": spec["programme"],
        "numbering_method": beta["method"],
        "v_beta_identity": beta["v_identity"],
        "v_alpha_identity": alpha["v_identity"],
        "structure_file": f"data/structure_templates/{pdb}.cif",
        **meta,
    }


# --- Output ---------------------------------------------------------------

# The header names the `airr` source in src/library_sources.py looks for.
# Its column_map reads the library's `epitope` from a column called `antigen`,
# so writing the header as "epitope" leaves it unmapped and NaN — and
# merge_libraries drops rows with no epitope, silently discarding every
# receptor in this file. Emit what the reader asks for.
LIBRARY_FIELDS = ("cdr3", "peptide", "antigen", "mhc_allele", "mhc_class",
                  "v_beta", "j_beta", "cdr3_alpha", "v_alpha", "j_alpha",
                  "chain_pairing")

BENCHMARK_FIELDS = ("cdr3", "peptide", "epitope", "mhc_allele", "mhc_class",
                    "v_beta", "j_beta", "cdr3_alpha", "v_alpha", "j_alpha",
                    "chain_pairing") + (
    "cdr1_beta", "cdr2_beta", "cdr1_alpha", "cdr2_alpha",
    "tcr_name", "variant", "source_organisation", "programme",
    "pdb_id", "rcsb_url", "structure_title", "resolution_a",
    "citation_title", "citation_journal", "citation_year",
    "citation_authors", "citation_doi", "citation_pubmed",
    "numbering_method", "v_beta_identity", "v_alpha_identity",
    "structure_file")


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields),
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--only", default="",
                        help="comma-separated PDB IDs to limit the run to")
    parser.add_argument("--force", action="store_true",
                        help="re-download structures already on disk")
    args = parser.parse_args(argv)

    wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    manifest = [m for m in MANIFEST if not wanted or m["pdb"] in wanted]
    if not manifest:
        print(f"No manifest entry matches --only {args.only}", file=sys.stderr)
        return 1

    try:
        import anarci  # noqa: F401
        use_anarci = True
    except ImportError:
        use_anarci = False
        print("! ANARCI not importable — falling back to pattern matching. "
              "Chain type will come from PDB descriptions, which are "
              "unreliable (2P5E calls its beta chain 'Hypothetical protein'), "
              "and no V/J genes will be assigned.\n", file=sys.stderr)

    template_dir = os.path.join(args.data_dir, "structure_templates")
    rows, failures = [], []
    for spec in manifest:
        pdb = spec["pdb"]
        try:
            path, fetched = download_structure(pdb, template_dir, args.force)
            row = analyse_entry(pdb, spec, use_anarci)
            rows.append(row)
            print(f"  {pdb}  {spec['tcr']:36s} "
                  f"b={row['cdr3']:20s} a={row['cdr3_alpha']:18s} "
                  f"{row['peptide']:15s} {'downloaded' if fetched else 'cached'}")
        except Exception as e:
            failures.append((pdb, str(e)))
            print(f"  {pdb}  FAILED: {e}", file=sys.stderr)

    if not rows:
        print("\nNothing extracted; no files written.", file=sys.stderr)
        return 1

    library_path = os.path.join(args.data_dir, "airr_library.csv")
    bench_path = os.path.join(args.data_dir, "benchmark_receptors.csv")
    write_csv(library_path, LIBRARY_FIELDS, rows)
    write_csv(bench_path, BENCHMARK_FIELDS, rows)

    print(f"\n{len(rows)} receptors from {len(manifest)} structures")
    print(f"  {library_path}   (library schema — select the 'Custom AIRR / "
          f"lab dataset' source in the sidebar to load it)")
    print(f"  {bench_path}  (same receptors plus provenance)")
    if failures:
        print(f"\n{len(failures)} structure(s) failed:", file=sys.stderr)
        for pdb, msg in failures:
            print(f"  {pdb}: {msg}", file=sys.stderr)
    print("\nNote: `load_source` reindexes onto LIBRARY_COLUMNS, so the "
          "provenance columns exist only in benchmark_receptors.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
