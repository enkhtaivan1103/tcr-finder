"""Build data/10x_tcr.csv from the 10x Genomics dextramer experiment.

10x's "A New Way of Exploring Immunity" release is the largest public set of
whole receptors with an antigen attached: four donors, ~190,000 cells, both
chains sequenced per cell and a panel of 44 class I dextramers plus 6 negative
controls. It is what the paired model and construct assembly need, and what
VDJdb cannot supply — two thirds of VDJdb is beta-only.

It does not ship in a usable shape. Per donor there are two files and neither
is sufficient alone: the binarized matrix says which dextramer each cell bound
but records its receptor as one concatenated string, and the contig table has
the V and J gene calls but no antigen. They are joined on the cell barcode,
which is the identifier both files key on, and written out as one row per
binding cell.

    python scripts/build_10x_library.py [--out data/10x_tcr.csv]
"""

import argparse
import os
import re
import sys
import tempfile

import pandas as pd
import requests

DONORS = (1, 2, 3, 4)
BASE = ("https://cf.10xgenomics.com/samples/cell-vdj/3.0.2/"
        "vdj_v1_hs_aggregated_donor{d}/vdj_v1_hs_aggregated_donor{d}_{f}")

# Six of the fifty dextramers are non-cognate negative controls, present to
# measure how much of the signal is stickiness rather than recognition. They
# name an antigen no T cell in the sample is specific for, so a cell scored
# against one is noise and never a library record.
NC_SUFFIX = "_NC_binder"

# A dextramer column is named allele_peptide_antigen_category. The category is
# a grouping label rather than part of the antigen's name, so it is stripped —
# but only when it is one of the labels actually used, because several antigen
# names legitimately end in a bare token of their own.
CATEGORIES = {"CMV", "EBV", "HIV", "Cancer", "Influenza", "HTLV-1"}


def download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        print(f"  {os.path.basename(path)} already fetched")
        return path
    print(f"  fetching {url.rsplit('/', 1)[-1]} …", flush=True)
    response = requests.get(url, stream=True, timeout=900)
    response.raise_for_status()
    with open(path, "wb") as fh:
        for chunk in response.iter_content(1 << 16):
            fh.write(chunk)
    return path


def parse_dextramer(column):
    """'A0201_ELAGIGILTV_MART-1_Cancer_binder' -> allele, peptide, antigen."""
    name = column[: -len("_binder")]
    allele_token, peptide, rest = name.split("_", 2)
    match = re.fullmatch(r"([A-C])(\d{2})(\d{2})", allele_token)
    allele = (f"HLA-{match.group(1)}*{match.group(2)}:{match.group(3)}"
              if match else allele_token)
    head, _, tail = rest.rpartition("_")
    antigen = head if head and tail in CATEGORIES else rest
    return allele, peptide, antigen


def best_contigs(path):
    """One productive TRA and one TRB per cell, chosen by UMI support.

    A cell routinely yields more than one contig per locus: a second, silent
    rearrangement, an out-of-frame one, or ambient background from the droplet.
    The receptor the cell actually displayed is the best-supported one, so the
    highest-UMI productive contig per locus is the one kept. Taking any other —
    or taking both — would describe a receptor the cell did not express.
    """
    frame = pd.read_csv(path, low_memory=False, usecols=[
        "barcode", "is_cell", "high_confidence", "chain", "v_gene", "j_gene",
        "productive", "cdr3", "umis", "reads"])

    frame = frame[frame["is_cell"].eq(True) & frame["high_confidence"].eq(True)
                  & frame["productive"].eq(True)
                  & frame["chain"].isin(["TRA", "TRB"])]
    frame = frame[frame["cdr3"].notna()
                  & ~frame["cdr3"].astype(str).isin(["None", "nan", ""])]

    frame = frame.sort_values(["umis", "reads"], ascending=False, kind="stable")
    frame = frame.drop_duplicates(subset=["barcode", "chain"], keep="first")

    wide = frame.pivot(index="barcode", columns="chain",
                       values=["cdr3", "v_gene", "j_gene"])
    wide.columns = [f"{value}_{chain}" for value, chain in wide.columns]
    return wide


def build_donor(donor, cache_dir):
    binarized = download(BASE.format(d=donor, f="binarized_matrix.csv"),
                         os.path.join(cache_dir, f"donor{donor}_binarized.csv"))
    contigs = download(BASE.format(d=donor, f="all_contig_annotations.csv"),
                       os.path.join(cache_dir, f"donor{donor}_contigs.csv"))

    cells = pd.read_csv(binarized, low_memory=False)
    dextramers = [c for c in cells.columns
                  if c.endswith("_binder") and not c.endswith(NC_SUFFIX)]
    if not dextramers:
        raise SystemExit(f"{binarized} has no dextramer columns; the released "
                         f"format may have changed.")

    calls = cells[dextramers]
    # 10x's binarisation already resolves each cell to at most one dextramer,
    # so a cell has either one antigen or none. A cell scored against several
    # would be ambiguous, and is not carried rather than being picked between.
    bound = cells[calls.sum(axis=1) == 1].copy()
    bound["_dextramer"] = calls.loc[bound.index].idxmax(axis=1)
    # The UMI count behind the call, so a stricter threshold than 10x's own can
    # be applied later without rebuilding.
    bound["_umis"] = [bound.at[i, name[: -len("_binder")]]
                      for i, name in bound["_dextramer"].items()]

    joined = bound.join(best_contigs(contigs), on="barcode")
    parsed = joined["_dextramer"].map(parse_dextramer)

    frame = pd.DataFrame({
        "barcode": joined["barcode"],
        "donor": joined["donor"],
        "cdr3_b_aa": joined.get("cdr3_TRB"),
        "cdr3_a_aa": joined.get("cdr3_TRA"),
        "v_b_gene": joined.get("v_gene_TRB"),
        "j_b_gene": joined.get("j_gene_TRB"),
        "v_a_gene": joined.get("v_gene_TRA"),
        "j_a_gene": joined.get("j_gene_TRA"),
        "peptide": [p[1] for p in parsed],
        "antigen": [p[2] for p in parsed],
        "mhc": [p[0] for p in parsed],
        # Every dextramer in this panel is a class I multimer.
        "mhc_class": "MHCI",
        "dextramer_umis": joined["_umis"],
    })

    # Beta keys a library record, the same way it does for VDJdb and McPAS: a
    # cell whose beta chain did not assemble has no record to key.
    with_beta = frame[frame["cdr3_b_aa"].notna()]
    print(f"  {len(cells):,} cells → {len(frame):,} with one dextramer call → "
          f"{len(with_beta):,} with a productive beta chain "
          f"({int(with_beta['cdr3_a_aa'].notna().sum()):,} of them paired)")
    return with_beta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("data", "10x_tcr.csv"))
    ap.add_argument("--cache", default=None, help=(
        "Where to keep the ~350 MB of downloaded source files. Defaults to a "
        "temporary directory that is discarded."))
    args = ap.parse_args()

    cache_dir = args.cache or tempfile.mkdtemp(prefix="tenx_")
    os.makedirs(cache_dir, exist_ok=True)

    frames = []
    for donor in DONORS:
        print(f"donor{donor}:", flush=True)
        frames.append(build_donor(donor, cache_dir))

    library = pd.concat(frames, ignore_index=True)
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    library.to_csv(out_path, index=False)

    print(f"\nSaved {out_path}: {len(library):,} binding cells, "
          f"{library['cdr3_b_aa'].nunique():,} distinct beta CDR3s, "
          f"{int(library['cdr3_a_aa'].notna().sum()):,} paired, "
          f"{library['peptide'].nunique()} peptides across "
          f"{library['mhc'].nunique()} HLA alleles.")
    if not args.cache:
        print(f"Source files left in {cache_dir} — safe to delete.")


if __name__ == "__main__":
    sys.exit(main())
