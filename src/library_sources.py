"""Public TCR datasets that can make up the training library.

VDJdb is the only one with a stable machine-readable release, so it is the only
one that downloads itself. The rest are behind a Shiny app, a registration
form, or a licence click-through, which means a file has to be fetched by hand
and dropped into `data/`. That is not a defect to be worked around: a source
that cannot be fetched reports where to get it and what it must contain, rather
than being silently skipped and leaving the user to wonder why their library is
smaller than they expected.

Adding a source is a declaration, not a parser. Each names the columns it
carries under the library's own names; the generic reader maps them and reports
any it cannot find, along with the headers the file actually has. A file whose
format has drifted therefore fails loudly instead of parsing into the wrong
columns — which for a TCR library means alpha chains in the beta column, and
nothing downstream that would notice.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import pandas as pd

from .data_loader import LIBRARY_COLUMNS, TCRDataLoader, merge_libraries


@dataclass(frozen=True)
class LibrarySource:
    key: str
    label: str
    description: str
    # Where a human goes to get the file. Printed verbatim when it is missing.
    url: str
    filename: Optional[str] = None
    auto_download: bool = False
    # library column -> the source's candidate names for it, in preference
    # order. Only 'cdr3' and 'peptide' are required; the rest enrich.
    column_map: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    how_to_get: str = ""
    paired: bool = False


REQUIRED = ("cdr3", "peptide")


SOURCES = (
    LibrarySource(
        key="vdjdb",
        label="VDJdb",
        description=(
            "Curated TCR-epitope pairs. The project's default: ~95,000 β "
            "records, ~30,000 of them with the paired α chain."),
        url="https://github.com/antigenomics/vdjdb-db/releases/latest",
        filename="vdjdb.tsv",
        auto_download=True,
        paired=True,
        how_to_get="Downloads itself on `python -m src.data_loader`.",
    ),
    LibrarySource(
        key="mcpas",
        label="McPAS-TCR",
        description=(
            "Manually curated pathology-associated TCRs, paired α/β in one "
            "row. Complements VDJdb on autoimmune and cancer antigens."),
        url="https://friedmanlab.weizmann.ac.il/McPAS-TCR/",
        filename="mcpas.csv",
        paired=True,
        how_to_get=(
            "Run `python scripts/fetch_mcpas.py`. The old direct link is dead "
            "and the site is now a Shiny app whose download button has no "
            "address until a session is open, so the script presses it in "
            "headless Chrome; failing that, open the page yourself and save "
            "the CSV as `data/mcpas.csv`."),
    ),
    LibrarySource(
        key="tenx",
        label="10x Genomics dextramer",
        description=(
            "Single-cell paired α/β with dextramer binding calls. The largest "
            "public source of whole receptors, which is what the paired model "
            "and construct assembly need."),
        url="https://www.10xgenomics.com/datasets",
        filename="10x_tcr.csv",
        paired=True,
        column_map={
            "cdr3": ("cdr3_b_aa", "CDR3b", "cdr3_beta", "cdr3_b"),
            "cdr3_alpha": ("cdr3_a_aa", "CDR3a", "cdr3_alpha", "cdr3_a"),
            "v_beta": ("v_b_gene", "TRBV", "v_beta"),
            "j_beta": ("j_b_gene", "TRBJ", "j_beta"),
            "v_alpha": ("v_a_gene", "TRAV", "v_alpha"),
            "j_alpha": ("j_a_gene", "TRAJ", "j_alpha"),
            "peptide": ("epitope", "peptide", "antigen.epitope"),
            "epitope": ("antigen", "antigen.gene", "epitope_gene"),
            "mhc_allele": ("mhc", "hla", "mhc.a", "allele"),
            "mhc_class": ("mhc_class", "mhc.class"),
        },
        how_to_get=(
            "Run `python scripts/build_10x_library.py`. It fetches the four "
            "donors of the dextramer experiment and joins each cell's binding "
            "call to its chains, writing `data/10x_tcr.csv`. Any other export "
            "works too: column names are matched flexibly, and whatever cannot "
            "be matched is reported by name."),
    ),
    LibrarySource(
        key="iedb",
        label="IEDB receptor export",
        description=(
            "T-cell receptor records from the Immune Epitope Database. "
            "Overlaps VDJdb but curated separately."),
        url="https://www.iedb.org/",
        filename="iedb_receptors.csv",
        paired=True,
        column_map={
            "cdr3": ("Chain 2 CDR3 Curated", "Chain 2 CDR3 Calculated",
                     "cdr3_b_aa", "CDR3B"),
            "cdr3_alpha": ("Chain 1 CDR3 Curated", "Chain 1 CDR3 Calculated",
                           "cdr3_a_aa", "CDR3A"),
            "v_beta": ("Chain 2 Curated V Gene", "Chain 2 Calculated V Gene"),
            "j_beta": ("Chain 2 Curated J Gene", "Chain 2 Calculated J Gene"),
            "v_alpha": ("Chain 1 Curated V Gene", "Chain 1 Calculated V Gene"),
            "j_alpha": ("Chain 1 Curated J Gene", "Chain 1 Calculated J Gene"),
            "peptide": ("Description", "Epitope", "epitope"),
            "epitope": ("Antigen", "Molecule Parent", "antigen"),
            "mhc_allele": ("MHC Allele Names", "MHC", "allele"),
        },
        how_to_get=(
            "Export TCR search results as CSV from the IEDB receptor browser "
            "and save as `data/iedb_receptors.csv`."),
    ),
    LibrarySource(
        key="airr",
        label="Custom AIRR / lab dataset",
        description=(
            "Your own single-cell or curated data in AIRR-style columns. The "
            "only route to an antigen the public databases do not cover — "
            "MAGE-A4 has one row in VDJdb, HER2 and gp100 fewer than ten."),
        url="https://docs.airr-community.org/",
        filename="airr_library.csv",
        paired=True,
        column_map={
            "cdr3": ("junction_aa", "cdr3_b_aa", "cdr3", "CDR3B"),
            "cdr3_alpha": ("junction_aa_alpha", "cdr3_a_aa", "cdr3_alpha"),
            "v_beta": ("v_call", "v_beta", "TRBV"),
            "j_beta": ("j_call", "j_beta", "TRBJ"),
            "v_alpha": ("v_call_alpha", "v_alpha", "TRAV"),
            "j_alpha": ("j_call_alpha", "j_alpha", "TRAJ"),
            "peptide": ("antigen_sequence", "peptide", "epitope"),
            "epitope": ("antigen", "antigen_gene", "epitope_gene"),
            "mhc_allele": ("mhc_allele", "hla", "mhc"),
        },
        how_to_get=(
            "Save a CSV as `data/airr_library.csv`. It needs at minimum a "
            "CDR3β column and the peptide it recognises; α chain, V/J genes "
            "and HLA allele unlock structure, assembly and the paired model."),
    ),
)

SOURCES_BY_KEY = {s.key: s for s in SOURCES}
# The three that a script can obtain. Selection is intersected with what is
# actually on disk, so naming one that has not been fetched costs nothing.
DEFAULT_SOURCES = ("vdjdb", "mcpas", "tenx")


def source_path(source, data_dir="data"):
    return os.path.join(data_dir, source.filename) if source.filename else None


def source_status(source, data_dir="data"):
    """
    Return (available, message) for one source.

    Availability is decided by the file on disk, not by whether the site is
    reachable: a source that needs a manual download is available the moment
    the file is there, and no amount of network checking changes that.
    """
    path = source_path(source, data_dir)
    # Existence and non-emptiness only. Judging a file by its size would tell
    # someone with a small but perfectly good export that their file is not
    # there; a file that exists and cannot be parsed should say so when it is
    # parsed, in terms of its actual columns.
    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        size_mb = os.path.getsize(path) / 1e6
        return True, f"{os.path.basename(path)} present ({size_mb:.1f} MB)"
    if source.auto_download:
        return False, (
            f"Not downloaded yet. Run `python -m src.data_loader` — {source.label} "
            f"fetches itself from {source.url}")
    return False, (
        f"`{path}` not found. {source.how_to_get} Source: {source.url}")


def _read_table(path):
    sep = "\t" if path.endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep, low_memory=False,
                       encoding="ISO-8859-1", on_bad_lines="skip")


def _map_columns(frame, source):
    """
    Rename a source's columns onto the library schema.

    A column that cannot be matched is named in the error together with the
    headers the file does have, because the failure is nearly always a format
    that has moved on — and the alternative, guessing, puts alpha chains in the
    beta column where nothing downstream would catch it.
    """
    out = pd.DataFrame(index=frame.index)
    lower = {str(c).strip().lower(): c for c in frame.columns}

    for target, candidates in source.column_map.items():
        found = next((lower[c.lower()] for c in candidates
                      if c.lower() in lower), None)
        if found is not None:
            out[target] = frame[found]

    missing = [c for c in REQUIRED if c not in out.columns]
    if missing:
        raise ValueError(
            f"{source.label}: could not find a column for "
            f"{', '.join(missing)}. Looked for "
            f"{', '.join(source.column_map.get(missing[0], ()))}. The file's "
            f"columns are: {', '.join(map(str, frame.columns[:12]))}"
            f"{' …' if len(frame.columns) > 12 else ''}.")
    return out


def load_source(source, data_dir="data"):
    """
    Read one source into the library schema. Raises with a usable message.

    VDJdb and McPAS keep their dedicated readers — VDJdb because the alpha and
    beta chains of one cell live in separate rows joined by complex.id, McPAS
    because its column names are fixed and already handled.
    """
    loader = TCRDataLoader(data_dir=data_dir)
    if source.key == "vdjdb":
        frame = loader.load_vdjdb()
    elif source.key == "mcpas":
        frame = loader.load_mcpas()
    else:
        path = source_path(source, data_dir)
        available, message = source_status(source, data_dir)
        if not available:
            raise FileNotFoundError(message)
        frame = TCRDataLoader._finalise(_map_columns(_read_table(path), source))

    if frame is None or frame.empty:
        raise ValueError(
            f"{source.label} produced no usable rows. "
            f"{source_status(source, data_dir)[1]}")
    return frame.reindex(columns=list(LIBRARY_COLUMNS))


def load_selected_sources(keys, data_dir="data"):
    """
    Merge the chosen sources into one library.

    Returns (library, report). The report carries one entry per requested
    source — loaded or not, and why — so a library assembled from four sources
    of which two silently failed cannot be mistaken for one assembled from
    four.
    """
    frames, report = [], []
    for key in keys:
        source = SOURCES_BY_KEY.get(key)
        if source is None:
            report.append({"key": key, "label": key, "ok": False,
                           "message": f"Unknown source '{key}'.", "rows": 0,
                           "paired": 0})
            continue
        try:
            frame = load_source(source, data_dir)
        except Exception as e:
            report.append({"key": key, "label": source.label, "ok": False,
                           "message": str(e), "rows": 0, "paired": 0})
            continue
        frames.append(frame)
        report.append({
            "key": key, "label": source.label, "ok": True,
            "message": f"{len(frame):,} records",
            "rows": int(len(frame)),
            "paired": int(frame["cdr3_alpha"].notna().sum()),
        })

    if not frames:
        return pd.DataFrame(columns=list(LIBRARY_COLUMNS)), report
    return merge_libraries(frames), report
