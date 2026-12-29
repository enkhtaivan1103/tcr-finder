import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from src.hla_data import HLA_PSEUDO_SEQUENCES

# The germline residues real CDR3s open with. IMGT's CDR3 starts at the
# conserved cysteine at the 3' end of the V segment, so its first residues are
# copied from germline rather than generated: measured on
# data/processed_tcr_library.csv, 87.7% of CDR3β open CAS (79.1% CASS) and
# 85.1% of CDR3α open CA — most often CAV (28.2%), CAA (12.9%) or CAL (11.9%).
# The alpha weights below are those three frequencies renormalised.
BETA_PREFIX = "CAS"
ALPHA_PREFIXES = ("CAV", "CAA", "CAL")
ALPHA_PREFIX_WEIGHTS = (0.532, 0.243, 0.225)

SYNTHETIC_CAVEAT = (
    "Synthetic CDR3s are random strings behind a germline-like prefix — CAS "
    "for β, CAV/CAA/CAL for α — with a short motif inserted. Only those first "
    "residues resemble a real rearrangement: the rest is uniform random "
    "sequence at a fixed length of 12, so junction composition, length "
    "distribution and V/J structure are still absent, and models trained on "
    "them say nothing about real performance. **Reading this data is now "
    "harder, not easier**: the sequences look plausible at a glance while "
    "being exactly as fabricated as before, so trust the label rather than "
    "the look. Use this mode for exercising the interface only. The α and "
    "β chains are drawn independently, so no row is a real receptor: constructs "
    "and structures built from this library are interface demonstrations, not "
    "sequences to order or fold."
)

# Clinical TCR Controls (Positive Controls).
#
# One row per receptor. The α chain of each is recorded in the alpha columns —
# it used to also appear as a row of its own, with an α CDR3 sitting in the β
# `cdr3` column, which trained the specificity model on α sequences labelled as
# β and made the library look like it held twice as many clones as it did.
CLINICAL_CONTROLS = pd.DataFrame({
    'cdr3': ['CASSYVGNTGELF', 'CASSLSFGTEAFF', 'CASSLGETQYF'],
    'epitope': ['NY-ESO-1', 'MART-1', 'MAGE-A4'],
    # Cognate peptide and restricting allele for each control. Without these the
    # controls carry NaN through concatenation, which breaks both the affinity
    # featuriser and JSON serialisation of the training payload.
    'peptide': ['SLLMWITQC', 'ELAGIGILTV', 'GVYDGREHTV'],
    'mhc_allele': ['HLA-A*02:01'] * 3,
    'antigen_gene': ['NYESO1', 'MLANA', 'MAGEA4'],
    'v_beta': ['TRBV6-5', 'TRBV19', 'TRBV19'],
    'j_beta': ['TRBJ2-2', 'TRBJ1-1', 'TRBJ1-1'],
    'cdr3_alpha': ['CAVRPLYGGSYIPTF', 'CAVRPTGGSYIPTF', 'CAVMDSNYQLIW'],
    'v_alpha': ['TRAV21', 'TRAV21', 'TRAV12-1'],
    'j_alpha': ['TRAJ33', 'TRAJ33', 'TRAJ33'],
    'reference': ['NY-ESO-1 (1G4)', 'MART-1 (DMF5)', 'MAGE-A4 Consensus'],
    'is_control': [True] * 3
})

# Cognate peptide and restricting allele for each demo antigen. The peptides
# are the real epitopes, so the alleles have to be the real restricting ones:
# a peptide is presented by essentially one allele, and drawing the allele
# independently invents pMHC pairs that do not exist. That misleads twice — the
# affinity tab reports the library's most common allele for an antigen as its
# cognate one, and the negative sampler is built on the assumption that peptide
# and HLA move together (see TCRAffinityPredictor._make_negatives).
ANTIGEN_PMHC = {
    'MAGE-A4': ('GVYDGREHTV', 'HLA-A*02:01'),   # MAGE-A4 230-239, afami-cel target
    'EGFR': ('ITDFGLAKLL', 'HLA-A*02:01'),
    'KRAS': ('VVVGADGVGK', 'HLA-A*11:01'),      # KRAS G12D 7-16
    'NY-ESO-1': ('SLLMWITQC', 'HLA-A*02:01'),   # NY-ESO-1 157-165, 1G4 target
    'CONTROL': ('GILGFVFTL', 'HLA-A*02:01'),    # influenza M1 58-66
}

_unusable = sorted({a for _, a in ANTIGEN_PMHC.values()
                    if a not in HLA_PSEUDO_SEQUENCES})
if _unusable:
    # Silent otherwise: TCRAffinityPredictor.prepare_features drops rows it cannot
    # featurise, so a typo here empties the affinity model's training set.
    raise RuntimeError(
        f"ANTIGEN_PMHC names alleles with no class I pseudo-sequence: "
        f"{', '.join(_unusable)}")


def generate_synthetic_data(n_lib=10000):
    """
    A synthetic training library with paired alpha/beta motifs and VJ info.

    Returns the library only. It used to also return a patient repertoire, a
    healthy repertoire and the list of clones spiked into the first — the
    ranking's answer key, planted so the candidate table would have something
    to find. Both repertoires are gone: expansion is a measurement, and a
    measurement cannot be manufactured. Candidate ranking now runs on uploaded
    donor data or not at all.

    The library stays because training and scoring on it exercise the interface
    without pretending to measure anything, which is what a demo is for.
    """
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    antigens = list(ANTIGEN_PMHC)

    motifs = {
        'MAGE-A4': 'LGET',
        'EGFR': 'APGT',
        'KRAS': 'SLGY',
        'NY-ESO-1': 'GTLV',
        'CONTROL': 'RAND'
    }

    va_names = ['TRAV1-1', 'TRAV12-1', 'TRAV21', 'TRAV38-1']
    ja_names = ['TRAJ1', 'TRAJ33', 'TRAJ49']
    vb_names = ['TRBV19', 'TRBV28', 'TRBV7-9', 'TRBV5-1']
    jb_names = ['TRBJ1-1', 'TRBJ2-1', 'TRBJ1-5']
    
    def rand_seq(motif=None, length=12, chain="beta"):
        """
        One synthetic CDR3: a germline-like prefix, random filler, terminal F.

        The prefix and the F are the only residues that carry any resemblance
        to a rearrangement — they stand in for the V and J germline ends that
        IMGT's CDR3 definition includes. Everything between them is uniform
        random, which is what the caveat about this data refers to.
        """
        prefix = (BETA_PREFIX if chain == "beta" else
                  str(np.random.choice(ALPHA_PREFIXES, p=ALPHA_PREFIX_WEIGHTS)))
        n_filler = length - len(prefix) - 1 - (len(motif) if motif else 0)
        base = "".join(np.random.choice(list(amino_acids), size=max(n_filler, 0)))
        if motif:
            # Placed anywhere in the filler, never inside the prefix: a motif
            # overwriting the germline residues would undo the point of having
            # them.
            pos = np.random.randint(0, len(base) + 1)
            base = base[:pos] + motif + base[pos:]
        return prefix + base + "F"

    sequences, epitopes, peptides, h_alleles = [], [], [], []
    va, ja, cdr3a = [], [], []
    vb, jb = [], []
    
    for _ in range(n_lib):
        antigen = np.random.choice(antigens)
        if np.random.random() > 0.5:
            sequences.append(rand_seq(motif=motifs[antigen]))
        else:
            sequences.append(rand_seq())
        epitopes.append(antigen)
        pep, allele = ANTIGEN_PMHC[antigen]
        peptides.append(pep)
        h_alleles.append(allele)
        va.append(np.random.choice(va_names))
        ja.append(np.random.choice(ja_names))
        cdr3a.append(rand_seq(chain="alpha"))
        vb.append(np.random.choice(vb_names))
        jb.append(np.random.choice(jb_names))
        
    lib_df = pd.DataFrame({
        'cdr3': sequences,
        'peptide': peptides,
        'epitope': epitopes,
        'antigen_gene': ['GENE' for _ in range(n_lib)],
        'mhc_allele': h_alleles,
        'v_beta': vb,
        'j_beta': jb,
        'cdr3_alpha': cdr3a,
        'v_alpha': va,
        'j_alpha': ja,
        'is_control': [False] * n_lib
    })
    
    lib_df = pd.concat([CLINICAL_CONTROLS, lib_df], ignore_index=True)
    # Columns present in only one of the two frames (e.g. 'reference') leave
    # NaN behind, which is not JSON-serialisable when the library is posted to
    # the backend.
    lib_df['reference'] = lib_df['reference'].fillna('')
    lib_df['is_control'] = lib_df['is_control'].fillna(False).astype(bool)

    return lib_df


REAL_LIBRARY_PATH = os.path.join("data", "processed_tcr_library.csv")

LIBRARY_SOURCES = ("synthetic", "real", "upload")

# Training needs a sequence and a label; the affinity model additionally needs
# the pMHC context. A file missing the first pair is unusable, and one missing
# the second still trains a specificity model, so the two are handled apart.
REQUIRED_LIBRARY_COLUMNS = ("cdr3", "epitope")
AFFINITY_LIBRARY_COLUMNS = ("peptide", "mhc_allele")
# Uploaded donor data is the only source of a repertoire. There were two
# stand-ins — random strings, and OLGA sequences with power-law counts — and
# both were removed. Neither could supply the one thing candidate ranking
# needs: a clone count that was counted. A stand-in repertoire does not make
# the ranking approximate, it makes it circular, because whatever the ranking
# found was whatever had been planted for it to find.
REPERTOIRE_SOURCES = ("upload",)

REAL_LIBRARY_CAVEAT = (
    "VDJdb and McPAS give a CDR3β with an antigen label, but no clone "
    "counts and no per-donor repertoires. A real library therefore cannot "
    "supply the patient and healthy sets that candidate ranking needs — those "
    "have to come from somewhere else. Roughly a third of the records also "
    "carry the paired CDR3α from single-cell sequencing; the rest are β-only, "
    "and those clones cannot be folded or synthesised as a receptor."
)


@dataclass
class DataBundle:
    """
    The training library and the two repertoires, plus where each came from.

    Provenance travels with the data because the library and the repertoires
    are chosen independently, and a synthetic library paired with real
    repertoires scores real clones against a model trained on random strings.
    The UI needs to know what it was handed in order to say so.

    The repertoires are either both present and both sequenced, or both None.
    There is no third state: the stand-ins that used to fill them are gone.
    """
    library: Optional[pd.DataFrame]
    patient: Optional[pd.DataFrame]
    healthy: Optional[pd.DataFrame]
    library_origin: str
    repertoire_origin: str
    warnings: List[str] = field(default_factory=list)

    @property
    def can_train(self):
        return self.library is not None and not self.library.empty

    @property
    def can_rank_candidates(self):
        return self.patient is not None and self.healthy is not None

    @property
    def is_synthetic_library(self):
        return self.library_origin.startswith("Synthetic")


@st.cache_data(show_spinner=False)
def _synthetic_bundle(n_lib):
    return generate_synthetic_data(n_lib=n_lib)


@st.cache_data(show_spinner=False)
def _selected_database(keys):
    """Merge the chosen public datasets, cached on the selection."""
    from src.library_sources import load_selected_sources

    return load_selected_sources(list(keys))


@st.cache_data(show_spinner=False)
def _read_csv(path):
    # The alpha columns are empty for the beta-only majority of the library, so
    # chunked type inference reads them as floats in one chunk and strings in
    # the next unless the whole column is seen at once.
    return pd.read_csv(path, low_memory=False)


def real_library_available(path=REAL_LIBRARY_PATH):
    """True once src/data_loader.py has built the merged VDJdb/McPAS library."""
    return os.path.exists(path)


# A real library's row count is not a count of pairs. VDJdb and McPAS are
# mostly bulk sequencing, which reads one chain per cell, so roughly two thirds
# of the rows are β-only — calling 97,679 records "97,679 pairs" overstates the
# paired data threefold. The paired subset is also the only part that can train
# an α/β model, be folded, or be synthesised as a receptor, so it is counted
# separately everywhere the size is reported.
#
# The sentinels match TCRAffinityPredictor._usable_alpha, so the number shown
# here is the number of rows that model keeps. Duplicated rather than imported:
# app_helpers is read on every Streamlit rerun and the predictor pulls in the
# whole modelling stack. tests/test_app_helpers.py asserts the two agree.
_UNUSABLE_ALPHA = {"", "NAN", "NONE", "NA"}


def paired_alpha_mask(library):
    """
    Rows that record a usable paired α CDR3, or None without the column.

    None and "no paired rows" are different answers — a β-only library cannot
    say how many of its clones were sequenced as pairs — so they are not
    collapsed into a zero.
    """
    if library is None or "cdr3_alpha" not in library.columns:
        return None
    text = library["cdr3_alpha"].astype(str).str.strip().str.upper()
    return library["cdr3_alpha"].notna() & ~text.isin(_UNUSABLE_ALPHA)


def n_paired_alpha(library):
    """How many rows carry a usable α chain, or None without the column."""
    mask = paired_alpha_mask(library)
    return None if mask is None else int(mask.sum())


def describe_library_size(library):
    """
    A library's size as "N records, M with a paired α chain".

    Never "N pairs": see the note above _UNUSABLE_ALPHA.
    """
    if library is None:
        return "no records"
    records = f"{len(library):,} records"
    paired = n_paired_alpha(library)
    if paired is None:
        return f"{records}, β-only (no α column)"
    return f"{records}, {paired:,} with a paired α chain"


def paired_counts_by_antigen(library, antigens=None):
    """
    Per-antigen row, distinct-β and paired-α counts, largest first.

    The three differ enough to change what a number means: NY-ESO-1 carries
    ~30,000 rows of which ~40 are paired, so an α/β model trained on it sees
    forty receptors while the picker advertises thirty thousand sequences.
    """
    if library is None or library.empty or "epitope" not in library.columns:
        return pd.DataFrame(
            columns=["antigen", "records", "distinct_beta", "paired_alpha"])

    frame = library
    if antigens is not None:
        frame = frame[frame["epitope"].isin(list(antigens))]

    mask = paired_alpha_mask(frame)
    frame = frame.assign(
        _paired=False if mask is None else mask.to_numpy())
    grouped = frame.groupby("epitope", dropna=False).agg(
        records=("epitope", "size"),
        distinct_beta=("cdr3", "nunique"),
        paired_alpha=("_paired", "sum"))
    grouped = grouped.reset_index().rename(columns={"epitope": "antigen"})
    grouped["paired_alpha"] = grouped["paired_alpha"].astype(int)
    if mask is None:
        # No α column at all: a zero here would read as "none were paired",
        # which is a measurement this library cannot make.
        grouped["paired_alpha"] = pd.NA
    return grouped.sort_values("records", ascending=False, ignore_index=True)


def records_for_json(frame):
    """
    Rows as dicts, with anything missing as None rather than NaN.

    Most of a real library is beta-only, so its alpha columns are empty — and
    NaN is not a JSON value. httpx refuses to encode it instead of emitting a
    bare NaN token, which surfaces as a failure to reach the backend rather
    than as a problem with the data.
    """
    return frame.astype(object).where(pd.notna(frame), None).to_dict(
        orient="records")


# Everything needed to fold or synthesise a receptor. A CDR3 alone is not a
# chain: the V and J genes supply the framework the CDR3 loop sits in.
CLONOTYPE_COLUMNS = ("v_beta", "j_beta", "cdr3_alpha", "v_alpha", "j_alpha")


def lookup_clonotype(library, cdr3_beta):
    """
    Find the full α/β annotation the library records for a β CDR3.

    Returns (clonotype, problem). A clonotype is only returned when every gene
    it needs is present in one row; otherwise the problem says what is missing.
    Nothing is defaulted — the α chain forms half the peptide-binding surface,
    so pairing a real β with a stand-in α produces a receptor that has never
    existed, and both the predicted structure and any construct built from it
    would describe that invented receptor rather than the clone in question.
    """
    if library is None or library.empty:
        return None, "No library is loaded, so no α chain can be looked up."

    missing_cols = [c for c in CLONOTYPE_COLUMNS if c not in library.columns]
    if missing_cols:
        return None, (
            f"This library records no {', '.join(missing_cols)} column"
            f"{'s' if len(missing_cols) > 1 else ''}, so it cannot say which α "
            f"chain pairs with a β clone. Rebuild the local database with "
            f"`python -m src.data_loader`, or supply the α chain yourself.")

    rows = library[library["cdr3"].astype(str) == str(cdr3_beta)]
    if rows.empty:
        return None, (
            f"`{cdr3_beta}` is not in the training library, so its paired α "
            f"chain is unknown. Enter it manually if you have it.")

    complete = rows.dropna(subset=list(CLONOTYPE_COLUMNS))
    if complete.empty:
        return None, (
            f"`{cdr3_beta}` is in the library but was sequenced β-only — no "
            f"paired α chain was recorded for it. Most of VDJdb is bulk "
            f"sequencing, which reads one chain per cell; the α chain has to "
            f"come from single-cell data or be entered manually.")

    row = complete.iloc[0]
    return {"cdr3_beta": str(cdr3_beta),
            **{c: str(row[c]) for c in CLONOTYPE_COLUMNS}}, None


def _read_library_upload(library_file):
    """
    Read a user-supplied library, returning (frame, problem).

    Validated up front so a missing column surfaces here, next to the file
    picker, rather than as an opaque KeyError once training is under way.
    """
    try:
        library = pd.read_csv(library_file)
    except Exception as e:
        return None, f"Could not read the uploaded library: {e}"

    if library.empty:
        return None, "The uploaded library is empty."

    missing = [c for c in REQUIRED_LIBRARY_COLUMNS if c not in library.columns]
    if missing:
        return None, (
            f"The uploaded library is missing the "
            f"{', '.join(f'`{c}`' for c in missing)} column"
            f"{'s' if len(missing) > 1 else ''}. Found: "
            f"{', '.join(map(str, library.columns[:8]))}.")
    return library, None


def _small_demo_bundle():
    """
    The five-row toy library.

    Illustrative values, not data. It used to ship with a matching patient and
    healthy repertoire whose overlap with the library was the whole reason the
    ranking produced anything; those are gone, along with every other
    manufactured repertoire.
    """
    epitopes = ['MAGE-A4', 'EGFR', 'KRAS', 'NY-ESO-1', 'CONTROL']
    library_df = pd.DataFrame({
        'cdr3': ['CASSLGETQYF', 'CASSLAPGTTNEKLFF', 'CASSYSLGYTF', 'CAWGQGTLVTVSS', 'CASSLRGTEAFF'],
        'peptide': [ANTIGEN_PMHC[e][0] for e in epitopes],
        'epitope': epitopes,
        'antigen_gene': ['MAGEA4', 'EGFR', 'KRAS', 'NYESO1', 'NONE'],
        'mhc_allele': [ANTIGEN_PMHC[e][1] for e in epitopes],
        'v_beta': ['TRBV19', 'TRBV28', 'TRBV7-9', 'TRBV5-1', 'TRBV19'],
        'j_beta': ['TRBJ1-1', 'TRBJ2-1', 'TRBJ1-5', 'TRBJ1-1', 'TRBJ2-7'],
        'cdr3_alpha': ['CAVMDSNYQLIW', 'CAASGGSYIPTF', 'CAVNSGTYKYIF', 'CAVDSGTYKYIF', 'CAVMDSNYQLIW'],
        'v_alpha': ['TRAV12-1', 'TRAV1-1', 'TRAV21', 'TRAV38-1', 'TRAV12-1'],
        'j_alpha': ['TRAJ33', 'TRAJ1', 'TRAJ49', 'TRAJ49', 'TRAJ33']
    })
    return library_df


def load_data(library_source="synthetic", repertoire_source="upload",
              n_synth=1000, large_synthetic=False, library_file=None,
              patient_file=None, healthy_file=None, database_keys=None):
    """
    Assemble the training library and the two repertoires from chosen sources.

    `library_source` picks what the classifier trains on: a synthetic set, or
    a real one. `database_keys` chooses which public datasets make up that real
    library (see src/library_sources.py); the default is the merged build that
    `python -m src.data_loader` writes to disk, which is faster to read than
    re-merging the sources on every rerun.

    `repertoire_source` has one legal value, `"upload"`. Patient and healthy
    clone counts are measurements and the app no longer manufactures them; the
    parameter survives so the caller states what it is asking for rather than
    getting repertoires by omission.

    Nothing is substituted silently. Asking for repertoires without supplying
    files returns None for both and an explanation, rather than quietly
    generating stand-ins: ranking invented clones produces a plausible-looking
    table that means nothing, which is the failure this signature exists to
    prevent.
    """
    if library_source not in LIBRARY_SOURCES:
        raise ValueError(f"library_source must be one of {LIBRARY_SOURCES}")
    if repertoire_source not in REPERTOIRE_SOURCES:
        raise ValueError(f"repertoire_source must be one of {REPERTOIRE_SOURCES}")

    warnings = []

    if library_source == "synthetic":
        if large_synthetic:
            library = _synthetic_bundle(n_synth)
            origin = f"Synthetic — generated, {len(library):,} sequences"
        else:
            library = _small_demo_bundle()
            origin = "Synthetic — five-row demo set"
        # Carried as a warning rather than only as the overview banner, so the
        # caveat travels to the tab where the candidate table is read.
        warnings.append(f"**Synthetic data mode.** {SYNTHETIC_CAVEAT}")
        # No repertoires, so no candidate ranking. Scoring real clones against
        # a model trained on random strings is the one combination that reads
        # as a result while being pure noise, and refusing it here is cheaper
        # than disclaiming it on every table downstream.
        warnings.append(
            "**Candidate ranking is off in synthetic mode.** Expansion is a "
            "measurement, so it needs sequenced patient and healthy "
            "repertoires. Switch the library to a real database and upload "
            "both to rank candidates; training, specificity scoring, assembly "
            "and the structure tabs all work here without them.")
        return DataBundle(
            library=library, patient=None, healthy=None,
            library_origin=origin,
            repertoire_origin="None — synthetic mode does not rank candidates",
            warnings=warnings)

    # --- Real library: the local build, or one the user supplies ---
    if library_source == "upload":
        if library_file is None:
            library = None
            library_origin = "Custom — no file chosen"
            warnings.append(
                "Choose a library CSV to upload. It needs `cdr3` and `epitope` "
                "columns at minimum; `peptide` and `mhc_allele` are also "
                "required for the affinity model.")
        else:
            library, problem = _read_library_upload(library_file)
            if problem:
                library = None
                library_origin = "Custom — unusable"
                warnings.append(problem)
            else:
                library_origin = (f"Custom upload — "
                                  f"{describe_library_size(library)}")
                missing = [c for c in AFFINITY_LIBRARY_COLUMNS
                           if c not in library.columns]
                if missing:
                    warnings.append(
                        f"The uploaded library has no {', '.join(missing)} "
                        f"column, so the specificity model will train but the "
                        f"affinity model cannot.")
    elif database_keys:
        # Sources chosen explicitly: merge them now rather than reading the
        # prebuilt file, which was merged from whatever was on disk that day.
        library, report = _selected_database(tuple(database_keys))
        loaded = [r for r in report if r["ok"]]
        library_origin = (
            f"Public databases — {', '.join(r['label'] for r in loaded)}, "
            f"{describe_library_size(library)}" if loaded else
            "Public databases — none could be loaded")
        # A source that failed is named. Assembling a library from four
        # datasets of which two silently failed looks identical to assembling
        # it from four, and the difference is what the model trains on.
        for entry in report:
            if not entry["ok"]:
                warnings.append(
                    f"**{entry['label']} was not loaded.** {entry['message']}")
        if library.empty:
            library = None
    elif os.path.exists(REAL_LIBRARY_PATH):
        library = _read_csv(REAL_LIBRARY_PATH)
        library_origin = (f"Local database — VDJdb + McPAS, "
                          f"{describe_library_size(library)}")
    else:
        library = None
        library_origin = "Local database — not built"
        warnings.append(
            f"No library found at {REAL_LIBRARY_PATH}. Build one with "
            f"`python -m src.data_loader`, which downloads and merges VDJdb "
            f"and McPAS-TCR, or upload your own CSV instead.")

    # Both files or neither. One of the two is not half a comparison — an
    # expansion index needs a numerator and a denominator that were both
    # counted — so a lone upload is refused rather than paired with a stand-in.
    if patient_file is not None and healthy_file is not None:
        patient = pd.read_csv(patient_file)
        healthy = pd.read_csv(healthy_file)
        repertoire_origin = "Uploaded patient and healthy repertoires"
    else:
        patient = healthy = None
        repertoire_origin = "Not supplied"
        warnings.append(
            "Upload both a patient and a healthy repertoire (CSV with `cdr3` "
            "and `count` columns) to rank candidates. Everything else — "
            "training, specificity and affinity scoring, assembly, structure "
            "— works without them.")

    return DataBundle(
        library=library, patient=patient, healthy=healthy,
        library_origin=library_origin, repertoire_origin=repertoire_origin,
        warnings=warnings)
