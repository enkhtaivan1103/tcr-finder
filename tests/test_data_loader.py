"""The alpha chain must survive the trip from the database to the library.

VDJdb stores the two chains of one cell as two rows sharing a complex.id. The
loader used to keep the beta row and discard the alpha one, which left the
alpha chain to be supplied downstream by a hardcoded default — so the structure
and the synthesis construct described a receptor that was never sequenced.
These tests pin the join, and pin the cases where no alpha may be produced.
"""
import pandas as pd

from src.data_loader import BETA_ONLY, PAIRED, TCRDataLoader


def _vdjdb_rows(rows):
    """Build a frame with VDJdb's column names from partial dicts.

    Columns named by no row are still present and empty, the way a real export
    carries them; a column a row does name is added, so a test can introduce
    one — species, say — without every other test growing it too.
    """
    columns = ["complex.id", "gene", "cdr3", "v.segm", "j.segm",
               "antigen.epitope", "antigen.gene", "mhc.a", "mhc.class"]
    columns += sorted({k for r in rows for k in r} - set(columns))
    return pd.DataFrame(
        [{c: r.get(c) for c in columns} for r in rows], columns=columns)


ALPHA = {"complex.id": "77", "gene": "TRA", "cdr3": "CAVMDSNYQLIW",
         "v.segm": "TRAV12-1*01", "j.segm": "TRAJ33*01",
         "antigen.epitope": "GILGFVFTL", "antigen.gene": "M1",
         "mhc.a": "HLA-A*02:01", "mhc.class": "MHCI"}
BETA = {**ALPHA, "gene": "TRB", "cdr3": "CASSYSLGYTF",
        "v.segm": "TRBV19*01", "j.segm": "TRBJ1-1*01"}


def test_paired_rows_are_joined_into_one_clonotype():
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([ALPHA, BETA]))

    assert len(out) == 1, "the pair is one receptor, not two library entries"
    row = out.iloc[0]
    assert row["cdr3"] == "CASSYSLGYTF", "beta still keys the record"
    assert row["cdr3_alpha"] == "CAVMDSNYQLIW"
    assert (row["v_alpha"], row["j_alpha"]) == ("TRAV12-1*01", "TRAJ33*01")
    assert (row["v_beta"], row["j_beta"]) == ("TRBV19*01", "TRBJ1-1*01")
    assert row["chain_pairing"] == PAIRED


def test_unpaired_beta_keeps_its_row_with_no_alpha_invented():
    """complex.id 0 means the partner chain was never sequenced. Dropping such
    rows would cost two thirds of VDJdb; filling them in would be fiction."""
    lone = {**BETA, "complex.id": "0"}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([lone]))

    assert len(out) == 1
    assert out.iloc[0]["chain_pairing"] == BETA_ONLY
    assert pd.isna(out.iloc[0]["cdr3_alpha"])
    assert pd.isna(out.iloc[0]["v_alpha"])


def test_alpha_from_a_different_cell_is_not_borrowed():
    """Two clonotypes, only one of them sequenced as a pair. The alpha of the
    first must not spill onto the second."""
    other_beta = {**BETA, "complex.id": "0", "cdr3": "CASSLGETQYF"}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([ALPHA, BETA, other_beta]))

    by_beta = out.set_index("cdr3")
    assert by_beta.loc["CASSYSLGYTF", "cdr3_alpha"] == "CAVMDSNYQLIW"
    assert pd.isna(by_beta.loc["CASSLGETQYF", "cdr3_alpha"])


def test_a_tra_row_repeating_the_beta_cdr3_is_rejected():
    """The loci recombine separately and cannot yield the same junction, so
    such a record is a deposition error. Folding it would model a beta sequence
    as the alpha chain."""
    bad_alpha = {**ALPHA, "cdr3": BETA["cdr3"]}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([bad_alpha, BETA]))

    assert out.iloc[0]["chain_pairing"] == BETA_ONLY
    assert pd.isna(out.iloc[0]["cdr3_alpha"])


def test_ambiguous_gene_assignments_are_dropped_not_guessed():
    """stitchr splices whichever germline it is handed. A candidate set has to
    become 'unknown', not a coin flip between two V genes."""
    ambiguous = {**ALPHA, "v.segm": "TRAV12-1*01,TRAV12-2*01"}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([ambiguous, BETA]))

    row = out.iloc[0]
    assert row["cdr3_alpha"] == "CAVMDSNYQLIW", "the CDR3 itself is unambiguous"
    assert pd.isna(row["v_alpha"])
    # Which means it cannot be assembled, and lookup_clonotype must say so.
    from src.app_helpers import lookup_clonotype
    clonotype, problem = lookup_clonotype(out, "CASSYSLGYTF")
    assert clonotype is None and problem


def test_merge_keeps_the_paired_copy_of_a_duplicated_pair(monkeypatch):
    """The same CDR3-peptide pair is often deposited twice, once from a
    single-cell study and once from bulk. Deduplication must not throw away the
    copy that carries the alpha chain."""
    loader = TCRDataLoader()
    paired = loader._pair_vdjdb(_vdjdb_rows([ALPHA, BETA]))
    unpaired = loader._pair_vdjdb(_vdjdb_rows([{**BETA, "complex.id": "0"}]))

    monkeypatch.setattr(loader, "load_vdjdb", lambda: unpaired)
    monkeypatch.setattr(loader, "load_mcpas", lambda: paired)
    merged = loader.get_merged_dataset()

    assert len(merged) == 1
    assert merged.iloc[0]["cdr3_alpha"] == "CAVMDSNYQLIW"


# --- Species ---------------------------------------------------------------
#
# Both databases ship mouse records — VDJdb macaque ones too — in the same file
# as the human ones. Everything downstream is human: stitchr is called with
# species HUMAN, and the HLA tables are human. A mouse CDR3 that reaches the
# library is spliced onto human germline genes the animal never carried, and
# the construct is reported like any other.


def test_non_human_vdjdb_records_are_dropped():
    mouse = {**BETA, "cdr3": "CASSMOUSEYF", "species": "MusMusculus"}
    human = {**BETA, "species": "HomoSapiens"}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([mouse, human]))

    assert list(out["cdr3"]) == ["CASSYSLGYTF"]


def test_an_unrecorded_species_is_not_assumed_to_be_human():
    """A blank species is unknown, and unknown cannot be read as the one
    species the rest of the pipeline is built for."""
    blank = {**BETA, "cdr3": "CASSUNKNOWNF", "species": None}
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([blank, {**BETA, "species": "HomoSapiens"}]))

    assert list(out["cdr3"]) == ["CASSYSLGYTF"]


def test_a_source_that_does_not_record_species_is_left_alone():
    """Absent column and blank value are different: a dataset that never
    records species has one declared where the source is, and filtering it on a
    column it does not have would empty it."""
    out = TCRDataLoader()._pair_vdjdb(_vdjdb_rows([ALPHA, BETA]))

    assert len(out) == 1, "the species filter must not eat a speciesless source"


def test_non_human_mcpas_records_are_dropped(tmp_path):
    pd.DataFrame({
        "Species": ["Human", "Mouse"],
        "CDR3.beta.aa": ["CASSYSLGYTF", "CASSMOUSEYF"],
        "CDR3.alpha.aa": ["CAVMDSNYQLIW", "CAVMOUSEIW"],
        "Epitope.peptide": ["GILGFVFTL", "SIINFEKL"],
        "Antigen.protein": ["M1", "OVA"],
        "MHC": ["HLA-A*02:01", "H2-Kb"],
        "TRBV": ["TRBV19", "TRBV13-2"],
        "TRBJ": ["TRBJ1-1", "TRBJ2-1"],
        "TRAV": ["TRAV12-1", "TRAV6"],
        "TRAJ": ["TRAJ33", "TRAJ26"],
    }).to_csv(tmp_path / "mcpas.csv", index=False)

    out = TCRDataLoader(data_dir=str(tmp_path)).load_mcpas()

    assert list(out["cdr3"]) == ["CASSYSLGYTF"]
    assert "H2-Kb" not in list(out["mhc_allele"]), (
        "a murine MHC in an HLA column would be scored as an allele")
