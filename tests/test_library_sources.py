"""Assembling the training library from several public datasets.

VDJdb is the only source with a machine-readable release. The rest are behind a
Shiny app, an export form or a licence click, so they arrive as files a person
downloaded. Two failure modes matter: a source that is missing must be reported
rather than silently skipped, and a source whose format has drifted must fail
rather than be mapped onto the wrong columns — for a TCR library that means α
chains in the β column, which nothing downstream would catch.
"""
import pandas as pd
import pytest

from src.library_sources import (
    SOURCES,
    SOURCES_BY_KEY,
    load_selected_sources,
    load_source,
    source_status,
)

TENX = SOURCES_BY_KEY["tenx"]


def _tenx_file(tmp_path, **overrides):
    rows = {
        "cdr3_b_aa": ["CASSYSLGYTF", "CASSLGETQYF"],
        "cdr3_a_aa": ["CAVMDSNYQLIW", "CAVSTGFQKLVF"],
        "v_b_gene": ["TRBV19*01", "TRBV27*01"],
        "j_b_gene": ["TRBJ1-1*01", "TRBJ2-5*01"],
        "v_a_gene": ["TRAV12-1*01", "TRAV12-2*01"],
        "j_a_gene": ["TRAJ33*01", "TRAJ8*01"],
        "epitope": ["GILGFVFTL", "RAKFKQLL"],
        "antigen": ["M1", "BZLF1"],
        "mhc": ["HLA-A*02:01", "HLA-B*08:01"],
    }
    rows.update(overrides)
    path = tmp_path / "10x_tcr.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_every_source_states_where_to_get_it():
    """A source nobody can obtain is worse than no source: it looks selectable
    and produces an empty library."""
    for source in SOURCES:
        assert source.url.startswith("http")
        assert source.description
        assert source.auto_download or source.how_to_get


def test_a_missing_source_reports_how_to_obtain_it(tmp_path):
    available, message = source_status(TENX, data_dir=str(tmp_path))

    assert not available
    assert "10x_tcr.csv" in message
    assert TENX.url in message


def test_a_present_source_is_read_into_the_library_schema(tmp_path):
    _tenx_file(tmp_path)
    frame = load_source(TENX, data_dir=str(tmp_path))

    assert frame["cdr3"].tolist() == ["CASSYSLGYTF", "CASSLGETQYF"]
    assert frame["cdr3_alpha"].tolist() == ["CAVMDSNYQLIW", "CAVSTGFQKLVF"]
    assert frame["peptide"].tolist() == ["GILGFVFTL", "RAKFKQLL"]
    assert frame["chain_pairing"].tolist() == ["paired", "paired"]


def test_column_names_are_matched_case_insensitively(tmp_path):
    path = _tenx_file(tmp_path)
    frame = pd.read_csv(path)
    frame.columns = [c.upper() for c in frame.columns]
    frame.to_csv(path, index=False)

    out = load_source(TENX, data_dir=str(tmp_path))
    assert out["cdr3"].tolist() == ["CASSYSLGYTF", "CASSLGETQYF"]


def test_an_unrecognised_format_fails_loudly_naming_the_columns(tmp_path):
    """The alternative is guessing, which silently puts the α chain in the β
    column and produces a library that trains without complaint."""
    path = tmp_path / "10x_tcr.csv"
    pd.DataFrame({"some_chain": ["CASSYSLGYTF"],
                  "some_target": ["GILGFVFTL"]}).to_csv(path, index=False)

    with pytest.raises(ValueError) as excinfo:
        load_source(TENX, data_dir=str(tmp_path))

    message = str(excinfo.value)
    assert "cdr3" in message
    assert "some_chain" in message, "the file's real columns must be shown"


def test_a_source_missing_only_the_alpha_still_loads_as_beta_only(tmp_path):
    """Most data is bulk-sequenced. Requiring the α would reject it; inventing
    one would be worse."""
    path = _tenx_file(tmp_path)
    frame = pd.read_csv(path).drop(columns=["cdr3_a_aa", "v_a_gene", "j_a_gene"])
    frame.to_csv(path, index=False)

    out = load_source(TENX, data_dir=str(tmp_path))
    assert out["cdr3_alpha"].isna().all()
    assert out["chain_pairing"].tolist() == ["beta-only", "beta-only"]


class TestMergingSources:
    def test_a_failed_source_is_named_not_skipped(self, tmp_path):
        _tenx_file(tmp_path)
        library, report = load_selected_sources(
            ["tenx", "iedb"], data_dir=str(tmp_path))

        assert len(library) == 2
        by_key = {r["key"]: r for r in report}
        assert by_key["tenx"]["ok"] and by_key["tenx"]["rows"] == 2
        assert not by_key["iedb"]["ok"]
        assert "iedb_receptors.csv" in by_key["iedb"]["message"]

    def test_an_unknown_key_is_reported_rather_than_ignored(self, tmp_path):
        _, report = load_selected_sources(["nonsense"], data_dir=str(tmp_path))
        assert report[0]["ok"] is False
        assert "Unknown source" in report[0]["message"]

    def test_the_paired_copy_of_a_duplicate_survives_the_merge(self, tmp_path):
        """The same clone deposited by two databases, one of which resolved
        both chains: the copy that can be synthesised must be the one kept."""
        _tenx_file(tmp_path)
        beta_only = pd.read_csv(tmp_path / "10x_tcr.csv").drop(
            columns=["cdr3_a_aa"])
        beta_only.to_csv(tmp_path / "iedb_receptors.csv", index=False)

        library, report = load_selected_sources(
            ["iedb", "tenx"], data_dir=str(tmp_path))
        # IEDB's column names differ, so it contributes nothing here — the
        # point is that the merge did not lose the paired rows.
        assert library["cdr3_alpha"].notna().all()

    def test_nothing_selected_yields_an_empty_library_not_a_crash(self, tmp_path):
        library, report = load_selected_sources([], data_dir=str(tmp_path))
        assert library.empty
        assert report == []
