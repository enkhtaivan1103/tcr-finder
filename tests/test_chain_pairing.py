"""Both chains, or an honest blank.

The app ranks CDR3β because bulk sequencing reads one chain per cell, but a
receptor is two. These tests pin the two ways an α is allowed to appear — read
off a single-cell record, or carried by a receptor that was retrieved whole —
and pin the refusal of the third: deriving one from a similar β.
"""
import pandas as pd
import pytest

from src.chain_pairing import (
    OBSERVED,
    UNKNOWN,
    attach_alpha,
    paired_receptors,
    receptors_for_pmhc,
)


def _library():
    return pd.DataFrame({
        "cdr3": ["CASSYSLGYTF", "CASSLGETQYF", "CASSIRSSYEQYF"],
        "v_beta": ["TRBV19*01", "TRBV27*01", None],
        "j_beta": ["TRBJ1-1*01", "TRBJ2-5*01", None],
        "cdr3_alpha": ["CAVMDSNYQLIW", "CAVSTGFQKLVF", None],
        "v_alpha": ["TRAV12-1*01", "TRAV12-2*01", None],
        "j_alpha": ["TRAJ33*01", "TRAJ8*01", None],
        "peptide": ["GILGFVFTL", "RAKFKQLL", "GILGFVFTL"],
        "mhc_allele": ["HLA-A*02:01", "HLA-B*08:01", "HLA-A*02:01"],
        "epitope": ["M1", "BZLF1", "M1"],
    })


def test_only_complete_receptors_are_offered():
    receptors = paired_receptors(_library())

    assert receptors["cdr3"].tolist() == ["CASSYSLGYTF", "CASSLGETQYF"]
    assert receptors["cdr3_alpha"].notna().all()


def test_a_receptor_missing_its_genes_can_still_be_scored():
    """Folding and synthesis need V and J; scoring needs only the CDR3 loops,
    so a receptor with both CDR3s is usable for ranking."""
    library = _library()
    library.loc[0, "v_alpha"] = None

    assert len(paired_receptors(library, require_genes=True)) == 1
    assert len(paired_receptors(library, require_genes=False)) == 2


def test_attach_alpha_fills_observed_pairings_and_marks_the_rest_unknown():
    ranked = pd.DataFrame({"cdr3": ["CASSYSLGYTF", "CASSNEVERSEENF"],
                           "expansion_index": [12.0, 3.0]})
    out = attach_alpha(ranked, _library())

    assert out.loc[0, "cdr3_alpha"] == "CAVMDSNYQLIW"
    assert out.loc[0, "alpha_source"] == OBSERVED
    assert pd.isna(out.loc[1, "cdr3_alpha"])
    assert out.loc[1, "alpha_source"] == UNKNOWN
    # The ranking itself must survive untouched.
    assert out["expansion_index"].tolist() == [12.0, 3.0]


def test_an_alpha_is_never_borrowed_from_a_similar_beta():
    """CASSYSLGYTF and CASSYSLGYTY differ by one residue. In VDJdb such pairs
    share an α 0.04% of the time, so borrowing one would be noise dressed as a
    prediction."""
    ranked = pd.DataFrame({"cdr3": ["CASSYSLGYTY"]})
    out = attach_alpha(ranked, _library())

    assert pd.isna(out.loc[0, "cdr3_alpha"])
    assert out.loc[0, "alpha_source"] == UNKNOWN


def test_multiple_recorded_alphas_pick_the_commonest_and_say_how_many():
    library = pd.concat([_library(), _library().head(1).assign(
        cdr3_alpha="CAVOTHERALPHAF")], ignore_index=True)
    library = pd.concat([library, library.head(1)], ignore_index=True)

    out = attach_alpha(pd.DataFrame({"cdr3": ["CASSYSLGYTF"]}), library)
    assert out.loc[0, "cdr3_alpha"] == "CAVMDSNYQLIW"
    assert out.loc[0, "n_alpha_observed"] == 2


def test_a_library_with_no_alpha_column_yields_unknown_not_an_error():
    ranked = pd.DataFrame({"cdr3": ["CASSYSLGYTF"]})
    out = attach_alpha(ranked, pd.DataFrame({"cdr3": ["CASSYSLGYTF"]}))

    assert out.loc[0, "alpha_source"] == UNKNOWN
    assert "cdr3_alpha" in out.columns


class TestReceptorRetrieval:
    def test_known_binders_are_flagged_not_hidden(self):
        """Everything in the library binds something; a receptor recorded
        against the requested peptide is recall of the training set, and a
        results table that does not say so reads it as a discovery."""
        pool = receptors_for_pmhc(_library(), peptide="GILGFVFTL",
                                  hla="HLA-A*02:01")

        flags = dict(zip(pool["cdr3"], pool["known_binder"]))
        assert flags["CASSYSLGYTF"] is True or flags["CASSYSLGYTF"]
        assert not flags["CASSLGETQYF"]

    def test_a_receptor_appears_once_however_often_it_was_deposited(self):
        library = pd.concat([_library(), _library()], ignore_index=True)
        pool = receptors_for_pmhc(library, peptide="GILGFVFTL",
                                  hla="HLA-A*02:01")

        assert len(pool) == len(pool.drop_duplicates(["cdr3", "cdr3_alpha"]))

    def test_the_pool_keeps_room_for_candidates_not_just_known_binders(self):
        """A pool made entirely of known binders turns the ranking into recall
        of the training set and leaves nothing to predict."""
        library = pd.concat([
            _library().head(1).assign(cdr3=f"CASSKNOWN{i}F",
                                      cdr3_alpha=f"CAVKNOWN{i}F")
            for i in range(40)
        ] + [
            _library().head(1).assign(cdr3=f"CASSOTHER{i}F",
                                      cdr3_alpha=f"CAVOTHER{i}F",
                                      peptide="NLVPMVATV")
            for i in range(40)
        ], ignore_index=True)

        pool = receptors_for_pmhc(library, peptide="GILGFVFTL",
                                  hla="HLA-A*02:01", limit=20)
        assert len(pool) == 20
        assert 0 < int(pool["known_binder"].sum()) < 20

    def test_an_empty_library_returns_nothing_rather_than_raising(self):
        assert receptors_for_pmhc(pd.DataFrame()).empty
        assert paired_receptors(None).empty
