"""Which model answered, and does the API say so.

The β-only and paired α/β models are trained on different rows and answer
different questions, so a probability from one is not comparable with a
probability from the other. The endpoint therefore has to route by what was
supplied and name the model it used — an unlabelled number invites exactly that
comparison.
"""
import pytest
from fastapi.testclient import TestClient

import main_api
from src.app_helpers import records_for_json
from tests.test_models import make_library, make_paired_library

client = TestClient(main_api.app)


@pytest.fixture(autouse=True)
def _clear_registry():
    main_api.MODELS.update({"clf": None, "aff": None, "aff_paired": None,
                            "antigens": [], "metrics": {}})
    yield


def _train(library, **extra):
    payload = {
        # Same encoding the client uses: a beta-only row leaves NaN in the
        # alpha columns, which is not a JSON value.
        "library_data": records_for_json(library),
        "target_antigens": sorted(library["epitope"].unique()),
        "n_estimators": 10,
        **extra,
    }
    resp = client.post("/api/v1/train", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def _score(**extra):
    resp = client.post("/api/v1/predict/affinity", json={
        "tcr": "CASSLGETQYF", "peptide": "GVYDGREHTV",
        "hla": "HLA-A*02:01", **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_a_paired_library_trains_both_models():
    data = _train(make_paired_library())

    assert data["affinity_metrics"]["chains"] == "β only"
    assert data["paired_affinity_metrics"]["chains"] == "paired α/β"
    assert data["paired_affinity_error"] is None
    assert client.get("/").json()["paired_affinity_trained"] is True


def test_supplying_an_alpha_routes_to_the_paired_model():
    _train(make_paired_library())

    paired = _score(cdr3_alpha="CAVNTPPFYF")
    assert paired["used_alpha"] is True
    assert paired["chains"] == "paired α/β"

    beta = _score()
    assert beta["used_alpha"] is False
    assert beta["chains"] == "β only"
    assert "α/β model" in beta["note"]


def test_a_beta_only_library_trains_one_model_and_says_why():
    data = _train(make_library())

    assert data["affinity_metrics"] is not None
    assert data["paired_affinity_metrics"] is None
    assert "cdr3_alpha" in data["paired_affinity_error"]
    assert client.get("/").json()["paired_affinity_trained"] is False


def test_an_alpha_with_no_paired_model_is_reported_not_silently_dropped():
    """Scoring still works, but the caller must not believe the α was used."""
    _train(make_library())

    scored = _score(cdr3_alpha="CAVNTPPFYF")
    assert scored["used_alpha"] is False
    assert scored["chains"] == "β only"
    assert "not used" in scored["note"]


def test_too_few_paired_rows_declines_rather_than_reporting_thin_metrics():
    library = make_paired_library()
    library.loc[library.index[10:], "cdr3_alpha"] = None
    data = _train(library)

    assert data["paired_affinity_metrics"] is None
    assert str(main_api.MIN_PAIRED_ROWS) in data["paired_affinity_error"]
    assert "β-only" in data["paired_affinity_error"]


def test_paired_metrics_state_how_much_of_the_library_they_speak_for():
    """The predictor only sees paired rows, so it cannot report the ratio that
    matters: a model trained on a third of the clones describes a third of
    them, and an AUC without that context reads as covering everything."""
    library = make_paired_library()
    library.loc[library.index[:60], "cdr3_alpha"] = None
    data = _train(library)

    pm = data["paired_affinity_metrics"]
    assert pm["n_rows_available"] == len(library)
    assert pm["n_rows_paired"] == len(library) - 60


class TestReceptorPrediction:
    """`/predict/receptors` answers 'which TCRs bind this pMHC' with both
    chains. The α is never generated — each candidate is a pairing that was
    sequenced from one cell — so the endpoint's job is to rank whole receptors
    and to be honest about which of them it was trained on."""

    def _predict(self, **extra):
        resp = client.post("/api/v1/predict/receptors", json={
            "peptide": "GVYDGREHTV", "hla": "HLA-A*02:01", **extra})
        return resp

    def test_every_candidate_carries_both_chains(self):
        _train(make_paired_library())
        data = self._predict(top_n=10).json()

        assert data["chains"] == "paired α/β"
        assert len(data["receptors"]) == 10
        for row in data["receptors"]:
            assert row["cdr3"] and row["cdr3_alpha"]
            assert 0.0 <= row["binding_probability"] <= 1.0

    def test_results_are_ranked_by_predicted_binding(self):
        _train(make_paired_library())
        probs = [r["binding_probability"]
                 for r in self._predict(top_n=15).json()["receptors"]]

        assert probs == sorted(probs, reverse=True)

    def test_receptors_the_model_trained_on_are_flagged(self):
        """Otherwise the top of the table is memorised training rows presented
        as predictions."""
        _train(make_paired_library())
        data = self._predict(top_n=20).json()

        assert "known_binder" in data["receptors"][0]
        assert data["n_known_binders_in_pool"] > 0

    def test_a_beta_only_library_cannot_rank_receptors_and_says_why(self):
        _train(make_library())
        resp = self._predict()

        assert resp.status_code == 400
        assert "paired α/β model" in resp.json()["detail"]

    def test_an_unusable_allele_is_refused_rather_than_scored(self):
        _train(make_paired_library())
        resp = self._predict(hla="HLA-DQA1*05:01")

        assert resp.status_code == 400

    def test_a_receptor_missing_a_v_gene_still_comes_back(self):
        """
        A real library calls the V and J genes for most receptors and not all
        of them — VDJdb leaves them blank, or records an ambiguous set.

        The response has to carry those rows with the gene absent. NaN is not a
        JSON value, and the encoder rejects the whole payload rather than the
        one cell, so a single uncalled gene anywhere in the top N used to turn
        the entire ranking into a 500 with nothing on screen to say why.
        """
        library = make_paired_library().assign(
            v_beta="TRBV19*01", j_beta="TRBJ2-7*01",
            v_alpha="TRAV27*01", j_alpha="TRAJ42*01")
        library.loc[library.index[:5], "v_alpha"] = None
        _train(library)

        resp = self._predict(top_n=25, pool_size=200)
        assert resp.status_code == 200, resp.text

        rows = resp.json()["receptors"]
        assert rows
        assert all(row["cdr3"] and row["cdr3_alpha"] for row in rows)
        # Present as None, not dropped and not filled in with a plausible gene.
        assert all(row["v_alpha"] is None or row["v_alpha"].startswith("TRAV")
                   for row in rows)


def test_ranked_candidates_come_back_as_receptors_where_the_pairing_is_known():
    """Candidate ranking runs on β because that is what a repertoire carries.
    The α the library observed is attached afterwards, and clones without one
    are marked unknown rather than left to look like whole receptors."""
    library = make_paired_library()
    library.loc[library.index[:30], "cdr3_alpha"] = None
    _train(library)

    known = library.dropna(subset=["cdr3_alpha"])["cdr3"].head(5).tolist()
    unpaired = library[library["cdr3_alpha"].isna()]["cdr3"].head(5).tolist()
    resp = client.post("/api/v1/analyze", json={
        "patient_data": [{"cdr3": c, "count": 100}
                         for c in known + unpaired],
        "healthy_data": [{"cdr3": c, "count": 1} for c in known + unpaired],
    })
    assert resp.status_code == 200, resp.text

    rows = {r["cdr3"]: r for r in resp.json()}
    assert all("alpha_source" in r for r in rows.values())
    assert any(r["alpha_source"] == "observed" for r in rows.values())
    for cdr3 in unpaired:
        # The same β may also appear on a paired row; only assert on clones
        # that carry no pairing anywhere in the library.
        if cdr3 not in set(library.dropna(subset=["cdr3_alpha"])["cdr3"]):
            assert rows[cdr3]["alpha_source"] == "unknown"
            assert rows[cdr3]["cdr3_alpha"] is None
