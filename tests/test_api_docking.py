"""The structure endpoint's refinement branch, and how it fails.

Pose refinement is optional, slow and dependent on a force field stack that may
not be installed. What the endpoint must guarantee is that none of that can
cost the caller the thing they actually asked for: a request that fails to
refine still returns the predicted TCR and the assembled complex, with the
reason named. The tests here drive the branch with stubs, because exercising it
for real needs TCRBuilder2's weights and a minute of minimisation.
"""
import pytest
from fastapi.testclient import TestClient

import main_api
from src.docking import DockingError

client = TestClient(main_api.app)

PREDICTED = {"pdb_content": "ATOM\n", "n_atoms": 1, "chains": ["A", "B"],
             "alpha_len": 110, "beta_len": 115, "source": "predicted",
             "method": "stub"}


class _StubPredictor:
    def check_available(self):
        return True, "stubbed"

    def predict_from_sequences(self, alpha_seq, beta_seq):
        return dict(PREDICTED)


@pytest.fixture
def stub_predictor(monkeypatch):
    monkeypatch.setattr(main_api, "STRUCTURE_PREDICTOR", _StubPredictor())


def _request(**extra):
    return client.post("/api/v1/predict/structure", json={
        "alpha_seq": "ACDEFGHIKL", "beta_seq": "ACDEFGHIKL",
        "peptide": "GILGFVFTL", "hla_allele": "HLA-A*02:01", **extra})


def test_refinement_is_off_unless_asked_for(stub_predictor, monkeypatch):
    """It costs minutes, so it must never happen by default."""
    monkeypatch.setattr(main_api, "build_complex",
                        lambda *a, **k: {"pdb_content": "ATOM\n"})
    called = []
    monkeypatch.setattr(main_api, "refine_docking",
                        lambda *a, **k: called.append(a) or {})
    body = _request(include_pmhc=True).json()
    assert not called
    assert "docking" not in body


def test_refinement_result_is_returned_and_settings_forwarded(
        stub_predictor, monkeypatch):
    monkeypatch.setattr(main_api, "build_complex",
                        lambda *a, **k: {"pdb_content": "ATOM\n"})
    seen = {}

    def _refine(complex_result, n_poses=8):
        seen.update(complex_result=complex_result, n_poses=n_poses)
        return {"interaction_energy": -42.0}

    monkeypatch.setattr(main_api, "refine_docking", _refine)
    body = _request(include_pmhc=True, refine_pose=True, n_poses=3).json()
    assert body["docking"]["interaction_energy"] == -42.0
    assert seen["n_poses"] == 3
    assert seen["complex_result"] is not None


def test_a_refinement_failure_does_not_cost_the_structure(
        stub_predictor, monkeypatch):
    """
    The TCR model and the assembled complex are valid whether or not the pose
    was refined, so a refinement failure has to degrade into a message beside
    them rather than a failed request.
    """
    monkeypatch.setattr(main_api, "build_complex",
                        lambda *a, **k: {"pdb_content": "ATOM\n"})

    def _fail(*args, **kwargs):
        raise DockingError("OpenMM is not installed.")

    monkeypatch.setattr(main_api, "refine_docking", _fail)
    resp = _request(include_pmhc=True, refine_pose=True)
    assert resp.status_code == 200
    body = resp.json()
    assert body["pdb_content"] == PREDICTED["pdb_content"]
    assert body["complex"]
    assert "OpenMM" in body["docking_error"]
    assert "docking" not in body


def test_refining_without_a_complex_says_what_is_missing(
        stub_predictor, monkeypatch):
    """
    There is nothing to refine without a pMHC, and the reason the pMHC is
    absent is the useful half of the message — so it is carried through rather
    than replaced by a generic complaint.
    """
    def _no_complex(*args, **kwargs):
        raise main_api.ComplexBuildError("no template for that groove")

    monkeypatch.setattr(main_api, "build_complex", _no_complex)
    body = _request(include_pmhc=True, refine_pose=True).json()
    assert "docking" not in body
    assert "no template for that groove" in body["docking_error"]


def test_status_reports_whether_refinement_can_run():
    body = client.get("/").json()
    assert "docking_available" in body
    assert isinstance(body["docking_available"], bool)
    assert body["docking_message"]
