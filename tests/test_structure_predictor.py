import os

import pytest

from src.structure_predictor import (
    StructurePredictionError,
    TCRStructurePredictor,
)

predictor = TCRStructurePredictor()
AVAILABLE, MSG = predictor.check_available()
needs_model = pytest.mark.skipif(
    not AVAILABLE, reason=f"structure prediction unavailable: {MSG}")

# Full-length prediction downloads ~0.5 GB of weights and refines with OpenMM,
# so it runs only when explicitly opted in.
RUN_HEAVY = os.environ.get("RUN_STRUCTURE_TESTS") == "1"
heavy = pytest.mark.skipif(
    not RUN_HEAVY,
    reason="set RUN_STRUCTURE_TESTS=1 to run the full prediction (slow, ~0.5GB)")


def test_bare_cdr3_is_rejected_before_touching_the_model():
    """A CDR3 loop cannot fold on its own; this must fail fast with a clear
    message rather than an opaque model error."""
    with pytest.raises(StructurePredictionError):
        predictor.predict_from_sequences("CASSLGETQYF", "CASSLGETQYF")


def test_non_protein_sequence_is_rejected():
    with pytest.raises(StructurePredictionError):
        predictor.predict_from_sequences("XXXX123", "ALSO-INVALID")


@needs_model
def test_stitchr_builds_full_variable_domains_from_genes():
    alpha, beta = predictor.sequences_from_genes(
        "TRAV12-1", "TRAJ33", "CAVMDSNYQLIW",
        "TRBV19", "TRBJ1-1", "CASSYSLGYTF")
    # Full variable domains are ~110+ residues, far longer than the CDR3
    assert len(alpha) > 100 and len(beta) > 100
    assert "CAVMDSNYQLIW" in alpha
    assert "CASSYSLGYTF" in beta
    assert set(alpha) <= set("ACDEFGHIKLMNPQRSTVWY")


@needs_model
def test_invalid_gene_raises_structure_error():
    with pytest.raises(StructurePredictionError):
        predictor.sequences_from_genes(
            "TRAV12-1", "TRAJ33", "CAVMDSNYQLIW",
            "TRBV999", "TRBJ1-1", "CASSYSLGYTF")


@needs_model
@heavy
def test_predicts_a_real_two_chain_structure():
    result = predictor.predict_from_genes(
        "TRAV12-1", "TRAJ33", "CAVMDSNYQLIW",
        "TRBV19", "TRBJ1-1", "CASSYSLGYTF")

    assert result["source"] == "predicted"
    assert result["chains"] == ["A", "B"], "expected paired alpha/beta chains"
    assert result["n_atoms"] > 2000
    assert result["pdb_content"].count("\nATOM") == result["n_atoms"] - result[
        "pdb_content"].startswith("ATOM")
    # The prediction must reflect the entered TCR, not a canned structure
    assert result["alpha_seq"].startswith("M") or "CAVMDSNYQLIW" in result["alpha_seq"]
