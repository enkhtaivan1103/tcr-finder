from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.affinity_predictor import TCRAffinityPredictor
from src.classifier import TCRClassifier
from src.hla_data import UnknownAlleleError
from src.preprocessor import TCRPreprocessor
from src.repertoire_analyzer import RepertoireAnalyzer
from src.structure_predictor import (
    StructurePredictionError,
    TCRStructurePredictor,
)
from src.tcr_assembler import StitchrError, TCRAssembler

app = FastAPI(title="TCR Sequence Finder API", version="1.2.0")

# Global instances in memory (simulating a backend model registry)
MODELS = {
    "clf": None,
    "aff": None,
    "antigens": [],
    "metrics": {},
}

# Structure prediction loads ~0.5 GB of weights on first use, so keep one
# instance alive across requests rather than rebuilding it each call.
STRUCTURE_PREDICTOR = TCRStructurePredictor()


# --- Pydantic Schemas ---
class TrainRequest(BaseModel):
    library_data: List[Dict[str, Any]]
    target_antigens: List[str]
    n_estimators: int = 100
    test_size: float = 0.2
    feat_method: str = "blosum62"
    group_mode: str = "cdr3"
    # CDR3s from an unrelated repertoire, used as non-binders when training the
    # affinity model. Without these, negatives must be shuffled from within the
    # library itself, which is unreliable when one epitope dominates it.
    background_cdr3: Optional[List[str]] = None


class AnalyzeRequest(BaseModel):
    patient_data: List[Dict[str, Any]]
    healthy_data: List[Dict[str, Any]]
    target_antigen: Optional[str] = None


class AffinityRequest(BaseModel):
    tcr: str
    peptide: str
    hla: str
    feat_method: str = "blosum62"


class AssembleRequest(BaseModel):
    v_alpha: str
    j_alpha: str
    cdr3_alpha: str
    v_beta: str
    j_beta: str
    cdr3_beta: str
    linker: str = "T2A"
    add_kozak: bool = True
    add_stop: bool = True


class StructureRequest(BaseModel):
    # Provide either V/J/CDR3 genes for both chains, or full-length alpha/beta
    # protein sequences directly. Genes are translated with stitchr.
    v_alpha: Optional[str] = None
    j_alpha: Optional[str] = None
    cdr3_alpha: Optional[str] = None
    v_beta: Optional[str] = None
    j_beta: Optional[str] = None
    cdr3_beta: Optional[str] = None
    alpha_seq: Optional[str] = None
    beta_seq: Optional[str] = None


# --- Endpoints ---
@app.get("/")
def read_root():
    ok, msg = TCRAssembler().check_available()
    struct_ok, struct_msg = STRUCTURE_PREDICTOR.check_available()
    return {
        "status": "online",
        "model_trained": MODELS["clf"] is not None,
        "affinity_trained": MODELS["aff"] is not None,
        "antigens": MODELS["antigens"],
        "stitchr_available": ok,
        "stitchr_message": msg,
        "structure_available": struct_ok,
        "structure_message": struct_msg,
    }


@app.post("/api/v1/train")
def train_models(req: TrainRequest):
    df_lib = pd.DataFrame(req.library_data)
    if df_lib.empty:
        raise HTTPException(status_code=400, detail="Library data is empty.")

    df_filtered = df_lib[df_lib["epitope"].isin(req.target_antigens)].copy()
    if df_filtered.empty:
        raise HTTPException(
            status_code=400, detail="No matching data found for selected antigens.")

    lib_cleaned = TCRPreprocessor().clean_sequences(df_filtered)
    if lib_cleaned.empty:
        raise HTTPException(
            status_code=400,
            detail="No sequences survived cleaning (invalid residues or lengths).")

    try:
        clf = TCRClassifier(n_estimators=req.n_estimators)
        antigens, metrics = clf.train(
            lib_cleaned, method=req.feat_method,
            test_size=req.test_size, group_mode=req.group_mode,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Specificity training failed: {e}")

    affinity_metrics = None
    affinity_error = None
    aff = None
    try:
        aff = TCRAffinityPredictor(n_estimators=req.n_estimators)
        train_df = (lib_cleaned.sample(10000, random_state=42)
                    if len(lib_cleaned) > 10000 else lib_cleaned)
        affinity_metrics = aff.train_on_library(
            train_df, method=req.feat_method, test_size=req.test_size,
            background_cdr3s=req.background_cdr3)
    except Exception as e:
        # The specificity model is still usable without the affinity model, so
        # report the failure instead of discarding a successful training run.
        aff = None
        affinity_error = str(e)

    MODELS["clf"] = clf
    MODELS["aff"] = aff
    MODELS["antigens"] = list(antigens)
    MODELS["metrics"] = metrics

    return {
        "status": "success",
        "metrics": metrics,
        "affinity_metrics": affinity_metrics,
        "affinity_error": affinity_error,
        "antigens": list(antigens),
    }


@app.post("/api/v1/analyze")
def analyze_repertoires(req: AnalyzeRequest):
    if MODELS["clf"] is None:
        raise HTTPException(
            status_code=400, detail="Models must be trained before running analysis.")

    pat_df = pd.DataFrame(req.patient_data)
    hel_df = pd.DataFrame(req.healthy_data)
    if pat_df.empty or hel_df.empty:
        raise HTTPException(
            status_code=400, detail="Repertoire datasets cannot be empty.")

    try:
        analyzer = RepertoireAnalyzer(classifier=MODELS["clf"])
        results = analyzer.identify_active_tcrs(
            pat_df, hel_df, target_antigen=req.target_antigen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    return results.replace({float("nan"): None}).to_dict(orient="records")


@app.post("/api/v1/predict/affinity")
def predict_affinity(req: AffinityRequest):
    if MODELS["aff"] is None:
        raise HTTPException(
            status_code=400, detail="Affinity model must be trained first.")

    try:
        score = MODELS["aff"].predict_affinity(
            req.tcr, req.peptide, req.hla, method=req.feat_method)
    except UnknownAlleleError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if score is None:
        raise HTTPException(
            status_code=400,
            detail=f"No class I pseudo-sequence available for HLA '{req.hla}'.")
    return {"binding_probability": float(score)}


@app.post("/api/v1/assemble")
def assemble_tcr(req: AssembleRequest):
    assembler = TCRAssembler()
    ok, msg = assembler.check_available()
    if not ok:
        raise HTTPException(status_code=503, detail=msg)

    try:
        return assembler.assemble_full_construct(
            v_alpha=req.v_alpha, j_alpha=req.j_alpha, cdr3_alpha=req.cdr3_alpha,
            v_beta=req.v_beta, j_beta=req.j_beta, cdr3_beta=req.cdr3_beta,
            linker=req.linker, add_kozak=req.add_kozak, add_stop=req.add_stop,
        )
    except StitchrError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assembly failed: {e}")


@app.post("/api/v1/predict/structure")
def predict_structure(req: StructureRequest):
    """
    Predict a 3D structure for the given TCR with TCRBuilder2.

    Unlike /tcr_structure, this models the actual entered TCR. It requires full
    variable domains, so either paired alpha/beta sequences or V/J/CDR3 gene
    annotations for both chains must be supplied. Peptide and HLA are not
    modelled and no docking is performed.
    """
    ok, msg = STRUCTURE_PREDICTOR.check_available()
    if not ok:
        raise HTTPException(status_code=503, detail=msg)

    have_genes = all([req.v_alpha, req.j_alpha, req.cdr3_alpha,
                      req.v_beta, req.j_beta, req.cdr3_beta])
    have_seqs = bool(req.alpha_seq and req.beta_seq)
    if not (have_genes or have_seqs):
        raise HTTPException(
            status_code=400,
            detail="Provide paired alpha/beta sequences, or V/J/CDR3 gene "
                   "annotations for both chains. A CDR3 alone is not enough — "
                   "the full variable domain is required.")

    try:
        if have_seqs:
            result = STRUCTURE_PREDICTOR.predict_from_sequences(
                req.alpha_seq, req.beta_seq)
        else:
            result = STRUCTURE_PREDICTOR.predict_from_genes(
                req.v_alpha, req.j_alpha, req.cdr3_alpha,
                req.v_beta, req.j_beta, req.cdr3_beta)
    except StructurePredictionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Structure prediction failed: {e}")

    return result


@app.get("/api/v1/tcr_structure/{pdb_id}")
def get_tcr_structure(pdb_id: str):
    """
    Fetch a PDB structure from RCSB for visualisation.

    This returns an experimentally solved reference complex, not a model of the
    queried TCR; callers should present it as illustrative only.
    """
    if not pdb_id.isalnum() or len(pdb_id) != 4:
        raise HTTPException(
            status_code=400, detail=f"'{pdb_id}' is not a valid 4-character PDB ID.")

    try:
        resp = requests.get(
            f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", timeout=30)
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Could not reach RCSB: {e}")

    if resp.status_code != 200:
        raise HTTPException(
            status_code=404, detail=f"PDB structure '{pdb_id}' not found.")

    return {"pdb_id": pdb_id.upper(), "pdb_content": resp.text,
            "is_reference_structure": True}
