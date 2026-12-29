from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.affinity_predictor import TCRAffinityPredictor
from src.chain_pairing import attach_alpha, paired_receptors, receptors_for_pmhc
from src.classifier import TCRClassifier
from src.complex_builder import ComplexBuildError, build_complex
from src.docking import DockingError, refine_docking
from src.docking import check_available as docking_available
from src.hla_data import UnknownAlleleError
from src.preprocessor import TCRPreprocessor
from src.repertoire_analyzer import RepertoireAnalyzer
from src.structure_predictor import (
    StructurePredictionError,
    TCRStructurePredictor,
)
from src.tcr_assembler import StitchrError, TCRAssembler

app = FastAPI(title="TCR Sequence Finder API", version="1.2.0")


def records_for_response(frame):
    """
    Rows as JSON-safe dicts, with anything missing as None rather than NaN.

    Most of a real library is incomplete somewhere — a V gene VDJdb never
    called, an alpha chain nobody sequenced — and NaN is not a JSON value, so a
    single missing cell makes the whole response fail to encode as a 500.

    `frame.where(frame.notna(), None)` looks like it does this and does not:
    `where` preserves each column's dtype, so a pandas string or float column
    takes None straight back to its own NA value and the NaN survives. Casting
    to object first is what makes the substitution stick.
    """
    return frame.astype(object).where(pd.notna(frame), None).to_dict(
        orient="records")

# Global instances in memory (simulating a backend model registry)
MODELS = {
    "clf": None,
    "aff": None,
    # The paired alpha/beta affinity model, trained alongside the beta-only one
    # on whichever rows carry an alpha chain. Kept separately rather than
    # replacing it: only paired clones can be scored by it, and most of a real
    # library is beta-only.
    "aff_paired": None,
    # Complete receptors from the training library, kept so a pMHC can be
    # answered with whole TCRs. The alpha chain cannot be derived from a beta
    # (see src/chain_pairing), so predicting a receptor means scoring ones that
    # were sequenced with both chains rather than assembling a new one.
    "receptors": None,
    "antigens": [],
    "metrics": {},
}

# Below this many paired rows a held-out split is meaningless and the model
# would report confident numbers from a handful of clonotypes.
MIN_PAIRED_ROWS = 50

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
    # Alpha chains for those same background receptors, matched positionally.
    # The paired model needs a whole receptor as a non-binder; without these it
    # falls back to shuffling receptors from within the library.
    background_alpha_cdr3: Optional[List[str]] = None
    # The specificity model's rejection class, which makes its probabilities
    # open-set: without it, `predict_proba` spreads a total of 1.0 across the
    # trained antigens and every sequence — including a non-binder — gets a
    # confident best antigen. Sent separately from `background_cdr3` because
    # these sequences are the ones the caller is *not* going to score: a clone
    # trained as background is then memorised as background. `app.py` sends the
    # healthy repertoire minus the patient's own clones. Falls back to
    # `background_cdr3` when omitted, and the model reports which it got.
    background_cdr3_specificity: Optional[List[str]] = None


class AnalyzeRequest(BaseModel):
    patient_data: List[Dict[str, Any]]
    healthy_data: List[Dict[str, Any]]
    target_antigen: Optional[str] = None
    # Clones below this read count are reported but not significance-tested:
    # they cannot reach significance at any depth and spend FDR power.
    min_count: int = RepertoireAnalyzer.MIN_COUNT
    # FDR level for the Benjamini-Hochberg correction across tested clones.
    fdr_alpha: float = RepertoireAnalyzer.FDR_ALPHA


class AffinityRequest(BaseModel):
    tcr: str
    peptide: str
    hla: str
    feat_method: str = "blosum62"
    # Supplying the paired alpha chain routes the request to the alpha/beta
    # model, which sees the half of the peptide interface the beta-only model
    # cannot. Omitting it is not an error — most clones have no alpha on
    # record — but the answer then comes from the less informed model.
    cdr3_alpha: Optional[str] = None


class SpecificityRequest(BaseModel):
    cdr3: List[str]


class ReceptorRequest(BaseModel):
    """Ask for whole receptors — both chains — predicted to bind a pMHC."""
    peptide: str
    hla: str
    feat_method: str = "blosum62"
    top_n: int = 25
    # How many receptors to score. The feature matrix is built in one block, so
    # this bounds memory as much as time.
    pool_size: int = 2000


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
    # Which constant regions to splice on. Wild-type human is the default
    # because it is what the construct has always been, but it is the option
    # that mispairs with the recipient cell's own TCR, so it is now a stated
    # choice. See TCRAssembler.CONSTANT_PRESETS.
    constant_preset: str = "human"
    # Kazusa codon-usage tables for the CDR3 junction back-translation, one per
    # chain. These do not recode the germline segments; `recode` does that.
    codon_usage_alpha: Optional[str] = None
    codon_usage_beta: Optional[str] = None
    # Enzymes the destination backbone uses. Supplying them turns a found site
    # from a note into a failure, and lets `recode` clear it.
    restriction_sites: Optional[Dict[str, str]] = None
    # Synonymous recoding to fix local GC, break direct repeats and remove the
    # restriction sites above. Off by default: it moves the construct away from
    # the germline sequence, which has to be a decision rather than a side
    # effect.
    recode: bool = False
    preserve_leading_codons: int = 0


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
    # Set include_pmhc to also place the predicted TCR onto a template
    # peptide-MHC. Requires both peptide and hla_allele.
    include_pmhc: bool = False
    peptide: Optional[str] = None
    hla_allele: Optional[str] = None
    # Set refine_pose to relax the assembled complex and score the interface it
    # settles into. Requires include_pmhc, and costs seconds to minutes: each
    # pose is an energy minimisation of the whole complex.
    refine_pose: bool = False
    n_poses: int = 8


# --- Endpoints ---
@app.get("/")
def read_root():
    ok, msg = TCRAssembler().check_available()
    struct_ok, struct_msg = STRUCTURE_PREDICTOR.check_available()
    dock_ok, dock_msg = docking_available()
    return {
        "status": "online",
        "model_trained": MODELS["clf"] is not None,
        "affinity_trained": MODELS["aff"] is not None,
        "paired_affinity_trained": MODELS["aff_paired"] is not None,
        "antigens": MODELS["antigens"],
        "stitchr_available": ok,
        "stitchr_message": msg,
        "structure_available": struct_ok,
        "structure_message": struct_msg,
        "docking_available": dock_ok,
        "docking_message": dock_msg,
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
            background_cdr3s=(req.background_cdr3_specificity
                              or req.background_cdr3),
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

    # The paired model is trained on the subset of rows that carry an alpha
    # chain — a different and smaller dataset, so it gets its own metrics
    # rather than being folded into the numbers above. It is an addition, never
    # a replacement: a beta-only clone still has to be scoreable.
    aff_paired, paired_metrics, paired_error = _train_paired_affinity(
        lib_cleaned, req)

    MODELS["clf"] = clf
    MODELS["aff"] = aff
    MODELS["aff_paired"] = aff_paired
    MODELS["receptors"] = paired_receptors(lib_cleaned, require_genes=False)
    MODELS["antigens"] = list(antigens)
    MODELS["metrics"] = metrics

    return {
        "status": "success",
        "metrics": metrics,
        "affinity_metrics": affinity_metrics,
        "affinity_error": affinity_error,
        "paired_affinity_metrics": paired_metrics,
        "paired_affinity_error": paired_error,
        "antigens": list(antigens),
    }


def _train_paired_affinity(lib_cleaned, req):
    """
    Train the alpha/beta affinity model, or explain why it was not trained.

    Returns (model, metrics, error). An error here is informational: the rest
    of the training run stands, and scoring falls back to the beta-only model.
    """
    if "cdr3_alpha" not in lib_cleaned.columns:
        return None, None, (
            "The library has no cdr3_alpha column, so no paired α/β model was "
            "trained. Rebuild the local database with "
            "`python -m src.data_loader` to carry the α chain across.")

    paired = lib_cleaned[lib_cleaned["cdr3_alpha"].notna()]
    if len(paired) < MIN_PAIRED_ROWS:
        return None, None, (
            f"Only {len(paired)} of {len(lib_cleaned)} rows carry a paired α "
            f"chain, below the {MIN_PAIRED_ROWS} needed to evaluate a model, "
            f"so no paired α/β model was trained. Scores come from the β-only "
            f"model. Select antigens with more single-cell data to change this.")

    try:
        model = TCRAffinityPredictor(n_estimators=req.n_estimators,
                                     use_alpha=True)
        train_df = (paired.sample(10000, random_state=42)
                    if len(paired) > 10000 else paired)
        paired_metrics = model.train_on_library(
            train_df, method=req.feat_method, test_size=req.test_size,
            background_cdr3s=req.background_cdr3,
            background_alpha_cdr3s=req.background_alpha_cdr3)
        # The predictor only ever saw paired rows, so it cannot report how much
        # of the library it is speaking for. That ratio is the point — a model
        # trained on a third of the rows describes a third of the clones.
        paired_metrics["n_rows_paired"] = int(len(paired))
        paired_metrics["n_rows_available"] = int(len(lib_cleaned))
        return model, paired_metrics, None
    except Exception as e:
        return None, None, str(e)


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
        analyzer = RepertoireAnalyzer(
            classifier=MODELS["clf"], min_count=req.min_count,
            fdr_alpha=req.fdr_alpha)
        results = analyzer.identify_active_tcrs(
            pat_df, hel_df, target_antigen=req.target_antigen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    # Ranking is done on beta, because that is what a bulk repertoire carries.
    # Attaching the alpha the library observed for each ranked clone turns the
    # answer back into a receptor wherever the pairing is on record, and marks
    # the rest as unknown rather than leaving the reader to assume.
    if MODELS["receptors"] is not None and not MODELS["receptors"].empty:
        results = attach_alpha(results, MODELS["receptors"])

    return records_for_response(results)


@app.post("/api/v1/predict/specificity")
def predict_specificity(req: SpecificityRequest):
    """
    Score CDR3s against the trained antigens.

    Candidate ranking needs patient and healthy repertoires, which the public
    libraries do not carry. This asks the smaller question the specificity model
    can answer on its own — which of the trained antigens does this sequence
    look like — so a trained model is usable without clone counts.
    """
    clf = MODELS["clf"]
    if clf is None:
        raise HTTPException(
            status_code=400, detail="Models must be trained before scoring.")

    if len(getattr(clf, "classes_", [])) < 2:
        raise HTTPException(
            status_code=400,
            detail=(
                f"The model was trained on one antigen "
                f"({', '.join(MODELS['antigens'])}), so it returns probability "
                f"1.0 for every sequence and has nothing to compare. Retrain on "
                f"at least two antigens to score specificity."
            ))

    supplied = [str(c) for c in req.cdr3 if str(c).strip()]
    if not supplied:
        raise HTTPException(status_code=400, detail="No sequences were supplied.")

    # Featurising a sequence with non-standard residues yields a vector the
    # model will happily score, so unusable input is rejected by name rather
    # than returned as a confident-looking number.
    kept = TCRPreprocessor().clean_sequences(pd.DataFrame({"cdr3": supplied}))
    cleaned = kept["cdr3"].tolist()
    if not cleaned:
        raise HTTPException(
            status_code=400,
            detail=("None of the sequences are usable CDR3s: they must be 8-25 "
                    "residues of the 20 standard amino acids."))

    try:
        probs = clf.predict_specificity(cleaned)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

    probs = probs[~probs.index.duplicated(keep="first")]
    out = probs.copy()
    out.insert(0, "cdr3", probs.index)
    out["best_antigen"] = probs.idxmax(axis=1)
    out["best_probability"] = probs.max(axis=1)
    out = out.sort_values("best_probability", ascending=False)

    return {
        "scored": out.to_dict(orient="records"),
        "antigens": list(probs.columns),
        "n_supplied": len(supplied),
        "n_rejected": len(supplied) - len(cleaned),
    }


@app.post("/api/v1/predict/affinity")
def predict_affinity(req: AffinityRequest):
    """
    Score a TCR against a peptide-HLA.

    Which model answers depends on what was supplied. An alpha chain routes the
    request to the paired model, which sees the whole receptor; without one the
    beta-only model answers a narrower question. The response always names the
    model, because the two are not interchangeable and a probability with no
    provenance invites comparing them as though they were.
    """
    alpha = (req.cdr3_alpha or "").strip()
    paired = MODELS["aff_paired"]
    use_paired = bool(alpha) and paired is not None

    model = paired if use_paired else MODELS["aff"]
    if model is None:
        raise HTTPException(
            status_code=400,
            detail=("The β-only affinity model failed to train, but the paired "
                    "α/β model is available — supply cdr3_alpha to score this "
                    "receptor." if paired is not None else
                    "Affinity model must be trained first."))

    note = None
    if alpha and paired is None:
        note = ("No paired α/β model is trained, so the β-only model scored "
                "this and the α chain was not used.")
    elif not alpha and paired is not None:
        note = ("Scored by the β-only model. Supplying the paired CDR3α routes "
                "this to the α/β model, which sees the rest of the peptide "
                "interface.")

    try:
        score = model.predict_affinity(
            req.tcr, req.peptide, req.hla, method=req.feat_method,
            alpha=alpha if use_paired else None)
    except UnknownAlleleError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if score is None:
        raise HTTPException(
            status_code=400,
            detail=(f"No class I pseudo-sequence available for HLA "
                    f"'{req.hla}'." if not use_paired else
                    f"Could not score this receptor: either HLA '{req.hla}' "
                    f"has no class I pseudo-sequence, or the α chain "
                    f"'{alpha}' is not a usable CDR3."))
    return {
        "binding_probability": float(score),
        "chains": model.chains,
        "used_alpha": use_paired,
        "note": note,
    }


@app.post("/api/v1/predict/receptors")
def predict_receptors(req: ReceptorRequest):
    """
    Predict complete TCRs — CDR3β *and* CDR3α — for a peptide-HLA target.

    The α chain is not generated. It cannot be: among β sequences within one
    edit of each other, 0.04% share an α, so nothing about a β tells you its
    partner. What this does instead is start from receptors that were sequenced
    with both chains and score each whole receptor with the paired α/β model,
    which reads both. Every result is therefore a real pairing from a real
    cell, ranked by predicted binding to the requested pMHC.

    Results the library already records against this peptide are flagged as
    known binders. They are the check that the ranking works, not discoveries.
    """
    model = MODELS["aff_paired"]
    if model is None:
        raise HTTPException(
            status_code=400,
            detail=("No paired α/β model is trained, so receptors cannot be "
                    "scored as receptors. Train on antigens with single-cell "
                    "data — the β-only model reads one chain and cannot rank a "
                    "pairing."))

    receptors = MODELS["receptors"]
    if receptors is None or receptors.empty:
        raise HTTPException(
            status_code=400,
            detail="The training library carried no complete receptors, so "
                   "there is nothing with two chains to rank.")

    pool = receptors_for_pmhc(receptors, peptide=req.peptide, hla=req.hla,
                              limit=req.pool_size)
    if pool.empty:
        raise HTTPException(
            status_code=400,
            detail="No receptor in the library has both chains on record.")

    try:
        scores = model.predict_affinity(
            pool["cdr3"].tolist(), [req.peptide] * len(pool),
            [req.hla] * len(pool), method=req.feat_method,
            alpha=pool["cdr3_alpha"].tolist())
    except UnknownAlleleError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    pool = pool.assign(binding_probability=scores)
    scored = pool.dropna(subset=["binding_probability"])
    if scored.empty:
        raise HTTPException(
            status_code=400,
            detail=f"No receptor could be scored — HLA '{req.hla}' has no "
                   f"class I pseudo-sequence.")

    scored = scored.sort_values("binding_probability", ascending=False)
    columns = [c for c in ("cdr3", "v_beta", "j_beta", "cdr3_alpha", "v_alpha",
                           "j_alpha", "epitope", "peptide", "mhc_allele",
                           "known_binder", "binding_probability")
               if c in scored.columns]
    top = scored[columns].head(req.top_n)

    return {
        "peptide": req.peptide,
        "hla": req.hla,
        "chains": model.chains,
        "receptors": records_for_response(top),
        "n_scored": int(len(scored)),
        "n_pool": int(len(pool)),
        "n_receptors_available": int(len(receptors)),
        "n_known_binders_in_pool": int(pool["known_binder"].sum()),
    }


class PresentationRequest(BaseModel):
    peptides: List[str]
    # One allele for every peptide, or one per peptide.
    alleles: Any


@app.get("/api/v1/presentation/status")
def presentation_status():
    """Whether peptide-MHC presentation can be predicted, and if not, why."""
    from src import pmhc_binding
    ok, message = pmhc_binding.available()
    return {"available": ok, "message": message}


@app.post("/api/v1/presentation")
def predict_presentation(req: PresentationRequest):
    """
    Predict whether each peptide is presented by its MHC allele.

    This is presentation, not recognition: it says whether the complex a TCR
    would have to see is on the cell at all. A pair that cannot be scored comes
    back with empty scores and a `problem`, never a substituted allele.
    """
    from src import pmhc_binding

    ok, message = pmhc_binding.available()
    if not ok:
        raise HTTPException(status_code=503, detail=message)
    if not req.peptides:
        raise HTTPException(status_code=400, detail="No peptides supplied.")
    if len(req.peptides) > 5000:
        raise HTTPException(
            status_code=400,
            detail=f"{len(req.peptides)} peptides is more than the 5,000 this "
                   f"endpoint accepts in one call.")
    try:
        frame = pmhc_binding.predict(req.peptides, req.alleles)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Presentation prediction failed: {e}")

    return {
        "results": records_for_response(frame),
        "summary": pmhc_binding.summarise(frame),
        "thresholds": {
            "strong_binder_rank": pmhc_binding.STRONG_BINDER_RANK,
            "weak_binder_rank": pmhc_binding.WEAK_BINDER_RANK,
        },
    }


@app.get("/api/v1/assemble/options")
def assemble_options():
    """
    The choices the assembly endpoint accepts, so a client can offer them
    instead of hardcoding a list that drifts from the assembler's.
    """
    from src.construct_qc import DEFAULT_RESTRICTION_SITES
    return {
        "constant_presets": {
            key: {"label": preset["label"], "note": preset["note"],
                  "alpha": preset["alpha"] or "TRAC (default)",
                  "beta": preset["beta"] or "TRBC1/2 by J cluster (default)"}
            for key, preset in TCRAssembler.CONSTANT_PRESETS.items()
        },
        "codon_usage_tables": TCRAssembler.codon_usage_tables(),
        "restriction_sites": DEFAULT_RESTRICTION_SITES,
        "linkers": sorted(TCRAssembler().linkers),
    }


@app.post("/api/v1/assemble")
def assemble_tcr(req: AssembleRequest):
    assembler = TCRAssembler()
    ok, msg = assembler.check_available()
    if not ok:
        raise HTTPException(status_code=503, detail=msg)

    # A blank field is a chain the caller does not have, not a chain to guess
    # at. Both chains are synthesised into one construct, so an absent alpha
    # would be filled by whatever stitchr defaults to and the vector would
    # express a receptor nobody chose.
    if req.constant_preset not in TCRAssembler.CONSTANT_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=(f"Unknown constant_preset {req.constant_preset!r}. "
                    f"Available: {sorted(TCRAssembler.CONSTANT_PRESETS)}"))

    blank = [name for name in ("v_alpha", "j_alpha", "cdr3_alpha",
                               "v_beta", "j_beta", "cdr3_beta")
             if not str(getattr(req, name) or "").strip()]
    if blank:
        raise HTTPException(
            status_code=400,
            detail=(f"Missing {', '.join(blank)}. A bicistronic construct "
                    f"needs the complete alpha and beta chains of one "
                    f"clonotype; nothing is substituted for a missing chain."))

    try:
        return assembler.assemble_full_construct(
            v_alpha=req.v_alpha, j_alpha=req.j_alpha, cdr3_alpha=req.cdr3_alpha,
            v_beta=req.v_beta, j_beta=req.j_beta, cdr3_beta=req.cdr3_beta,
            linker=req.linker, add_kozak=req.add_kozak, add_stop=req.add_stop,
            constant_preset=req.constant_preset,
            codon_usage_alpha=req.codon_usage_alpha,
            codon_usage_beta=req.codon_usage_beta,
            restriction_sites=req.restriction_sites,
            recode=req.recode,
            preserve_leading_codons=req.preserve_leading_codons,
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
    annotations for both chains must be supplied.

    With include_pmhc, the predicted TCR is additionally placed onto a template
    peptide-MHC so the receptor can be viewed in its pMHC context. That
    placement copies the docking geometry of a solved complex; it is not a
    docking prediction. See src/complex_builder.py. A failure to build the pMHC
    does not fail the request: the TCR structure is returned with pmhc_error
    set, since the receptor model is still valid on its own.

    With refine_pose on top of that, the copied pose is perturbed, relaxed
    against a force field and scored, which turns the rigid superposition into
    a physically self-consistent model and yields an interaction energy. The
    search is local: it refines the copied pose, so it cannot find a different
    binding mode and a favourable score is not evidence of binding. See
    src/docking.py. Failures degrade the same way, into docking_error.
    """
    ok, msg = STRUCTURE_PREDICTOR.check_available()
    if not ok:
        raise HTTPException(status_code=503, detail=msg)

    gene_fields = ("v_alpha", "j_alpha", "cdr3_alpha",
                   "v_beta", "j_beta", "cdr3_beta")
    missing_genes = [f for f in gene_fields
                     if not str(getattr(req, f) or "").strip()]
    have_genes = not missing_genes
    have_seqs = bool(str(req.alpha_seq or "").strip()
                     and str(req.beta_seq or "").strip())
    if not (have_genes or have_seqs):
        raise HTTPException(
            status_code=400,
            detail=(f"Missing {', '.join(missing_genes)}. Provide paired "
                    f"alpha/beta sequences, or V/J/CDR3 gene annotations for "
                    f"both chains. A CDR3 alone is not enough — the full "
                    f"variable domain is required, and the alpha chain is "
                    f"half of the peptide-binding surface, so it is not "
                    f"defaulted."))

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

    if req.include_pmhc:
        if not (req.peptide and req.hla_allele):
            result["pmhc_error"] = (
                "A peptide and an HLA allele are both required to place the "
                "TCR on a pMHC.")
        else:
            try:
                result["complex"] = build_complex(
                    result["pdb_content"], req.hla_allele, req.peptide)
            except ComplexBuildError as e:
                result["pmhc_error"] = str(e)
            except Exception as e:
                result["pmhc_error"] = f"Could not assemble the complex: {e}"

    if req.refine_pose:
        if "complex" not in result:
            result["docking_error"] = (
                "Pose refinement needs an assembled complex. Set include_pmhc "
                "with a peptide and an HLA allele."
                + (f" {result['pmhc_error']}" if result.get("pmhc_error") else ""))
        else:
            try:
                result["docking"] = refine_docking(
                    result["complex"], n_poses=req.n_poses)
            except DockingError as e:
                result["docking_error"] = str(e)
            except Exception as e:
                result["docking_error"] = f"Pose refinement failed: {e}"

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
