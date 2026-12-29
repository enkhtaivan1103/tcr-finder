"""
CDR3 sequences drawn from a model of V(D)J recombination.

The alternative in this project used to be random amino-acid strings with a
motif inserted, which any classifier separates from real CDR3s on sight: they
carry no V-gene germline start, no J-gene ending, uniform residue usage and a
fixed length. Sequences that wrong make a background repertoire useless, because
a binder/non-binder model trained against them learns which strings were
generated rather than anything about binding.

OLGA samples the recombination process itself — V, D and J choice with their
observed usage, exonuclease trimming at both junctions, and random nucleotide
insertion — from a model fitted to sequenced human repertoires and shipped
pretrained, so nothing has to be trained here.

The one thing it does not model is thymic selection: these are sequences the
recombination machinery produces, not the subset that survived selection into a
peripheral repertoire. For a background of non-binders that difference is small
and in the safe direction. It is not a substitute for sequenced donor data.

Both chains can be drawn. The α locus has no D segment, so it uses OLGA's VJ
model rather than the VDJ one. Note what a generated α and a generated β
together are *not*: a receptor. The two are sampled independently, while a real
cell's chains are constrained by pairing bias and by selection on the assembled
receptor. As a background of non-binders that is usually acceptable and is the
only unlimited option — but it is exactly the kind of artifact the affinity
model's `tcr_only_auc` diagnostic exists to catch.

**Sequences only — this module does not produce repertoires.** It used to also
return clone counts, and that is now removed. OLGA models recombination, not
clonal abundance, so those counts were a `numpy` power-law draw with no donor
behind them, and once they reached candidate ranking the consequence was worse
than "approximate": two independent draws share almost no CDR3s (measured: 3 in
5,000), so every clone fell to the healthy-frequency floor, the denominator
became a constant, and the expansion index collapsed into the patient count
column rescaled. It compared nothing. Expansion is a measurement, so it now
comes only from sequenced patient and healthy repertoires the user supplies.
"""

import numpy as np

MODEL_NAMES = {"beta": "human_T_beta", "alpha": "human_T_alpha"}
MODEL_NAME = MODEL_NAMES["beta"]

_MODELS = {}


class RepertoireSimulationError(RuntimeError):
    """Raised when sequences cannot be generated."""


def _load_model(chain="beta"):
    """Load and cache one of OLGA's pretrained human generative models."""
    if chain not in MODEL_NAMES:
        raise RepertoireSimulationError(
            f"Unknown chain '{chain}'; expected one of {sorted(MODEL_NAMES)}.")
    if chain in _MODELS:
        return _MODELS[chain]

    try:
        import os

        import olga
        import olga.load_model as load_model
        import olga.sequence_generation as seq_gen
    except ImportError as e:
        raise RepertoireSimulationError(
            f"OLGA is not installed, so repertoires cannot be simulated: {e}. "
            f"Install it with `pip install olga`."
        ) from e

    model_name = MODEL_NAMES[chain]
    base = os.path.join(os.path.dirname(olga.__file__),
                        "default_models", model_name)
    # The alpha locus recombines V to J directly — there is no D segment to
    # model — so it needs OLGA's VJ classes rather than the VDJ ones.
    if chain == "beta":
        genomic_cls, generative_cls, generator_cls = (
            load_model.GenomicDataVDJ, load_model.GenerativeModelVDJ,
            seq_gen.SequenceGenerationVDJ)
    else:
        genomic_cls, generative_cls, generator_cls = (
            load_model.GenomicDataVJ, load_model.GenerativeModelVJ,
            seq_gen.SequenceGenerationVJ)

    try:
        genomic = genomic_cls()
        genomic.load_igor_genomic_data(
            os.path.join(base, "model_params.txt"),
            os.path.join(base, "V_gene_CDR3_anchors.csv"),
            os.path.join(base, "J_gene_CDR3_anchors.csv"),
        )
        generative = generative_cls()
        generative.load_and_process_igor_model(
            os.path.join(base, "model_marginals.txt"))
        _MODELS[chain] = generator_cls(generative, genomic)
    except Exception as e:
        raise RepertoireSimulationError(
            f"OLGA's {model_name} model could not be loaded from {base}: {e}"
        ) from e
    return _MODELS[chain]


def available(chain="beta"):
    """Return (ok, message) so callers can report unavailability rather than raise."""
    try:
        _load_model(chain)
    except RepertoireSimulationError as e:
        return False, str(e)
    return True, (
        f"OLGA {MODEL_NAMES[chain]} model loaded; sequences are drawn from a "
        f"recombination model, not generated at random."
    )


def generate_cdr3(n, seed=None, unique=True, chain="beta"):
    """
    Generate `n` productive CDR3 amino-acid sequences for the given chain.

    OLGA draws from the global numpy random state, so a seed is applied and the
    caller's state restored around it rather than left reset.
    """
    if n <= 0:
        return []
    model = _load_model(chain)

    state = np.random.get_state() if seed is not None else None
    try:
        if seed is not None:
            np.random.seed(seed)
        seqs = []
        seen = set()
        # Collisions are the point rather than a defect — two donors really do
        # produce the same CDR3 — but a repertoire is a set of clones, so the
        # duplicates are dropped and topped up instead of silently shrinking it.
        for _ in range(10):
            for _ in range(n - len(seqs)):
                aa = model.gen_rnd_prod_CDR3()[1]
                if not unique:
                    seqs.append(aa)
                elif aa not in seen:
                    seen.add(aa)
                    seqs.append(aa)
            if len(seqs) >= n:
                break
        return seqs[:n]
    finally:
        if state is not None:
            np.random.set_state(state)
