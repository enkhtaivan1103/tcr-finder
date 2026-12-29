"""Predict a 3D structure for a TCR from its sequence.

Uses TCRBuilder2 (ImmuneBuilder) to model the alpha and beta variable domains
of the entered TCR. This is a genuine prediction of the given sequence, in
contrast to displaying a fixed reference complex. It models the TCR only —
peptide and HLA are not included, and no docking is performed.
"""
import os
import tempfile

from .tcr_assembler import StitchrError, TCRAssembler


class StructurePredictionError(RuntimeError):
    """Raised when a TCR structure cannot be predicted."""


class TCRStructurePredictor:
    """
    Lazy wrapper around TCRBuilder2.

    The model weights are ~0.5 GB and load once on first use, so the predictor
    is instantiated once and reused. `check_available` reports setup problems
    (missing package, un-downloaded weights) without raising, so the API can
    return a clear message instead of a stack trace.
    """

    def __init__(self, species="HUMAN"):
        self.assembler = TCRAssembler(species=species)
        self._predictor = None

    def check_available(self):
        """Return (ok, message) describing whether prediction can run."""
        ok, msg = self.assembler.check_available()
        if not ok:
            return False, f"stitchr is required to build TCR sequences: {msg}"
        try:
            import ImmuneBuilder  # noqa: F401
        except Exception as e:
            return False, (
                "ImmuneBuilder is not installed. Install with "
                "`pip install ImmuneBuilder anarci openmm pdbfixer` and a HMMER "
                f"binary on PATH. ({e})")
        return True, "TCR structure prediction is available."

    def _get_predictor(self):
        if self._predictor is None:
            try:
                from ImmuneBuilder import TCRBuilder2
            except Exception as e:
                raise StructurePredictionError(
                    f"ImmuneBuilder is not installed: {e}")
            try:
                self._predictor = TCRBuilder2()
            except Exception as e:
                raise StructurePredictionError(
                    f"Could not load TCRBuilder2 weights: {e}. They download on "
                    f"first use (~0.5 GB); a network error leaves them empty.")
        return self._predictor

    def sequences_from_genes(self, v_alpha, j_alpha, cdr3_alpha,
                             v_beta, j_beta, cdr3_beta):
        """Translate V/J/CDR3 gene annotations into full alpha/beta AA chains."""
        try:
            alpha = self.assembler.stitch_chain_aa(
                v_alpha, j_alpha, cdr3_alpha, chain="alpha")
            beta = self.assembler.stitch_chain_aa(
                v_beta, j_beta, cdr3_beta, chain="beta")
        except StitchrError as e:
            raise StructurePredictionError(str(e))
        return alpha, beta

    def predict_from_sequences(self, alpha_seq, beta_seq):
        """
        Predict a structure from full-length alpha and beta protein sequences.

        Returns a dict with the PDB text and basic geometry, so the caller does
        not have to parse the file to describe what was produced.
        """
        for name, seq in (("alpha", alpha_seq), ("beta", beta_seq)):
            if not seq or set(seq) - set("ACDEFGHIKLMNPQRSTVWY"):
                raise StructurePredictionError(
                    f"The {name} chain is not a valid protein sequence.")

        predictor = self._get_predictor()
        try:
            tcr = predictor.predict({"A": str(alpha_seq), "B": str(beta_seq)})
        except Exception as e:
            raise StructurePredictionError(f"Structure prediction failed: {e}")

        path = tempfile.mktemp(suffix=".pdb")
        try:
            tcr.save(path)                    # includes OpenMM refinement
            pdb_text = open(path).read()
        finally:
            if os.path.exists(path):
                os.remove(path)

        atoms = [ln for ln in pdb_text.splitlines() if ln.startswith("ATOM")]
        chains = sorted({ln[21] for ln in atoms})
        return {
            "pdb_content": pdb_text,
            "n_atoms": len(atoms),
            "chains": chains,
            "alpha_len": len(alpha_seq),
            "beta_len": len(beta_seq),
            # The chains that were folded, echoed back so the caller can offer
            # the sequence alongside the coordinates without re-deriving it.
            "alpha_seq": str(alpha_seq).upper(),
            "beta_seq": str(beta_seq).upper(),
            "source": "predicted",
            "method": "TCRBuilder2 (ImmuneBuilder)",
        }

    def predict_from_genes(self, v_alpha, j_alpha, cdr3_alpha,
                           v_beta, j_beta, cdr3_beta):
        alpha, beta = self.sequences_from_genes(
            v_alpha, j_alpha, cdr3_alpha, v_beta, j_beta, cdr3_beta)
        result = self.predict_from_sequences(alpha, beta)
        result["alpha_seq"] = alpha
        result["beta_seq"] = beta
        return result


if __name__ == "__main__":
    p = TCRStructurePredictor()
    ok, msg = p.check_available()
    print(f"available: {ok} — {msg}")
    if ok:
        r = p.predict_from_genes("TRAV12-1", "TRAJ33", "CAVMDSNYQLIW",
                                 "TRBV19", "TRBJ1-1", "CASSYSLGYTF")
        print(f"predicted {r['n_atoms']} atoms, chains {r['chains']}, "
              f"alpha {r['alpha_len']} aa, beta {r['beta_len']} aa")
