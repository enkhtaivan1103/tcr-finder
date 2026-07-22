import os
import shutil
import subprocess
import sys


class StitchrError(RuntimeError):
    """Raised when stitchr cannot produce a real nucleotide sequence.

    Never substitute a placeholder sequence for a failed stitch: the output of
    this module is intended to be ordered from a synthesis vendor.
    """


class TCRAssembler:
    """
    Builds full-length TCR alpha/beta nucleotide constructs for synthesis by
    delegating to the stitchr CLI, which splices germline IMGT V/J/C sequences
    around a back-translated CDR3 junction.
    """

    KOZAK = "GCCACC"
    STOP_CODON = "TGA"

    # Fallback if stitchr's bundled linkers.tsv cannot be located. Each includes
    # the N-terminal GSG spacer that improves 2A ribosomal skipping efficiency.
    FALLBACK_LINKERS = {
        "T2A": "GGCAGCGGCGAGGGCAGAGGCAGCCTGCTGACCTGCGGCGACGTGGAGGAGAACCCCGGCCCC",
        "P2A": "GGCAGCGGCGCCACCAACTTCAGCCTGCTGAAGCAGGCCGGCGACGTGGAGGAGAACCCCGGCCCC",
    }

    def __init__(self, stitchr_path=None, species="HUMAN"):
        self.stitchr_path = stitchr_path or shutil.which("stitchr") or "stitchr"
        self.species = species
        self.linkers = self._load_linkers()

    # --- Provisioning -----------------------------------------------------

    def _data_dir(self):
        """Locate the stitchr Data directory that stitchrdl populates."""
        for base in (os.path.dirname(os.path.dirname(self.stitchr_path)), sys.prefix):
            for pyver in os.listdir(os.path.join(base, "lib")) if os.path.isdir(os.path.join(base, "lib")) else []:
                candidate = os.path.join(base, "lib", pyver, "site-packages", "Data")
                if os.path.isdir(candidate):
                    return candidate
        return None

    def check_available(self):
        """
        Verify stitchr is installed and its species reference data is present.
        Returns (ok: bool, message: str) rather than raising, so callers can
        surface a fixable setup problem instead of a stack trace.
        """
        if not shutil.which(self.stitchr_path) and not os.path.exists(self.stitchr_path):
            return False, (
                "stitchr executable not found. Install it with "
                "`pip install stitchr` and provision data with `stitchrdl -s human`."
            )

        data_dir = self._data_dir()
        if data_dir and not os.path.isdir(os.path.join(data_dir, self.species)):
            return False, (
                f"stitchr has no reference data for species '{self.species}'. "
                f"Run `stitchrdl -s {self.species.lower()}` to download it."
            )

        try:
            result = subprocess.run(
                [self.stitchr_path, "-v", "TRBV19", "-j", "TRBJ1-1",
                 "-cdr3", "CASSYSLGYTF", "-s", self.species, "-m", "NT"],
                capture_output=True, text=True, timeout=60,
            )
        except Exception as e:
            return False, f"Could not execute stitchr: {e}"

        if result.returncode != 0 or not result.stdout.strip():
            return False, f"stitchr smoke test failed: {result.stderr.strip()[:300]}"
        return True, "stitchr is installed and reference data is present."

    def _load_linkers(self):
        data_dir = self._data_dir()
        if data_dir:
            path = os.path.join(data_dir, "linkers.tsv")
            if os.path.exists(path):
                linkers = {}
                with open(path) as f:
                    for line in f:
                        parts = line.strip().split("\t")
                        if len(parts) == 2:
                            linkers[parts[0]] = parts[1]
                if linkers:
                    return linkers
        return dict(self.FALLBACK_LINKERS)

    # --- Stitching --------------------------------------------------------

    def stitch_chain(self, v, j, cdr3, chain="beta", kozak=False, stop=False,
                     codon_usage_path=None):
        """
        Return (nucleotide_sequence, warnings) for a single chain.

        Raises StitchrError if stitchr fails. Warnings are stitchr's own QC
        notes (ambiguous alleles, short J matches) and are worth showing to
        anyone about to order the sequence.
        """
        cmd = [
            self.stitchr_path,
            "-v", str(v),
            "-j", str(j),
            "-cdr3", str(cdr3),
            "-s", self.species,
            "-m", "NT",
        ]
        if kozak:
            cmd += ["-5p", self.KOZAK]
        if stop:
            cmd += ["-3p", self.STOP_CODON]
        if codon_usage_path:
            cmd += ["-cu", codon_usage_path]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            raise StitchrError(
                "stitchr executable not found. Install with `pip install stitchr` "
                "and run `stitchrdl -s human`."
            )
        except subprocess.TimeoutExpired:
            raise StitchrError(f"stitchr timed out stitching {chain} chain {v}/{j}.")

        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()

        if "No species data detected" in stderr or "No species data detected" in stdout:
            raise StitchrError(
                f"stitchr has no reference data for species '{self.species}'. "
                f"Run `stitchrdl -s {self.species.lower()}` to download it."
            )

        if result.returncode != 0:
            raise StitchrError(
                f"stitchr failed on {chain} chain (V={v}, J={j}, CDR3={cdr3}): "
                f"{(stderr or stdout)[:300]}"
            )

        # stitchr writes the sequence as the first stdout line and its QC notes
        # on the lines after it, so the whole stream cannot be concatenated.
        lines = [ln.strip() for ln in stdout.split("\n") if ln.strip()]
        if not lines:
            raise StitchrError(
                f"stitchr returned no output for {chain} chain V={v}, J={j}, "
                f"CDR3={cdr3}. {stderr[:300]}"
            )

        if lines[0].startswith(">"):
            lines = lines[1:]
        seq = lines[0].upper() if lines else ""

        invalid = set(seq) - set("ACGT")
        if not seq or invalid:
            raise StitchrError(
                f"stitchr did not return a valid nucleotide sequence for the "
                f"{chain} chain (V={v}, J={j}, CDR3={cdr3}). "
                f"Unexpected characters: {sorted(invalid)[:10]}"
            )

        notes = lines[1:] + ([stderr] if stderr else [])
        warnings, seen = [], set()
        for n in notes:
            if not n or n.startswith("NB:") or n in seen:
                continue
            seen.add(n)
            warnings.append(n)
        return seq, warnings

    def stitch_chain_aa(self, v, j, cdr3, chain="beta"):
        """
        Return the full-length amino-acid sequence for a single chain.

        Structure prediction works from the protein sequence, so this asks
        stitchr for the translated chain directly ('-m AA') rather than
        back-translating the nucleotide output.
        """
        cmd = [self.stitchr_path, "-v", str(v), "-j", str(j),
               "-cdr3", str(cdr3), "-s", self.species, "-m", "AA"]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except FileNotFoundError:
            raise StitchrError(
                "stitchr executable not found. Install with `pip install stitchr` "
                "and run `stitchrdl -s human`.")
        except subprocess.TimeoutExpired:
            raise StitchrError(f"stitchr timed out stitching {chain} chain {v}/{j}.")

        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        if "No species data detected" in (stdout + stderr):
            raise StitchrError(
                f"stitchr has no reference data for species '{self.species}'. "
                f"Run `stitchrdl -s {self.species.lower()}` to download it.")
        if result.returncode != 0:
            raise StitchrError(
                f"stitchr failed on {chain} chain (V={v}, J={j}, CDR3={cdr3}): "
                f"{(stderr or stdout)[:300]}")

        lines = [ln.strip() for ln in stdout.split("\n") if ln.strip()]
        if lines and lines[0].startswith(">"):
            lines = lines[1:]
        seq = lines[0].upper() if lines else ""

        invalid = set(seq) - set("ACDEFGHIKLMNPQRSTVWY")
        if not seq or invalid:
            raise StitchrError(
                f"stitchr did not return a valid protein sequence for the "
                f"{chain} chain (V={v}, J={j}, CDR3={cdr3}).")
        return seq

    # --- Full construct ---------------------------------------------------

    def assemble_full_construct(self, v_alpha, j_alpha, cdr3_alpha,
                                v_beta, j_beta, cdr3_beta,
                                linker="T2A", add_kozak=True, add_stop=True,
                                codon_usage_path=None):
        """
        Assemble a bicistronic alpha-2A-beta construct.

        The Kozak sequence goes on the 5' end of alpha only and the stop codon
        on the 3' end of beta only, so the two chains stay in a single open
        reading frame across the 2A linker.
        """
        if linker not in self.linkers:
            raise StitchrError(
                f"Unknown linker '{linker}'. Available: {sorted(self.linkers)}"
            )
        linker_seq = self.linkers[linker]

        dna_alpha, warn_a = self.stitch_chain(
            v_alpha, j_alpha, cdr3_alpha, chain="alpha",
            kozak=add_kozak, stop=False, codon_usage_path=codon_usage_path,
        )
        dna_beta, warn_b = self.stitch_chain(
            v_beta, j_beta, cdr3_beta, chain="beta",
            kozak=False, stop=add_stop, codon_usage_path=codon_usage_path,
        )

        full = dna_alpha + linker_seq + dna_beta

        return {
            "full_dna": full,
            "alpha": dna_alpha,
            "beta": dna_beta,
            "linker": linker,
            "linker_seq": linker_seq,
            "length": len(full),
            "warnings": [f"alpha: {w}" for w in warn_a] + [f"beta: {w}" for w in warn_b],
            "qc": self.check_construct(full, add_kozak=add_kozak),
        }

    def check_construct(self, seq, add_kozak=True):
        """
        Frame and open-reading-frame checks. A 2A construct only works if both
        chains share one uninterrupted reading frame, so an internal stop or a
        frameshift makes the construct useless regardless of stitch success.
        """
        offset = len(self.KOZAK) if add_kozak and seq.startswith(self.KOZAK) else 0
        coding = seq[offset:]
        issues = []

        if len(coding) % 3 != 0:
            issues.append(
                f"Coding region is {len(coding)} nt, not a multiple of 3 (frameshift)."
            )

        stops = {"TAA", "TAG", "TGA"}
        codons = [coding[i:i + 3] for i in range(0, len(coding) - 2, 3)]
        internal = [i for i, c in enumerate(codons[:-1]) if c in stops]
        if internal:
            issues.append(
                f"Internal stop codon(s) at codon position(s) {internal[:5]} "
                f"— the beta chain would not be translated."
            )

        if not coding.startswith("ATG"):
            issues.append("Coding region does not start with ATG.")

        gc = (coding.count("G") + coding.count("C")) / len(coding) if coding else 0
        if not 0.35 <= gc <= 0.70:
            issues.append(f"GC content {gc:.1%} is outside the 35-70% synthesis range.")

        return {
            "passed": not issues,
            "issues": issues,
            "gc_content": round(gc, 4),
            "coding_length": len(coding),
        }


if __name__ == "__main__":
    assembler = TCRAssembler()
    ok, msg = assembler.check_available()
    print(f"stitchr available: {ok} — {msg}")
    if ok:
        result = assembler.assemble_full_construct(
            "TRAV12-1", "TRAJ33", "CAVMDSNYQLIW",
            "TRBV19", "TRBJ1-1", "CASSYSLGYTF",
        )
        print(f"Assembled {result['length']} nt, QC passed: {result['qc']['passed']}")
        for issue in result["qc"]["issues"]:
            print(f"  ISSUE: {issue}")
        print(f"Preview: {result['full_dna'][:60]}...")
