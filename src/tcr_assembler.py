import os
import shutil
import subprocess
import sys

from Bio.Seq import Seq

from .construct_qc import vendor_checks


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

    # Which constant regions to splice on, and why anyone would change them.
    #
    # A TCR transduced into a T cell meets that cell's own alpha and beta
    # chains, and the four chains pair in every combination. Two of those
    # combinations are mispairings that nobody characterised, and every
    # receptor spent on one is a receptor not on the surface as the intended
    # clone. The two standard countermeasures both work by making the
    # introduced chains prefer each other, and both are choices with
    # trade-offs, so neither is a default here.
    CONSTANT_PRESETS = {
        "human": {
            "label": "Human wild-type (TRAC / TRBC)",
            "alpha": None, "beta": None,
            "extra_genes": False, "cysteine": False, "species": "human",
            "note": "Germline constants. Mispairs with the endogenous TCR.",
        },
        "human_cys": {
            "label": "Human + second interchain disulfide",
            "alpha": None, "beta": None,
            "extra_genes": False, "cysteine": True, "species": "human",
            "note": ("An extra cysteine in each constant domain forms a "
                     "disulfide the endogenous chains cannot join, so the "
                     "introduced pair is favoured without changing anything "
                     "the immune system sees."),
        },
        "murine": {
            "label": "Murine constant regions (mTRAC / mTRBC2)",
            "alpha": "mTRAC", "beta": "mTRBC2",
            "extra_genes": True, "cysteine": False, "species": "murine",
            "note": ("Mouse constants pair preferentially with each other and "
                     "raise surface expression, at the cost of a xenogeneic "
                     "sequence that can itself be immunogenic in a patient."),
        },
        "murine_cys": {
            "label": "Murine constants + second interchain disulfide",
            "alpha": "mTRAC", "beta": "mTRBC2",
            "extra_genes": True, "cysteine": True, "species": "murine",
            "note": "Both countermeasures together; both trade-offs too.",
        },
    }

    # Where the added cysteine goes, anchored on a motif rather than an index.
    #
    # The modification is usually quoted as "TRAC T48C / TRBC S57C", and the
    # numbering does not survive contact with a reference. In the constant
    # region stitchr actually emits, the beta serine is at linear position 57
    # as advertised, but the alpha threonine is at 47, not 48 — the
    # conventional count starts a residue earlier. An index copied from a paper
    # would substitute the wrong residue, silently, and produce a construct
    # that looks right and has no extra disulfide.
    #
    # So the site is located by a unique flanking motif and the residue it
    # lands on is checked before anything is written. Both are verified against
    # the installed reference by tests/test_tcr_assembler.py.
    INTERCHAIN_CYSTEINE = {
        ("alpha", "human"): ("YITDKT", 5, "T", "TRAC, conventionally T48C"),
        ("alpha", "murine"): ("FITDKT", 5, "T", "mTRAC, homologous Thr"),
        ("beta", "human"): ("HSGVS", 4, "S", "TRBC, conventionally S57C"),
        ("beta", "murine"): ("HSGVS", 4, "S", "mTRBC, homologous Ser"),
    }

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
                     codon_usage_path=None, constant=None, extra_genes=False):
        """
        Return (nucleotide_sequence, warnings) for a single chain.

        Raises StitchrError if stitchr fails. Warnings are stitchr's own QC
        notes (ambiguous alleles, short J matches) and are worth showing to
        anyone about to order the sequence.

        The leader is left in. stitchr emits the V gene's own signal peptide
        unless `-nl` is passed, and it is never passed here: without a signal
        peptide the chain is translated into the cytosol and never reaches the
        surface, so the construct would express and do nothing.
        `verify_signal_peptide` checks it rather than trusting the flag.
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
        if constant:
            # stitchr picks TRBC1 or TRBC2 from the J gene's cluster when this
            # is unset. Naming one overrides that, which is how the murine and
            # any other non-default constants are reached.
            cmd += ["-c", str(constant)]
        if extra_genes:
            # The murine constants live in stitchr's additional-genes.fasta,
            # which is only searched with this flag.
            cmd += ["-xg"]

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

    def add_interchain_cysteine(self, dna, chain, species="human",
                                coding_offset=0):
        """
        Substitute the constant-domain residue that forms the extra disulfide.

        Returns (dna, note). Raises StitchrError rather than returning the
        sequence unmodified if the site cannot be found or does not hold the
        residue it should: a construct silently identical to the wild-type one
        would be ordered, expressed and assayed as though it carried the
        modification.

        `coding_offset` skips any 5' addition (a Kozak sequence) so translation
        starts in frame.
        """
        key = (chain, species)
        if key not in self.INTERCHAIN_CYSTEINE:
            raise StitchrError(
                f"No verified cysteine position for a {species} {chain} "
                f"constant region. Add one to INTERCHAIN_CYSTEINE only with a "
                f"motif checked against the reference in use.")
        motif, offset, expected, described = self.INTERCHAIN_CYSTEINE[key]

        coding = dna[coding_offset:]
        if len(coding) % 3:
            raise StitchrError(
                f"Cannot modify the {chain} chain: its coding region is "
                f"{len(coding)} nt, not a multiple of three.")
        protein = str(Seq(coding).translate())

        occurrences = protein.count(motif)
        if occurrences != 1:
            raise StitchrError(
                f"The anchor motif {motif!r} for the {chain} chain's extra "
                f"cysteine occurs {occurrences} times in this construct, not "
                f"once, so the substitution site is not determined. This "
                f"usually means a different constant region than the "
                f"{species} one was spliced on.")

        index = protein.find(motif) + offset
        if protein[index] != expected:
            raise StitchrError(
                f"Expected {expected} at the {chain} chain's modification site "
                f"({described}) but found {protein[index]}. The constant "
                f"region is not the one this anchor was verified against; "
                f"refusing to substitute.")

        start = coding_offset + index * 3
        modified = dna[:start] + "TGC" + dna[start + 3:]

        check = str(Seq(modified[coding_offset:]).translate())
        if check[index] != "C" or len(check) != len(protein):
            raise StitchrError(
                f"Cysteine substitution on the {chain} chain did not verify.")

        return modified, (
            f"{chain}: {expected}{index + 1}C at protein position "
            f"{index + 1} of the chain ({described}); nt {start}-{start + 2}.")

    def verify_signal_peptide(self, protein):
        """
        (ok, message) for whether a chain carries a leader.

        A mature TCR chain begins at the V domain; a leader is the ~20 hydro-
        phobic residues before it, starting at methionine. This is a smoke
        test, not a signal-peptide predictor: it establishes that stitchr was
        not run with `-nl` and that something plausible sits ahead of the V
        domain, which is the failure worth catching automatically.
        """
        if not protein:
            return False, "empty sequence"
        if not protein.startswith("M"):
            return False, (
                "Chain does not start with methionine, so it carries no "
                "leader — nothing will reach the cell surface. stitchr emits "
                "the V gene's signal peptide unless -nl is passed.")
        head = protein[:25]
        hydrophobic = sum(1 for aa in head if aa in "AVLIMFWCPG")
        if hydrophobic < 8:
            return False, (
                f"The first 25 residues are only {hydrophobic}/25 hydrophobic, "
                f"which does not look like a signal peptide.")
        return True, f"leader present ({hydrophobic}/25 hydrophobic residues)"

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
                                codon_usage_path=None,
                                constant_preset="human",
                                codon_usage_alpha=None, codon_usage_beta=None,
                                restriction_sites=None, recode=False,
                                preserve_leading_codons=0):
        """
        Assemble a bicistronic alpha-2A-beta construct.

        The Kozak sequence goes on the 5' end of alpha only and the stop codon
        on the 3' end of beta only, so the two chains stay in a single open
        reading frame across the 2A linker.

        `constant_preset` selects the constant regions — see CONSTANT_PRESETS.
        The default is human wild-type, which is what the construct has always
        been; it is also the one that mispairs with the endogenous receptor,
        so it is a choice now rather than an unstated assumption.

        The two codon-usage arguments control how stitchr back-translates the
        CDR3 junctions, which is all `-cu` does: V, J and constant segments are
        spliced in as their germline nucleotide sequences whatever table is
        chosen. Measured here, switching tables moves overall GC by 0.001 and
        changes no GC window and no repeat.

        Fixing local GC, breaking direct repeats and clearing restriction sites
        therefore needs `recode=True`, which rewrites the construct's codons
        synonymously (see src/codon_recode.py). It is off by default because a
        recoded construct is no longer the germline sequence, and anyone
        comparing it against a reference needs that to have been a decision.
        """
        if linker not in self.linkers:
            raise StitchrError(
                f"Unknown linker '{linker}'. Available: {sorted(self.linkers)}"
            )
        if constant_preset not in self.CONSTANT_PRESETS:
            raise StitchrError(
                f"Unknown constant region preset '{constant_preset}'. "
                f"Available: {sorted(self.CONSTANT_PRESETS)}")
        preset = self.CONSTANT_PRESETS[constant_preset]
        linker_seq = self.linkers[linker]

        dna_alpha, warn_a = self.stitch_chain(
            v_alpha, j_alpha, cdr3_alpha, chain="alpha",
            kozak=add_kozak, stop=False,
            codon_usage_path=codon_usage_alpha or codon_usage_path,
            constant=preset["alpha"], extra_genes=preset["extra_genes"],
        )
        dna_beta, warn_b = self.stitch_chain(
            v_beta, j_beta, cdr3_beta, chain="beta",
            kozak=False, stop=add_stop,
            codon_usage_path=codon_usage_beta or codon_usage_path,
            constant=preset["beta"], extra_genes=preset["extra_genes"],
        )

        alpha_offset = len(self.KOZAK) if add_kozak else 0
        modifications = []
        if preset["cysteine"]:
            dna_alpha, note_a = self.add_interchain_cysteine(
                dna_alpha, "alpha", preset["species"], alpha_offset)
            dna_beta, note_b = self.add_interchain_cysteine(
                dna_beta, "beta", preset["species"], 0)
            modifications = [note_a, note_b]

        # The leader is what gets the chain to the surface, so it is checked
        # rather than assumed: a construct with no signal peptide expresses
        # perfectly well and presents nothing.
        leader_notes = []
        for name, dna, offset in (("alpha", dna_alpha, alpha_offset),
                                  ("beta", dna_beta, 0)):
            coding = dna[offset:]
            coding = coding[:len(coding) - len(coding) % 3]
            protein = str(Seq(coding).translate())
            ok, message = self.verify_signal_peptide(protein)
            leader_notes.append(f"{name}: {message}")
            if not ok:
                raise StitchrError(
                    f"The {name} chain has no usable leader — {message}")

        full = dna_alpha + linker_seq + dna_beta

        recoding = None
        if recode:
            from .codon_recode import recode as recode_dna
            recoded, recoding = recode_dna(
                full, offset=alpha_offset, sites=restriction_sites,
                preserve_leading_codons=preserve_leading_codons)
            # Slicing by the original lengths is safe because synonymous
            # recoding never changes the length; the assertion is there because
            # "never" is doing load-bearing work in that sentence.
            if len(recoded) != len(full):
                raise StitchrError(
                    "Recoding changed the construct length, which is not "
                    "possible for a synonymous substitution.")
            full = recoded
            dna_alpha = full[:len(dna_alpha)]
            dna_beta = full[len(dna_alpha) + len(linker_seq):]

        return {
            "full_dna": full,
            "alpha": dna_alpha,
            "beta": dna_beta,
            "linker": linker,
            "linker_seq": linker_seq,
            "length": len(full),
            "constant_preset": constant_preset,
            "constant_label": preset["label"],
            "constant_note": preset["note"],
            "constant_alpha": preset["alpha"] or "TRAC (stitchr default)",
            "constant_beta": preset["beta"] or "TRBC1/2 by J cluster (default)",
            "modifications": modifications,
            "leader": leader_notes,
            "codon_usage_alpha": codon_usage_alpha or codon_usage_path,
            "codon_usage_beta": codon_usage_beta or codon_usage_path,
            "recoded": bool(recode),
            "recoding": recoding,
            "warnings": [f"alpha: {w}" for w in warn_a] + [f"beta: {w}" for w in warn_b],
            "qc": self.check_construct(full, add_kozak=add_kozak,
                                       restriction_sites=restriction_sites),
        }

    @staticmethod
    def codon_usage_tables():
        """
        Kazusa tables bundled with stitchr, as {name: path}.

        These are what `-cu` consumes. Two chains coded from two different
        tables is the cheapest way to break up the direct repeats that
        `src/construct_qc.py` reports.
        """
        import glob
        for base in (sys.prefix, os.path.dirname(os.path.dirname(__file__))):
            pattern = os.path.join(base, "lib", "*", "site-packages", "Data",
                                   "kazusa", "*.txt")
            found = sorted(glob.glob(pattern))
            if found:
                return {os.path.splitext(os.path.basename(p))[0]: p
                        for p in found}
        return {}

    def check_construct(self, seq, add_kozak=True, restriction_sites=None):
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

        # Translation checks say whether the construct would work. These say
        # whether it can be made and whether it will stay intact once it is.
        vendor = vendor_checks(seq, sites=restriction_sites)

        return {
            "passed": not issues and vendor["passed"],
            "reading_frame_ok": not issues,
            "manufacturable": vendor["passed"],
            "issues": issues + vendor["issues"],
            "reading_frame_issues": issues,
            "vendor_issues": vendor["issues"],
            "gc_content": round(gc, 4),
            "coding_length": len(coding),
            "gc_windows": vendor["gc_windows"],
            "homopolymers": vendor["homopolymers"],
            "longest_repeat": vendor["longest_repeat"],
            "restriction_sites": vendor["restriction_sites"],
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
