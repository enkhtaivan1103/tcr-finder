"""
Protein sequences for a predicted TCR, as FASTA.

The structure endpoint returns the full-length alpha and beta chains it folded,
but a model built before that field existed — or one loaded from a PDB file —
only has coordinates. Reading the chains back out of the coordinates keeps the
sequence download working in both cases, and makes it impossible for the FASTA
to disagree with the structure it is offered next to.
"""

# PDB three-letter residue names for the twenty standard amino acids. Anything
# else (waters, ligands, the MHC's modified residues) is deliberately absent:
# an unknown residue is a reason to stop, not to guess a letter.
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# TCRBuilder2 writes the alpha chain as A and the beta chain as B.
ALPHA_CHAIN_ID = "A"
BETA_CHAIN_ID = "B"


def sequences_from_pdb(pdb_text, chain_ids=(ALPHA_CHAIN_ID, BETA_CHAIN_ID)):
    """
    One-letter sequences for the named chains of a PDB file, in file order.

    Returns a dict keyed by chain id, omitting chains the file does not
    contain. Residues are taken in the order they appear rather than sorted by
    number, because insertion codes make residue numbers non-monotonic.
    """
    wanted = set(chain_ids)
    seqs = {}
    seen = {}
    for line in (pdb_text or "").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 27:
            continue
        chain = line[21]
        if chain not in wanted:
            continue
        resname = line[17:20].strip().upper()
        letter = THREE_TO_ONE.get(resname)
        if letter is None:
            continue
        # Residue identity is number + insertion code; altlocs and the many
        # atoms of one residue must not each add a letter.
        key = line[22:27]
        if key in seen.setdefault(chain, set()):
            continue
        seen[chain].add(key)
        seqs[chain] = seqs.get(chain, "") + letter
    return seqs


def wrap(seq, width=60):
    """FASTA sequence lines, wrapped at the conventional 60 columns."""
    return "\n".join(seq[i:i + width] for i in range(0, len(seq), width))


def tcr_fasta(alpha_seq, beta_seq, name="TCR"):
    """
    A two-record FASTA holding both chains of one receptor.

    Chains are labelled TRA and TRB, the IMGT locus names, so the records say
    which chain they are without relying on the order they are read in.
    """
    records = []
    for locus, seq in (("TRA", alpha_seq), ("TRB", beta_seq)):
        seq = (seq or "").strip().upper()
        if not seq:
            continue
        records.append(f">{name}|{locus}|{len(seq)}aa\n{wrap(seq)}")
    if not records:
        return ""
    return "\n".join(records) + "\n"


def tcr_fasta_from_structure(info, pdb_content, name="TCR"):
    """
    The FASTA for a predicted structure, preferring the folded sequences.

    `info` is the structure endpoint's response. It carries alpha_seq/beta_seq
    when the request came from V/J/CDR3 genes or full sequences; falling back to
    the coordinates covers a response from an older backend. Returns "" when
    neither source yields a sequence, which the caller shows as no download
    rather than an empty file.
    """
    info = info or {}
    alpha = (info.get("alpha_seq") or "").strip().upper()
    beta = (info.get("beta_seq") or "").strip().upper()
    if not (alpha and beta):
        from_pdb = sequences_from_pdb(pdb_content)
        alpha = alpha or from_pdb.get(ALPHA_CHAIN_ID, "")
        beta = beta or from_pdb.get(BETA_CHAIN_ID, "")
    return tcr_fasta(alpha, beta, name=name)
