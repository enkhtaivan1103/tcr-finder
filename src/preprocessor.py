import re


class TCRPreprocessor:
    """
    Validates TCR CDR3 sequences: standard residues only, plausible length.

    There used to be a `filter_by_antigen` here, selecting rows whose
    `antigen_gene` matched a hard-coded cancer-antigen list. It was removed
    rather than fixed. Nothing called it, and both halves of it were wrong
    against the library this package actually builds: `antigen_gene` is not in
    `data_loader.LIBRARY_COLUMNS` (source gene columns are folded into
    `epitope` by `library_sources`), so the call raised KeyError; and the list
    spelled the genes `MAGE-A4` / `NY-ESO-1` / `MART1` where the library
    carries `MAGEA4` / `NYESO1` / `MLANA`, so even against a frame that had
    the column the substring match would have returned nothing for three of
    the seven. Antigen selection now happens where the data is known: the
    sidebar's antigen picker, over the `epitope` values present in the loaded
    library.
    """

    # Standard 20 residues. Anything else — X, B, Z, a stop, a gap — means the
    # record is not a usable protein sequence, not that one position is
    # uncertain: featurising it would put a zero block where a residue belongs.
    VALID_AA = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')

    # A CDR3 outside this range is a parsing artifact rather than a short or
    # long loop — usually a full-length chain or a truncated field.
    MIN_LEN = 8
    MAX_LEN = 25

    def clean_sequences(self, df):
        """Removes invalid sequences and normalizes amino acids."""
        df = df.copy()

        # Uppercase before validating, so lowercase input is kept rather than
        # silently dropped by the amino-acid check below.
        df['cdr3'] = df['cdr3'].astype(str).str.strip().str.upper()
        if 'epitope' in df.columns:
            df['epitope'] = df['epitope'].astype(str).str.strip().str.upper()

        # 1. Ensure CDR3 contains only standard amino acids
        df = df[df['cdr3'].str.match(self.VALID_AA, na=False)]

        # 2. Filter by length (typically CDR3 is 8-20 residues)
        df = df[df['cdr3'].str.len().between(self.MIN_LEN, self.MAX_LEN)]

        # 3. The alpha chain is held to the same standard, but failing it
        # empties the field rather than dropping the row: the clone is still a
        # valid beta-only record, and only the paired model has to skip it.
        # Left in place, an unencodable alpha would be featurised as a block of
        # zeros — a receptor with no alpha chain, scored as though it had one.
        if 'cdr3_alpha' in df.columns:
            alpha = df['cdr3_alpha'].astype(str).str.strip().str.upper()
            usable = (alpha.str.match(self.VALID_AA, na=False)
                      & alpha.str.len().between(self.MIN_LEN, self.MAX_LEN))
            df['cdr3_alpha'] = alpha.where(usable)

        return df.reset_index(drop=True)
