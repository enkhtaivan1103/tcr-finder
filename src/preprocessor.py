import pandas as pd
import re

class TCRPreprocessor:
    """
    Cleans and filters TCR sequences and their associated antigens.
    """
    
    # Common cancer antigens of interest for the user
    CANCER_ANTIGENS = ["EGFR", "KRAS", "MAGE-A4", "NY-ESO-1", "MART1", "gp100", "CEA"]

    def __init__(self):
        pass

    def clean_sequences(self, df):
        """Removes invalid sequences and normalizes amino acids."""
        df = df.copy()

        # Uppercase before validating, so lowercase input is kept rather than
        # silently dropped by the amino-acid check below.
        df['cdr3'] = df['cdr3'].astype(str).str.strip().str.upper()
        if 'epitope' in df.columns:
            df['epitope'] = df['epitope'].astype(str).str.strip().str.upper()

        # 1. Ensure CDR3 contains only standard amino acids
        valid_aa = re.compile(r'^[ACDEFGHIKLMNPQRSTVWY]+$')
        df = df[df['cdr3'].str.match(valid_aa, na=False)]

        # 2. Filter by length (typically CDR3 is 8-20 residues)
        df = df[df['cdr3'].str.len().between(8, 25)]

        return df.reset_index(drop=True)

    def filter_by_antigen(self, df, search_term=None):
        """Filters dataset for specific cancer antigens."""
        if search_term:
            # Case-insensitive partial match
            return df[df['antigen_gene'].str.contains(search_term, case=False, na=False)]
        
        # Filter for the pre-defined list or common cancer keywords
        mask = df['antigen_gene'].str.contains('|'.join(self.CANCER_ANTIGENS), case=False, na=False)
        return df[mask]

if __name__ == "__main__":
    # Example usage
    try:
        df = pd.read_csv("data/processed_tcr_library.csv")
        processor = TCRPreprocessor()
        df_cleaned = processor.clean_sequences(df)
        df_cancer = processor.filter_by_antigen(df_cleaned)
        
        df_cancer.to_csv("data/cancer_specific_tcr_library.csv", index=False)
        print(f"Saved {len(df_cancer)} cancer-specific records to data/cancer_specific_tcr_library.csv")
    except FileNotFoundError:
        print("Raw dataset not found. Please run data_loader.py first.")
