import numpy as np
from Bio.Align import substitution_matrices

class TCRFeaturizer:
    """
    Converts amino acid sequences (CDR3) into numerical feature vectors.
    """
    
    AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

    # Physicochemical properties from literature (normalized)
    # [Hydrophobicity (Kyte-Doolittle), pI (Isoelectric point), MW, Charge (at pH 7), Polarity]
    AA_PROPERTIES = {
        'A': [ 0.18, 0.60, 0.09, 0.0, 0.0],
        'R': [-0.45, 1.00, 0.66, 1.0, 1.0],
        'N': [-0.35, 0.54, 0.35, 0.0, 1.0],
        'D': [-0.35, 0.30, 0.36, -1.0, 1.0],
        'C': [ 0.25, 0.51, 0.28, 0.0, 0.0],
        'E': [-0.35, 0.32, 0.44, -1.0, 1.0],
        'Q': [-0.35, 0.57, 0.46, 0.0, 1.0],
        'G': [-0.04, 0.60, 0.00, 0.0, 0.0],
        'H': [-0.32, 0.76, 0.52, 0.5, 1.0],
        'I': [ 0.45, 0.60, 0.48, 0.0, 0.0],
        'L': [ 0.38, 0.60, 0.48, 0.0, 0.0],
        'K': [-0.39, 0.97, 0.55, 1.0, 1.0],
        'M': [ 0.19, 0.57, 0.56, 0.0, 0.0],
        'F': [ 0.28, 0.55, 0.61, 0.0, 0.0],
        'P': [-0.16, 0.63, 0.29, 0.0, 0.0],
        'S': [-0.08, 0.57, 0.21, 0.0, 1.0],
        'T': [-0.07, 0.56, 0.33, 0.0, 1.0],
        'W': [-0.09, 0.59, 0.88, 0.0, 1.0],
        'Y': [-0.13, 0.57, 0.71, 0.0, 1.0],
        'V': [ 0.42, 0.60, 0.39, 0.0, 0.0],
    }

    def __init__(self, max_len=20):
        self.max_len = max_len
        self.blosum62 = substitution_matrices.load("BLOSUM62")

    @staticmethod
    def _aligned_rows(sequence, target_len):
        """
        Place each residue in its row, splitting the padding across the middle.

        Both ends of a CDR3 are germline — the V-side C/`CAS…` and the J-side
        `…F` — and the length varies in the hypervariable middle between them.
        Padding on the right instead puts those anchors in a different row for
        every length, so one column holds the V stem of a 20-mer and mid-loop
        of a 12-mer, and no column means the same thing across the library.
        Splitting the pad pins both anchors to fixed rows and lines the
        contact residues up against the gap from either side.

        Over-length sequences lose residues from the middle for the same
        reason: the library admits CDR3s up to 25 residues while the chain
        block is 20, and truncating the tail would drop the J anchor.
        """
        kept = min(len(sequence), target_len)
        n_left = (kept + 1) // 2
        n_right = kept - n_left
        for i, aa in enumerate(sequence[:n_left]):
            yield i, aa
        for i, aa in enumerate(sequence[len(sequence) - n_right:]):
            yield target_len - n_right + i, aa

    def encode_one_hot(self, sequence):
        """Simple one-hot encoding with padding."""
        return self.encode_sequence(sequence, method="one_hot")

    def encode_blosum62(self, sequence):
        """Encodes sequence using BLOSUM62 substitution matrix values."""
        return self.encode_sequence(sequence, method="blosum62")

    def encode_physicochemical(self, sequence):
        """Encodes sequence using properties (Hydrophobicity, pI, MW, etc.)."""
        return self.encode_sequence(sequence, method="physicochemical")

    def encode_sequence(self, sequence, length=None, method="blosum62"):
        """Generic sequence encoder for any length and purpose."""
        target_len = length or self.max_len
        if method == "esm2":
            import torch
            from transformers import AutoTokenizer, EsmModel
            if not hasattr(self, '_esm_model'):
                self._esm_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
                self._esm_model = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D")
                self._esm_model.eval()
            with torch.no_grad():
                inputs = self._esm_tokenizer(str(sequence), return_tensors="pt")
                outputs = self._esm_model(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            return embeddings
        elif method == "blosum62":
            encoding = np.zeros((target_len, 20))
            for i, aa in self._aligned_rows(sequence, target_len):
                if aa in self.AMINO_ACIDS:
                    for j, target_aa in enumerate(self.AMINO_ACIDS):
                        encoding[i, j] = self.blosum62.get((aa, target_aa), -4)
        elif method == "physicochemical":
            n_props = 5
            encoding = np.zeros((target_len, n_props))
            for i, aa in self._aligned_rows(sequence, target_len):
                if aa in self.AA_PROPERTIES:
                    encoding[i, :] = self.AA_PROPERTIES[aa]
        else: # one-hot
            encoding = np.zeros((target_len, len(self.AMINO_ACIDS)))
            for i, aa in self._aligned_rows(sequence, target_len):
                if aa in self.AMINO_ACIDS:
                    encoding[i, self.AMINO_ACIDS.index(aa)] = 1
        return encoding.flatten()

    def get_features(self, sequences, method="blosum62", length=None):
        """Batch encode sequences of a specific length."""
        if method == "esm2":
            import torch
            from transformers import AutoTokenizer, EsmModel
            if not hasattr(self, '_esm_model'):
                self._esm_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
                self._esm_model = EsmModel.from_pretrained("facebook/esm2_t6_8M_UR50D")
                self._esm_model.eval()
            
            features = []
            batch_size = 100
            sequences_str = [str(s) for s in sequences]
            for i in range(0, len(sequences_str), batch_size):
                batch_seqs = sequences_str[i:i+batch_size]
                with torch.no_grad():
                    inputs = self._esm_tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True)
                    outputs = self._esm_model(**inputs)
                    attention_mask = inputs['attention_mask'].unsqueeze(-1)
                    val = outputs.last_hidden_state * attention_mask
                    sum_embeddings = val.sum(dim=1)
                    sum_mask = attention_mask.sum(dim=1).clamp(min=1e-9)
                    mean_embeddings = sum_embeddings / sum_mask
                    features.append(mean_embeddings.cpu().numpy())
            return np.vstack(features) if features else np.empty((0, 320))
            
        features = []
        for seq in sequences:
            features.append(self.encode_sequence(seq, length=length, method=method))
        return np.array(features)

if __name__ == "__main__":
    # Demonstration
    featurizer = TCRFeaturizer()
    example_seq = "CASSLGETQYF"
    features = featurizer.encode_blosum62(example_seq)
    print(f"Encoded '{example_seq}' into vector of shape {features.shape}")
