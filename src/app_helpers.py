import pandas as pd
import numpy as np
import os
import streamlit as st
from src.hla_data import COMMON_ALLELES, HLA_PSEUDO_SEQUENCES

SYNTHETIC_CAVEAT = (
    "Synthetic CDR3s are random strings with a short motif inserted. They do "
    "not reproduce the V/J germline structure or junctional statistics of real "
    "repertoires, so models trained on them are not informative about real "
    "performance — use this mode for exercising the interface only."
)

# Clinical TCR Controls (Positive Controls)
CLINICAL_CONTROLS = pd.DataFrame({
    'cdr3': ['CAVRPLYGGSYIPTF', 'CASSYVGNTGELF', 'CAVRPTGGSYIPTF', 'CASSLSFGTEAFF', 'CASSLGETQYF'],
    'epitope': ['NY-ESO-1', 'NY-ESO-1', 'MART-1', 'MART-1', 'MAGE-A4'],
    # Cognate peptide and restricting allele for each control. Without these the
    # controls carry NaN through concatenation, which breaks both the affinity
    # featuriser and JSON serialisation of the training payload.
    'peptide': ['SLLMWITQC', 'SLLMWITQC', 'ELAGIGILTV', 'ELAGIGILTV', 'GVYDGREHTV'],
    'mhc_allele': ['HLA-A*02:01'] * 5,
    'antigen_gene': ['NYESO1', 'NYESO1', 'MLANA', 'MLANA', 'MAGEA4'],
    'v_beta': ['TRBV6-5', 'TRBV6-5', 'TRBV19', 'TRBV19', 'TRBV19'],
    'j_beta': ['TRBJ2-2', 'TRBJ2-2', 'TRBJ1-1', 'TRBJ1-1', 'TRBJ1-1'],
    'cdr3_alpha': ['CAVRPLYGGSYIPTF', 'CAVRPLYGGSYIPTF', 'CAVRPTGGSYIPTF', 'CAVRPTGGSYIPTF', 'CAVMDSNYQLIW'],
    'v_alpha': ['TRAV21', 'TRAV21', 'TRAV21', 'TRAV21', 'TRAV12-1'],
    'j_alpha': ['TRAJ33', 'TRAJ33', 'TRAJ33', 'TRAJ33', 'TRAJ33'],
    'reference': ['NY-ESO-1 (1G4 Alpha)', 'NY-ESO-1 (1G4 Beta)', 'MART-1 (DMF5 Alpha)', 'MART-1 (DMF5 Beta)', 'MAGE-A4 Consensus'],
    'is_control': [True] * 5
})

def generate_synthetic_data(n_lib=10000, n_pat=5000, n_hel=5000):
    """Generates a larger synthetic dataset with paired alpha/beta motifs and VJ info."""
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    antigens = ['MAGE-A4', 'EGFR', 'KRAS', 'NY-ESO-1', 'CONTROL']
    
    motifs = {
        'MAGE-A4': 'LGET',
        'EGFR': 'APGT',
        'KRAS': 'SLGY',
        'NY-ESO-1': 'GTLV',
        'CONTROL': 'RAND'
    }
    
    antigen_peptides = {
        'MAGE-A4': 'GVYDGREHTV',
        'EGFR': 'ITDFGLAKLL',
        'KRAS': 'VVVGADGVGK',
        'NY-ESO-1': 'SLLMWITQC',
        'CONTROL': 'GILGFVFTL'
    }
    
    hla_alleles = COMMON_ALLELES
    
    va_names = ['TRAV1-1', 'TRAV12-1', 'TRAV21', 'TRAV38-1']
    ja_names = ['TRAJ1', 'TRAJ33', 'TRAJ49']
    vb_names = ['TRBV19', 'TRBV28', 'TRBV7-9', 'TRBV5-1']
    jb_names = ['TRBJ1-1', 'TRBJ2-1', 'TRBJ1-5']
    
    def rand_seq(motif=None, length=12):
        if motif:
            base = "".join(np.random.choice(list(amino_acids), size=length-2-len(motif)))
            pos = np.random.randint(0, len(base) + 1)
            return "C" + base[:pos] + motif + base[pos:] + "F"
        return "C" + "".join(np.random.choice(list(amino_acids), size=length-2)) + "F"

    sequences, epitopes, peptides, h_alleles = [], [], [], []
    va, ja, cdr3a = [], [], []
    vb, jb = [], []
    
    for _ in range(n_lib):
        antigen = np.random.choice(antigens)
        if np.random.random() > 0.5:
            sequences.append(rand_seq(motif=motifs[antigen]))
        else:
            sequences.append(rand_seq())
        epitopes.append(antigen)
        peptides.append(antigen_peptides[antigen])
        h_alleles.append(np.random.choice(hla_alleles))
        va.append(np.random.choice(va_names))
        ja.append(np.random.choice(ja_names))
        cdr3a.append(rand_seq())
        vb.append(np.random.choice(vb_names))
        jb.append(np.random.choice(jb_names))
        
    lib_df = pd.DataFrame({
        'cdr3': sequences,
        'peptide': peptides,
        'epitope': epitopes,
        'antigen_gene': ['GENE' for _ in range(n_lib)],
        'mhc_allele': h_alleles,
        'v_beta': vb,
        'j_beta': jb,
        'cdr3_alpha': cdr3a,
        'v_alpha': va,
        'j_alpha': ja,
        'is_control': [False] * n_lib
    })
    
    lib_df = pd.concat([CLINICAL_CONTROLS, lib_df], ignore_index=True)
    # Columns present in only one of the two frames (e.g. 'reference') leave
    # NaN behind, which is not JSON-serialisable when the library is posted to
    # the backend.
    lib_df['reference'] = lib_df['reference'].fillna('')
    lib_df['is_control'] = lib_df['is_control'].fillna(False).astype(bool)
    
    pat_sequences = [rand_seq() for _ in range(n_pat)]
    pat_counts = np.random.lognormal(mean=1.5, sigma=1.0, size=n_pat).astype(int) + 1
    
    pat_df = pd.DataFrame({
        'cdr3': pat_sequences,
        'count': pat_counts
    })
    
    mage_lib = lib_df[lib_df['epitope'] == 'MAGE-A4']['cdr3'].tolist()
    egfr_lib = lib_df[lib_df['epitope'] == 'EGFR']['cdr3'].tolist()
    
    if mage_lib:
        n_active = min(10, len(mage_lib))
        active_mage = np.random.choice(mage_lib, size=n_active, replace=False)
        active_counts = np.random.randint(1000, 5000, size=n_active)
        pat_df = pd.concat([pat_df, pd.DataFrame({'cdr3': active_mage, 'count': active_counts})], ignore_index=True)
    
    if egfr_lib:
        n_active = min(5, len(egfr_lib))
        active_egfr = np.random.choice(egfr_lib, size=n_active, replace=False)
        active_counts = np.random.randint(500, 1500, size=n_active)
        pat_df = pd.concat([pat_df, pd.DataFrame({'cdr3': active_egfr, 'count': active_counts})], ignore_index=True)
        
    control_expansion = pd.DataFrame({
        'cdr3': CLINICAL_CONTROLS['cdr3'].tolist(),
        'count': [5000, 4500, 4000, 3500, 3000]
    })
    pat_df = pd.concat([pat_df, control_expansion], ignore_index=True)
        
    hel_sequences = [rand_seq() for _ in range(n_hel)]
    hel_counts = np.random.lognormal(mean=1.5, sigma=1.0, size=n_hel).astype(int) + 1
    
    hel_df = pd.DataFrame({
        'cdr3': hel_sequences,
        'count': hel_counts
    })
    
    return lib_df, pat_df, hel_df

def load_data(use_mock=True, use_large_mock=False, n_synth=1000, n_patient=500, n_healthy=500, library_file=None, patient_file=None, healthy_file=None):
    if use_mock:
        if (use_large_mock and (st.session_state.get('current_n_synth', 0) != n_synth or 
                                 st.session_state.get('current_n_pat', 0) != n_patient or
                                 st.session_state.get('current_n_hel', 0) != n_healthy)):
            st.session_state.lib = None
        
        if st.session_state.get('lib', None) is not None:
            return st.session_state.lib, st.session_state.pat, st.session_state.hel

        if use_large_mock:
            with st.spinner(f"Generating synthetic datasets (Library: {n_synth}, Patient: {n_patient}, Healthy: {n_healthy})..."):
                lib, pat, hel = generate_synthetic_data(n_lib=n_synth, n_pat=n_patient, n_hel=n_healthy)
                st.session_state.lib, st.session_state.pat, st.session_state.hel = lib, pat, hel
                st.session_state.current_n_synth = n_synth
                st.session_state.current_n_pat = n_patient
                st.session_state.current_n_hel = n_healthy
                return lib, pat, hel
        
        library_df = pd.DataFrame({
            'cdr3': ['CASSLGETQYF', 'CASSLAPGTTNEKLFF', 'CASSYSLGYTF', 'CAWGQGTLVTVSS', 'CASSLRGTEAFF'],
            'peptide': ['GVYDGREHTV', 'ITDFGLAKLL', 'VVVGADGVGK', 'SLLMWITQC', 'GILGFVFTL'],
            'epitope': ['MAGE-A4', 'EGFR', 'KRAS', 'NY-ESO-1', 'CONTROL'],
            'antigen_gene': ['MAGEA4', 'EGFR', 'KRAS', 'NYESO1', 'NONE'],
            'mhc_allele': ['HLA-A*02:01', 'HLA-A*02:01', 'HLA-A*24:02', 'HLA-A*02:01', 'HLA-A*01:01'],
            'v_beta': ['TRBV19', 'TRBV28', 'TRBV7-9', 'TRBV5-1', 'TRBV19'],
            'j_beta': ['TRBJ1-1', 'TRBJ2-1', 'TRBJ1-5', 'TRBJ1-1', 'TRBJ2-7'],
            'cdr3_alpha': ['CAVMDSNYQLIW', 'CAASGGSYIPTF', 'CAVNSGTYKYIF', 'CAVDSGTYKYIF', 'CAVMDSNYQLIW'],
            'v_alpha': ['TRAV12-1', 'TRAV1-1', 'TRAV21', 'TRAV38-1', 'TRAV12-1'],
            'j_alpha': ['TRAJ33', 'TRAJ1', 'TRAJ49', 'TRAJ49', 'TRAJ33']
        })
        patient_df = pd.DataFrame({
            'cdr3': ['CASSLGETQYF', 'CASSLAPGTTNEKLFF', 'RANDOM1', 'RANDOM2', 'RANDOM3', 'CASSYSLGYTF', 'UNKNOWN1'],
            'count': [500, 50, 10, 5, 2, 80, 20]
        })
        healthy_df = pd.DataFrame({
            'cdr3': ['CASSLGETQYF', 'CASSLAPGTTNEKLFF', 'RANDOM1', 'HEALTHY1', 'HEALTHY2'],
            'count': [2, 5, 100, 200, 150]
        })
        st.session_state.lib, st.session_state.pat, st.session_state.hel = library_df, patient_df, healthy_df
        return library_df, patient_df, healthy_df
    else:
        if os.path.exists("data/processed_tcr_library.csv") and not library_file:
            library_df = pd.read_csv("data/processed_tcr_library.csv")
        elif library_file:
            library_df = pd.read_csv(library_file)
        else:
            return None, None, None
            
        if patient_file and healthy_file:
            patient_df = pd.read_csv(patient_file)
            healthy_df = pd.read_csv(healthy_file)
        else:
            _, patient_df, healthy_df = generate_synthetic_data(n_lib=n_synth)
            
    return library_df, patient_df, healthy_df
