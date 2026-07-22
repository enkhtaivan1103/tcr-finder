import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import time
import httpx
import streamlit.components.v1 as components

# --- Configuration ---
API_URL = os.getenv("TCR_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="TCR Sequence Finder",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Backend Health Check ---
# Cached so the probe does not run again on every widget interaction, which
# would add its timeout to each rerun while the backend is down.
@st.cache_data(ttl=15, show_spinner=False)
def check_backend(url):
    try:
        resp = httpx.get(url, timeout=2.0)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


backend_online, backend_info = check_backend(API_URL)

if not backend_online:
    st.error(
        "⚠️ **FastAPI backend is offline.** Start it in a terminal with:\n\n"
        "`uvicorn main_api:app --host 127.0.0.1 --port 8000 --reload`"
    )
elif not backend_info.get("stitchr_available", True):
    st.warning(
        f"⚠️ **DNA assembly unavailable:** {backend_info.get('stitchr_message', '')}\n\n"
        "Training and scoring still work; only construct assembly is affected."
    )

# --- Custom CSS for Premium Dark Look ---
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background-color: #0E1117 !important;
        color: #FAFAFA !important;
    }
    [data-testid="stSidebar"] {
        background-color: #1A1C23 !important;
        border-right: 1px solid #2B313E;
    }
    .stApp {
        background-color: #0E1117 !important;
    }
    h1, h2, h3, h4, h5, h6, [data-testid="stHeader"] {
        color: #00D1FF !important;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    p, span, label, .stText {
        color: #E2E2E2 !important;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.2em;
        background: linear-gradient(135deg, #00D1FF, #0072FF) !important;
        color: white !important;
        font-weight: bold;
        border: none;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 209, 255, 0.4);
        color: #ffffff !important;
    }
    div[data-testid="metric-container"] {
        background-color: #1A1C23 !important;
        border: 1px solid #2B313E !important;
        padding: 20px !important;
        border-radius: 12px !important;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3) !important;
    }
    [data-testid="stMetricValue"] {
        color: #00D1FF !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #A9ADC1 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab-list"] button {
        color: #A9ADC1 !important;
        font-size: 1.1rem;
        border: none;
    }
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #00D1FF !important;
        border-bottom: 2px solid #00D1FF !important;
    }
    .streamlit-expanderHeader {
        background-color: #1A1C23 !important;
        color: #00D1FF !important;
    }
    code {
        background-color: #262730 !important;
        color: #00D1FF !important;
    }
</style>
""", unsafe_allow_html=True)

st.title("🧬 TCR Sequence Finder")
st.markdown("""
Identify cancer-specific TCR sequences with high expansion and specificity scores. 
This tool uses a decoupled **FastAPI backend** and machine learning to rank TCR clones.
""")

# --- Helper function for 3Dmol visualization ---
def render_3d_complex(pdb_data):
    html_content = f"""
    <div id="3dviewer" style="height: 400px; width: 100%; position: relative; border-radius: 8px; border: 1px solid #2B313E;"></div>
    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
        $(document).ready(function() {{
            let element = $('#3dviewer');
            let config = {{ backgroundColor: '#1A1C23' }};
            let viewer = $3Dmol.createViewer(element, config);
            let pdbData = `{pdb_data.replace('`', '\\`').replace('\n', '\\n')}`;
            viewer.addModel(pdbData, "pdb");
            viewer.setStyle({{chain: 'A'}}, {{cartoon: {{color: '#00FFAA'}}}});
            viewer.setStyle({{chain: 'B'}}, {{cartoon: {{color: '#00D1FF'}}}});
            viewer.setStyle({{chain: 'C'}}, {{stick: {{colorscheme: 'redCarbon', radius: 0.4}}}});
            viewer.setStyle({{chain: 'D'}}, {{cartoon: {{color: '#707070'}}}});
            viewer.zoomTo();
            viewer.render();
        }});
    </script>
    """
    components.html(html_content, height=420)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    use_mock = st.checkbox("Use Mock Data", value=True)
    use_large_mock = False
    if use_mock:
        use_large_mock = st.checkbox("Use Large Synthetic Dataset (1,000+ seqs)", value=False)
        if use_large_mock:
            st.subheader("Synthetic Dataset Scaling")
            n_synth = st.select_slider("Library Scale", options=[1000, 5000, 10000, 50000, 100000], value=10000)
            n_patient = st.select_slider("Patient Repertoire Scale", options=[100, 1000, 5000, 20000, 50000, 100000], value=5000)
            n_healthy = st.select_slider("Healthy Repertoire Scale", options=[100, 1000, 5000, 20000, 50000, 100000], value=5000)
    
    if not (use_mock and use_large_mock):
        n_synth = 1000
        n_patient = 500
        n_healthy = 500
    
    st.divider()
    st.subheader("Model Parameters")
    n_estimators = st.slider("RF Estimators", 50, 500, 100)
    test_size = st.slider("Test Split Size", 0.1, 0.4, 0.2)
    feat_method = st.selectbox("Featurization Method", ["blosum62", "esm2", "physicochemical", "one-hot"])
    group_mode = st.selectbox(
        "Train/test grouping", ["cdr3", "similarity"],
        help="How rows are grouped so that related sequences cannot land in "
             "both train and test. 'cdr3' keeps identical sequences together; "
             "'similarity' also keeps sequences within one edit together, which "
             "is stricter but can collapse a repertoire into one component.",
    )

    st.divider()
    st.info(f"API Backend URL: {API_URL}")

# --- Load Data Helpers ---
from src.app_helpers import (
    CLINICAL_CONTROLS, SYNTHETIC_CAVEAT, generate_synthetic_data, load_data)
from src.hla_data import COMMON_ALLELES

lib, pat, hel = load_data(
    use_mock=use_mock,
    use_large_mock=use_large_mock if use_mock else False,
    n_synth=n_synth,
    n_patient=n_patient,
    n_healthy=n_healthy
)

# --- Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🧠 Training", "🎯 Results", "🔗 Affinity & 3D Test", "📖 Documentation"])

with tab1:
    st.subheader("Data Overview")
    if use_mock:
        st.warning(f"**Mock data mode.** {SYNTHETIC_CAVEAT}")
    if lib is not None:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Library Size", f"{len(lib):,}")
        with col2:
            st.metric("Patient Repertoire", f"{len(pat):,}")
        with col3:
            st.metric("Healthy Repertoire", f"{len(hel):,}")
            
        st.markdown("### Preview: TCR Library")
        st.dataframe(lib.head(), use_container_width=True)
        fig_lib = px.pie(lib, names='epitope', title='Antigen Distribution in Library')
        st.plotly_chart(fig_lib, use_container_width=True)

with tab2:
    st.subheader("Model Training")
    if lib is not None:
        available_antigens = sorted(lib['epitope'].unique().tolist())
        selected_antigens = st.multiselect(
            "Select Target Antigens for Training", 
            available_antigens, 
            default=available_antigens
        )
        
        if st.button("Start Training"):
            if not selected_antigens:
                st.error("Please select at least one antigen for training.")
            else:
                with st.spinner("Training models on FastAPI backend..."):
                    try:
                        payload = {
                            "library_data": lib.to_dict(orient="records"),
                            "target_antigens": selected_antigens,
                            "n_estimators": n_estimators,
                            "test_size": test_size,
                            "feat_method": feat_method,
                            "group_mode": group_mode,
                            # Healthy-donor CDR3s serve as non-binders for the
                            # affinity model, which is more reliable than
                            # shuffling pairs within the library.
                            "background_cdr3": (
                                hel["cdr3"].astype(str).tolist()
                                if hel is not None else None),
                        }
                        resp = httpx.post(f"{API_URL}/api/v1/train", json=payload, timeout=None)
                        if resp.status_code == 200:
                            data = resp.json()
                            st.session_state.model_trained = True
                            st.session_state.metrics = data["metrics"]
                            st.session_state.affinity_metrics = data.get("affinity_metrics")
                            st.session_state.affinity_error = data.get("affinity_error")
                            st.session_state.antigens = data["antigens"]
                            st.success("Models trained on backend server.")
                        else:
                            st.error(f"Backend failed: {resp.text}")
                    except Exception as e:
                        st.error(f"Failed to communicate with API backend: {e}")

        if st.session_state.get("model_trained", False):
            m = st.session_state.metrics

            st.markdown("### Specificity Model")
            if m.get("accuracy") is None:
                st.warning(f"Not evaluated — {m.get('evaluation')}")
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{m['accuracy']:.2%}")
                baseline = m.get("majority_class_baseline")
                c2.metric(
                    "Majority baseline",
                    f"{baseline:.2%}" if baseline is not None else "n/a",
                    delta=f"{(m['accuracy'] - baseline):+.2%}" if baseline is not None else None,
                    help="Accuracy of always predicting the most common antigen. "
                         "Accuracy is only meaningful relative to this.",
                )
                c3.metric(
                    "Macro F1", f"{m['macro_f1']:.3f}",
                    help="Averaged equally over antigens, so rare antigens count "
                         "as much as common ones. Usually the honest headline "
                         "number on imbalanced repertoire data.",
                )
                c4.metric(
                    "ROC-AUC", f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "n/a")

                if baseline is not None and m["accuracy"] - baseline < 0.01:
                    st.warning(
                        f"Accuracy is within one point of the majority-class "
                        f"baseline ({baseline:.1%}). The model is barely "
                        f"outperforming always guessing the most common antigen "
                        f"— read Macro F1 instead."
                    )

                g = m.get("grouping", {})
                st.caption(
                    f"{m.get('evaluation')} · {m.get('n_train')} train / "
                    f"{m.get('n_test')} test · {g.get('n_clusters')} groups from "
                    f"{g.get('n_sequences')} sequences"
                )
                if g.get("fell_back"):
                    st.info(f"Grouping note: {g.get('note')}")

            st.markdown("### Affinity Model")
            am = st.session_state.get("affinity_metrics")
            if st.session_state.get("affinity_error"):
                st.error(f"Affinity model failed to train: {st.session_state.affinity_error}")
            elif am:
                c1, c2, c3 = st.columns(3)
                c1.metric("ROC-AUC", f"{am['roc_auc']:.3f}" if am.get("roc_auc") is not None else "n/a")
                c2.metric("Avg precision", f"{am['average_precision']:.3f}" if am.get("average_precision") is not None else "n/a")
                c3.metric("Positives / negatives", f"{am.get('n_positive', 0):,} / {am.get('n_negative', 0):,}")
                st.caption(
                    f"Negatives from {am.get('negative_source')} · "
                    f"{am.get('n_dropped_unusable_hla', 0)} rows dropped for "
                    f"unusable HLA · peptide-only AUC "
                    f"{am.get('peptide_shortcut_auc'):.3f}" if am.get("peptide_shortcut_auc") is not None else ""
                )
                if am.get("warning"):
                    st.warning(f"⚠️ {am['warning']}")

            st.info(f"Target antigens: {', '.join(st.session_state.antigens)}")

with tab3:
    st.subheader("Active TCR Candidates")
    if st.session_state.get("model_trained", False) and pat is not None and hel is not None:
        target_antigen = st.selectbox("Select Target Antigen for Scoring", ["None"] + list(st.session_state.antigens))
        
        if st.button("Run Analysis"):
            with st.spinner("Analyzing repertoires and scoring clones on backend..."):
                try:
                    payload = {
                        "patient_data": pat.to_dict(orient="records"),
                        "healthy_data": hel.to_dict(orient="records"),
                        "target_antigen": None if target_antigen == "None" else target_antigen
                    }
                    resp = httpx.post(f"{API_URL}/api/v1/analyze", json=payload, timeout=None)
                    if resp.status_code == 200:
                        st.session_state.results = pd.DataFrame(resp.json())
                        st.success("Analysis complete!")
                    else:
                        st.error(f"Backend failed: {resp.text}")
                except Exception as e:
                    st.error(f"API Error: {e}")
            
        if st.session_state.get("results", None) is not None:
            res = st.session_state.results
            st.dataframe(res.head(20), use_container_width=True)
            
            # --- Clinical Benchmarking ---
            st.divider()
            st.subheader("🏆 Clinical Benchmarking")
            st.markdown("Comparing newly identified candidates with clinically established gold-standard TCRs (e.g. 1G4, DMF5).")
            
            benchmark_results = res.merge(
                CLINICAL_CONTROLS[['cdr3', 'reference']], 
                on='cdr3', 
                how='inner'
            )
            
            if not benchmark_results.empty:
                st.dataframe(
                    benchmark_results[['reference', 'cdr3', 'specificity_score', 'expansion_index', 'effectiveness_score']].sort_values('effectiveness_score', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
                top_benchmark_score = benchmark_results['effectiveness_score'].max()
                new_clones = res[~res['cdr3'].isin(CLINICAL_CONTROLS['cdr3'].tolist())]
                outperformers = new_clones[new_clones['effectiveness_score'] > top_benchmark_score]

                if not outperformers.empty:
                    st.info(
                        f"{len(outperformers)} candidates score above the highest "
                        f"clinical control on this heuristic. The effectiveness "
                        f"score combines expansion with a predicted specificity "
                        f"probability; it is a triage ranking for wet-lab "
                        f"follow-up, not evidence of greater clinical efficacy "
                        f"than the validated TCRs it is being compared against."
                    )
            else:
                st.info("ℹ️ Clinical controls not detected in the current analysis. Ensure 'Use Mock Data' is enabled.")

            st.divider()
            st.subheader("Visual Analysis")
            
            # 1. Bubble Chart: Expansion vs Specificity
            fig_bubble = px.scatter(
                res, 
                x="expansion_index", 
                y="specificity_score",
                size="count_patient", 
                color="effectiveness_score",
                hover_name="cdr3",
                log_x=True,
                title="TCR Expansion vs. Predicted Specificity",
                labels={"expansion_index": "Expansion Index (log)", "specificity_score": "Specificity Score"}
            )
            st.plotly_chart(fig_bubble, use_container_width=True)
            
            # 2. Top Clones Comparison
            top_n = res.head(10)
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(name='Patient Freq', x=top_n['cdr3'], y=top_n['frequency_patient']))
            fig_bar.add_trace(go.Bar(name='Healthy Freq', x=top_n['cdr3'], y=top_n['frequency_healthy']))
            fig_bar.update_layout(barmode='group', title="Top 10 High-Effectiveness Clones: Repertoire Comparison")
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # Synthesis section
            st.divider()
            st.subheader("🧬 DNA Synthesis Construct Assembly")
            st.caption(
                "Builds a bicistronic alpha-2A-beta construct from germline "
                "IMGT V/J/C sequences via stitchr. V, J and constant regions are "
                "germline nucleotide sequence; only the CDR3 junction is "
                "back-translated, using human codon usage."
            )

            required_cols = {"v_alpha", "j_alpha", "cdr3_alpha", "v_beta", "j_beta"}
            if not required_cols.issubset(lib.columns):
                st.info(
                    "The current library has no V/J gene columns "
                    f"(needs {', '.join(sorted(required_cols))}), so constructs "
                    "cannot be assembled from it. The mock and synthetic "
                    "datasets include them."
                )
            else:
                selected_tcr = st.selectbox(
                    "Select Candidate for DNA Assembly", res.head(5)['cdr3'].tolist())
                c1, c2, c3 = st.columns(3)
                linker = c1.selectbox("2A linker", ["T2A", "P2A", "E2A", "F2A"])
                add_kozak = c2.checkbox("Add Kozak (5')", value=True)
                add_stop = c3.checkbox("Add stop codon (3')", value=True)

                if st.button("Generate Full-Length DNA"):
                    matches = lib[lib['cdr3'] == selected_tcr]
                    if matches.empty:
                        st.error(
                            f"'{selected_tcr}' has no V/J annotation in the "
                            f"library, so it cannot be stitched.")
                    else:
                        cand_info = matches.iloc[0]
                        with st.spinner("Stitching construct via stitchr..."):
                            try:
                                payload = {
                                    "v_alpha": cand_info['v_alpha'],
                                    "j_alpha": cand_info['j_alpha'],
                                    "cdr3_alpha": cand_info['cdr3_alpha'],
                                    "v_beta": cand_info['v_beta'],
                                    "j_beta": cand_info['j_beta'],
                                    "cdr3_beta": selected_tcr,
                                    "linker": linker,
                                    "add_kozak": add_kozak,
                                    "add_stop": add_stop,
                                }
                                resp = httpx.post(
                                    f"{API_URL}/api/v1/assemble", json=payload, timeout=120)
                                if resp.status_code == 200:
                                    data = resp.json()
                                    qc = data["qc"]
                                    if qc["passed"]:
                                        st.success(
                                            f"Construct assembled: {data['length']:,} nt, "
                                            f"in frame, no internal stop codons, "
                                            f"GC {qc['gc_content']:.1%}.")
                                    else:
                                        st.error(
                                            "Construct assembled but FAILED QC — "
                                            "do not order this sequence:")
                                        for issue in qc["issues"]:
                                            st.write(f"- {issue}")
                                    for w in data.get("warnings", []):
                                        st.warning(w)
                                    st.code(data["full_dna"], language="text")
                                    st.download_button(
                                        "Download FASTA",
                                        data=f">{selected_tcr}_{linker}_construct\n"
                                             f"{data['full_dna']}\n",
                                        file_name=f"{selected_tcr}_construct.fasta",
                                        mime="text/plain",
                                    )
                                else:
                                    st.error(
                                        f"Assembly failed "
                                        f"({resp.status_code}): "
                                        f"{resp.json().get('detail', resp.text)}")
                            except Exception as e:
                                st.error(f"API Error: {e}")

with tab4:
    st.header("🔗 pMHC Affinity & Predicted 3D Structure")
    if st.session_state.get("model_trained", False):
        st.markdown(
            "The binding probability is a prediction from the trained affinity "
            "model. The 3D structure is predicted **for the TCR you enter** with "
            "TCRBuilder2 — it is a model of this receptor, not a stock reference."
        )
        if not backend_info.get("structure_available", False):
            st.warning(
                "⚠️ Structure prediction is unavailable on the backend: "
                f"{backend_info.get('structure_message', '')} "
                "The binding probability still works."
            )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**pMHC context** (for the binding score)")
            test_hla = st.selectbox("HLA Allele", options=COMMON_ALLELES,
                                    index=COMMON_ALLELES.index("HLA-A*02:01")
                                    if "HLA-A*02:01" in COMMON_ALLELES else 0)
            test_peptide = st.text_input("Peptide Sequence", value="GVYDGREHTV")

            st.markdown("**TCR chains** (CDR3 drives the score; V/J genes are "
                        "needed to model the full structure)")
            bc1, bc2, bc3 = st.columns([2, 1, 1])
            test_tcr = bc1.text_input("CDR3 β", value="CASSLGETQYF")
            v_beta = bc2.text_input("V β", value="TRBV19")
            j_beta = bc3.text_input("J β", value="TRBJ1-1")
            ac1, ac2, ac3 = st.columns([2, 1, 1])
            cdr3_alpha = ac1.text_input("CDR3 α", value="CAVMDSNYQLIW")
            v_alpha = ac2.text_input("V α", value="TRAV12-1")
            j_alpha = ac3.text_input("J α", value="TRAJ33")

            predict_structure = st.checkbox(
                "Predict 3D structure (~10 s)", value=True,
                disabled=not backend_info.get("structure_available", False))

            if st.button("Calculate Affinity & Predict Structure"):
                st.session_state.pop("pdb_content", None)
                st.session_state.pop("structure_info", None)
                st.session_state.pop("structure_error", None)
                try:
                    resp = httpx.post(
                        f"{API_URL}/api/v1/predict/affinity", timeout=120, json={
                            "tcr": test_tcr, "peptide": test_peptide,
                            "hla": test_hla, "feat_method": feat_method})
                    if resp.status_code == 200:
                        st.session_state.current_aff_score = resp.json()["binding_probability"]
                    else:
                        st.error(
                            f"Affinity prediction failed: "
                            f"{resp.json().get('detail', resp.text)}")
                except Exception as e:
                    st.error(f"API Error (affinity): {e}")

                if predict_structure:
                    with st.spinner("Predicting TCR structure with TCRBuilder2..."):
                        try:
                            resp = httpx.post(
                                f"{API_URL}/api/v1/predict/structure", timeout=300,
                                json={
                                    "v_alpha": v_alpha, "j_alpha": j_alpha,
                                    "cdr3_alpha": cdr3_alpha,
                                    "v_beta": v_beta, "j_beta": j_beta,
                                    "cdr3_beta": test_tcr})
                            if resp.status_code == 200:
                                d = resp.json()
                                st.session_state.pdb_content = d["pdb_content"]
                                st.session_state.structure_info = d
                            else:
                                st.session_state.structure_error = (
                                    resp.json().get("detail", resp.text))
                        except Exception as e:
                            st.session_state.structure_error = str(e)

        with col2:
            if "current_aff_score" in st.session_state:
                st.metric("Binding Probability", f"{st.session_state.current_aff_score:.2%}")
                am = st.session_state.get("affinity_metrics") or {}
                if am.get("warning"):
                    st.warning(
                        "This score comes from a model whose evaluation was "
                        "flagged during training — treat it as unreliable. "
                        f"{am['warning']}"
                    )

            if st.session_state.get("structure_error"):
                st.error(f"Structure prediction failed: {st.session_state.structure_error}")
            elif "pdb_content" in st.session_state:
                info = st.session_state.get("structure_info", {})
                st.markdown("### Predicted TCR Structure")
                st.caption(
                    f"Modelled with {info.get('method', 'TCRBuilder2')} from the "
                    f"entered α/β sequences ({info.get('alpha_len', '?')} + "
                    f"{info.get('beta_len', '?')} aa, {info.get('n_atoms', '?')} "
                    f"atoms). This is the variable region of **this TCR**; peptide "
                    f"and HLA are not modelled."
                )
                st.markdown("**Green**: TCR α chain | **Blue**: TCR β chain")
                render_3d_complex(st.session_state.pdb_content)
                st.download_button(
                    "Download predicted structure (PDB)",
                    data=st.session_state.pdb_content,
                    file_name=f"{test_tcr}_predicted.pdb", mime="chemical/x-pdb")
    else:
        st.info("Train the model in the 'Training' tab to enable Affinity and 3D Structure Testing.")

with tab5:
    st.header("📖 Project Documentation & Methodology")
    
    with st.expander("🔬 Scientific Context & Decoupled Architecture", expanded=True):
        st.markdown("""
        ### Machine Learning-Decoupled TCR Specificity discovery
        This tool uses a client-server architecture to isolate computationally heavy biological sequence processing from the lightweight interactive client.
        
        #### **1. ESM-2 Embeddings (Hugging Face)**
        Instead of traditional string alignments or static BLOSUM62 matrices, we leverage **ESM-2 (Evolutionary Scale Model)** protein embeddings.
        - **Model**: `facebook/esm2_t6_8M_UR50D` (8 million parameters).
        - **Process**: Raw amino acid sequences (CDR3 loops) are transformed into 320-dimensional dense vectors representing the evolutionary and physical context of each residue.
        - **Pooling**: We apply mean pooling over the sequence tokens to extract a single fixed-length descriptor vector.
        
        #### **2. Decoupled REST API (FastAPI)**
        All training, scoring, and structural assembly tasks are computed on the FastAPI backend, ensuring scale-ready clinical workloads.
        """)
        
    with st.expander("🔗 pMHC Tripartite Affinity Prediction"):
        st.markdown("""
        ### **Tripartite Featurization Strategy**
        T-cell activation depends on the compatibility between:
        1. **TCR CDR3 sequence** (20 residues representation)
        2. **Cancer Epitope / Peptide sequence** (15 residues representation)
        3. **HLA MHC Allele** (a 34-residue pocket pseudo-sequence derived from
           the IPD-IMGT/HLA alignments)

        The model concatenates these feature vectors and predicts a binding
        probability. This is a sequence-based score, not a physical docking
        energy.
        """)

    with st.expander("🧬 Predicted TCR Structure (TCRBuilder2)"):
        st.markdown("""
        ### **Structure prediction, not a reference lookup**
        The 3D view on the Affinity tab is produced by **TCRBuilder2**
        (ImmuneBuilder), a deep-learning model that predicts the coordinates of
        the TCR variable domains directly from sequence, followed by an OpenMM
        energy-minimisation refinement step.

        - **Input**: the full α and β variable domains, built from the entered
          V/J genes and CDR3 loops via stitchr (`-m AA`). A CDR3 alone is not
          enough — the whole domain is required to fold.
        - **Output**: an all-atom model of *this* receptor (chains A = α, B = β).
        - **Scope**: the TCR only. The peptide and HLA are **not** modelled and
          no TCR–pMHC docking is performed, so the structure shows the receptor,
          not the ternary complex.

        This replaces the earlier behaviour, which always displayed one fixed
        experimental complex (PDB 3QDG) regardless of the TCR entered.
        """)
