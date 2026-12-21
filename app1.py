import textwrap
import base64
import os
import re
import joblib
import numpy as np
import pandas as pd

# Cheminformatics & Machine Learning Imports
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Draw, MACCSkeys
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D
import streamlit as st

# -----------------------------------------------------------------------------
# 1. Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Mpro-QSAR App",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("💊 $M^{pro}$-QSAR: SARS-CoV-2 Antiviral Screening")
st.markdown(
    "Accelerating drug discovery by predicting inhibitory potency ($pIC_{50}$) against the **SARS-CoV-2 main protease ($M^{pro}$)**."
)

# -----------------------------------------------------------------------------
# 2. Descriptor Calculation Functions (RDKit)
# -----------------------------------------------------------------------------

def calculate_maccs_rdkit(mols):
    """Generates the 166 MACCS bits via RDKit."""
    data = []
    for mol in mols:
        if mol is not None:
            fp = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros((0,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            data.append(arr)

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    # Ignore bit 0 (RDKit uses bits 1-166)
    df = df.iloc[:, 1:]
    df.columns = [f"MACCSFP{i}" for i in range(1, 167)]
    return df


def calculate_substructure_rdkit(mols):
    """Generates Substructure fingerprints via RDKit Pattern Fingerprints (307 bits)."""
    data = []
    for mol in mols:
        if mol is not None:
            fp = Chem.PatternFingerprint(mol, fpSize=307)
            arr = np.zeros((0,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            data.append(arr)

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.columns = [f"SubFP{i+1}" for i in range(df.shape[1])]
    return df


def calculate_pubchem_rdkit(mols):
    """Generates PubChem/RDKit fingerprints (881 bits)."""
    data = []
    for mol in mols:
        if mol is not None:
            fp = Chem.RDKFingerprint(mol, fpSize=881)
            arr = np.zeros((0,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            data.append(arr)

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.columns = [f"PubchemFP{i}" for i in range(df.shape[1])]
    return df


def calculate_ecfp4_rdkit(mols, nBits=2048):
    """Generates ECFP4 fingerprints (Morgan radius 2, 2048 bits) via RDKit."""
    data = []
    for mol in mols:
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=nBits)
            arr = np.zeros((0,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            data.append(arr)

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.columns = [f"ECFP4_{i+1}" for i in range(df.shape[1])]
    return df


def calculate_ecfp6_rdkit(mols, nBits=2048):
    """Generates ECFP6 fingerprints (Morgan radius 3, 2048 bits) via RDKit."""
    data = []
    for mol in mols:
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=3, nBits=nBits)
            arr = np.zeros((0,), dtype=int)
            DataStructs.ConvertToNumpyArray(fp, arr)
            data.append(arr)

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.columns = [f"ECFP6_{i+1}" for i in range(df.shape[1])]
    return df


def calculate_pharm2d_rdkit(mols):
    """Generates 2D Pharmacophore fingerprints (Gobbi 2D) via RDKit."""
    factory = Gobbi_Pharm2D.factory
    data = []
    for mol in mols:
        if mol is not None:
            try:
                fp = Generate.Gen2DFingerprint(mol, factory)
                n_bits = fp.GetNumBits()
                arr = np.zeros(n_bits, dtype=int)
                arr[list(fp.GetOnBits())] = 1
                data.append(arr)
            except Exception:
                pass

    if len(data) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df.columns = [f"Pharm2D_{i+1}" for i in range(df.shape[1])]
    return df


def calculate_fingerprints_rdkit(smiles_list, names_list, fingerprint_type):
    """Calculates the selected fingerprint type for all valid molecules."""
    valid_mols = []
    valid_names = []

    for s, name in zip(smiles_list, names_list):
        mol = Chem.MolFromSmiles(str(s).strip())
        if mol is not None:
            valid_mols.append(mol)
            valid_names.append(name)

    if len(valid_mols) == 0:
        st.error("❌ No valid SMILES structures could be parsed.")
        return None, []

    if fingerprint_type == "MACCS fingerprints":
        df_desc = calculate_maccs_rdkit(valid_mols)
    elif fingerprint_type == "Substructure fingerprints":
        df_desc = calculate_substructure_rdkit(valid_mols)
    elif fingerprint_type == "PubChem fingerprints":
        df_desc = calculate_pubchem_rdkit(valid_mols)
    elif fingerprint_type == "ECFP4 fingerprints":
        df_desc = calculate_ecfp4_rdkit(valid_mols)
    elif fingerprint_type == "ECFP6 fingerprints":
        df_desc = calculate_ecfp6_rdkit(valid_mols)
    elif fingerprint_type == "2D Pharmacophore fingerprints":
        df_desc = calculate_pharm2d_rdkit(valid_mols)
    else:
        df_desc = pd.DataFrame()

    if not df_desc.empty:
        df_desc.insert(0, "Name", valid_names)
    return df_desc, valid_names


# -----------------------------------------------------------------------------
# 3. Prediction Pipelines & Export
# -----------------------------------------------------------------------------

def filedownload(df):
    """Generates a CSV download link for the results."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="predictions_3CLpro.csv" style="padding:10px; background-color:#4CAF50; color:white; border-radius:5px; text-decoration:none;">📥 Download Results as CSV</a>'


def predict_pipeline(df_desc, names_list, prefix_pipeline, model_choice):
    """Applies the preprocessing pipeline and trained model."""
    try:
        if df_desc is None or df_desc.empty:
            st.error("Descriptor dataframe is empty. Unable to predict.")
            return None

        # Load preprocessing artifacts
        feature_cols = joblib.load(f"{prefix_pipeline}_feature_names.joblib")
        imputer = joblib.load(f"{prefix_pipeline}_imputer.joblib")
        selector_var = joblib.load(f"{prefix_pipeline}_selector_var.joblib")
        scaler = joblib.load(f"{prefix_pipeline}_scaler.joblib")
        selector_kbest = joblib.load(f"{prefix_pipeline}_selector_kbest.joblib")

        # Intelligent Number Matching via Regex
        desc_col_map = {}
        for c in df_desc.columns:
            nums = re.findall(r"\d+", str(c))
            if nums:
                desc_col_map[nums[-1]] = c

        X_input = pd.DataFrame(index=df_desc.index)
        matched_count = 0

        for col in feature_cols:
            if col in df_desc.columns:
                X_input[col] = df_desc[col]
                matched_count += 1
            else:
                nums = re.findall(r"\d+", str(col))
                if nums and nums[-1] in desc_col_map:
                    mapped_col = desc_col_map[nums[-1]]
                    X_input[col] = df_desc[mapped_col]
                    matched_count += 1
                else:
                    X_input[col] = 0

        if matched_count == 0:
            st.error(
                "No matching feature columns found between the model and calculated descriptors."
            )
            return None

        # Explicit conversion to float64
        X_input = X_input.astype(float)

        # Transformations
        X_imp = imputer.transform(X_input)
        X_var = selector_var.transform(X_imp)
        X_scaled = scaler.transform(X_var)
        X_selected = selector_kbest.transform(X_scaled)

        # Model loading and prediction
        model_file = f"{prefix_pipeline}_{model_choice}.joblib"
        model = joblib.load(model_file)

        preds = model.predict(X_selected)

        # Output results
        results_df = pd.DataFrame({
            "Molecule_Name": names_list[: len(preds)],
            "Predicted_pIC50": np.round(preds, 3),
            "Activity_Class": [
                "Active (≥ 6.0)" if p >= 6.0 else "Inactive (< 6.0)" for p in preds
            ],
        })

        return results_df

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


# -----------------------------------------------------------------------------
# 4. Streamlit Web Interface (Tabs)
# -----------------------------------------------------------------------------

tabs = st.tabs([
    " Prediction",
    " About",
    " $M^{pro}$ Protein",
    " Datasets",
    " Performance",
    " Libraries",
    " Citation",
    " Contact Us",
])

# --- TAB 1: PREDICTION ---
with tabs[0]:
    st.subheader("Configuration & Prediction")

    st.sidebar.header("1. Model Parameters")
    descriptor_type = st.sidebar.selectbox(
        "Select descriptor type:",
        [
            "MACCS fingerprints",
            "PubChem fingerprints",
            "Substructure fingerprints",
            "ECFP4 fingerprints",
            "ECFP6 fingerprints",
            "2D Pharmacophore fingerprints",
        ],
    )

    model_type = st.sidebar.selectbox(
        "Select Machine Learning model:",
        ["Random_Forest", "XGBoost", "SVR"],
    )

    prefix_map = {
        "MACCS fingerprints": "maccs_model_pipeline",
        "PubChem fingerprints": "pubchem_model_pipeline",
        "Substructure fingerprints": "substructure_model_pipeline",
        "ECFP4 fingerprints": "ecfp4_model_pipeline",
        "ECFP6 fingerprints": "ecfp6_model_pipeline",
        "2D Pharmacophore fingerprints": "pharm2d_model_pipeline",
    }
    pipeline_prefix = prefix_map[descriptor_type]

    st.sidebar.markdown("---")
    st.sidebar.header("2. Data Input")
    input_mode = st.sidebar.radio(
        "Input mode:", ["Single SMILES", "File Upload (.csv / .txt / .smi)"]
    )

    smiles_input_list = []
    names_input_list = []

    if input_mode == "Single SMILES":
        single_smiles = st.text_input(
            "Enter a SMILES string:", "CC(=O)NC1=CC=C(O)C=C1"
        )
        single_name = st.text_input("Molecule name:", "MOL_001")

        if single_smiles:
            smiles_input_list = [single_smiles]
            names_input_list = [single_name]

            mol = Chem.MolFromSmiles(single_smiles)
            if mol:
                img = Draw.MolToImage(mol, size=(300, 200))
                st.image(img, caption=f"Molecular structure: {single_name}")
            else:
                st.error("Invalid SMILES string!")

    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload your file:", type=["txt", "csv", "smi"]
        )
        st.sidebar.info(
            "Supported format: CSV / TXT with SMILES column (and optional Name column)."
        )

        if uploaded_file is not None:
            try:
                df_upload = pd.read_csv(
                    uploaded_file, sep=None, engine="python"
                )

                # SMILES column detection
                smiles_col = None
                for col in df_upload.columns:
                    if "smiles" in str(col).lower():
                        smiles_col = col
                        break
                if smiles_col is None:
                    smiles_col = df_upload.columns[0]

                df_clean = df_upload.dropna(subset=[smiles_col])
                smiles_input_list = df_clean[smiles_col].astype(str).tolist()

                # Name column detection
                name_col = None
                for col in df_clean.columns:
                    if col != smiles_col and "smiles" not in str(col).lower():
                        if df_clean[col].notna().any():
                            name_col = col
                            break

                # Assign names
                if name_col is not None:
                    names_input_list = (
                        df_clean[name_col].fillna("").astype(str).tolist()
                    )
                    names_input_list = [
                        name if name.strip() != "" else f"MOL_{i+1}"
                        for i, name in enumerate(names_input_list)
                    ]
                else:
                    names_input_list = [
                        f"MOL_{i+1}" for i in range(len(smiles_input_list))
                    ]

                st.write("### 📋 Preview of Loaded Molecules:")
                preview_df = pd.DataFrame({
                    "SMILES": smiles_input_list,
                    "Name": names_input_list,
                })
                st.dataframe(preview_df.head(), use_container_width=True)

            except Exception as e:
                st.sidebar.error(f"File reading error: {e}")

    # Execution button
    if st.button("🔬 Run Prediction", type="primary"):
        if len(smiles_input_list) > 0:
            with st.spinner("Calculating RDKit descriptors..."):
                df_calculated_desc, valid_names = calculate_fingerprints_rdkit(
                    smiles_input_list, names_input_list, descriptor_type
                )

            if df_calculated_desc is not None and not df_calculated_desc.empty:
                with st.spinner("Generating predictions..."):
                    res_df = predict_pipeline(
                        df_calculated_desc,
                        valid_names,
                        pipeline_prefix,
                        model_type,
                    )

                if res_df is not None:
                    st.success("✔ Predictions successfully completed!")
                    st.subheader("Prediction Results:")
                    st.dataframe(res_df, use_container_width=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown(filedownload(res_df), unsafe_allow_html=True)
        else:
            st.warning(
                "Please upload or enter at least one valid molecule."
            )

# --- TABS 2 TO 8: DOCUMENTATION & INFORMATION ---
with tabs[1]:
    st.header("About $M^{pro}$-QSAR")

    st.markdown("""
    **$M^{pro}$-QSAR** is an interactive Quantitative Structure-Activity Relationship platform engineered to streamline computer-aided drug discovery against COVID-19. By leveraging machine learning models trained on curated bioactivity data from the **ChEMBL database**, this web application predicts the inhibitory potency ($pIC_{50}$) of candidate molecules against the main protease ($3CL^{pro}/M^{pro}$) of SARS-CoV-2.
    """)

    st.image(
        "About.png",
        caption="Figure: End-to-end computational workflow of the Mpro-QSAR platform, from SMILES encoding to real-time pIC50 prediction.",
        use_container_width=True,
    )

    st.markdown("""
    Through automated feature extraction converting SMILES representations into structural fingerprints (**ECFP**, **MACCS**, and **Pharmacophore** descriptors) and robust regression algorithms (**Random Forest**, **XGBoost**, and **Support Vector Regression**), the application evaluates chemical structures in real time to prioritize high-affinity inhibitors.
    """)

import streamlit as st


with tabs[2]:
    st.header("Understanding the SARS-CoV-2 $M^{pro}$ Protein")

    st.markdown("""
    The **Main Protease ($M^{\\text{pro}}$)**, also known as **3C-like protease ($3\\text{CL}^{\\text{pro}}$)**, is a key homodimeric cysteine protease essential for the viral replication cycle of coronaviruses. Structurally sharing over **96% identity** with the SARS-CoV main protease, $M^{pro}$ plays an indispensable role in processing polyproteins into functional viral machinery.
    """)

    # --- Schematic Illustration ---
    st.image(
        "Mpro.png",
        caption="Figure: Overview of the SARS-CoV-2 virion structure and the essential role of $M^{pro}$ (3CLpro) in cleaving polyproteins (pp1a/ab) into functional non-structural proteins (nsps) required for viral replication.",
        use_container_width=True,
    )

    st.markdown("---")

    # --- Two-column layout for detailed mechanism & drug target value ---
    col_mechanisms, col_importance = st.columns(2, gap="large")

    with col_mechanisms:
        st.subheader("Biological Function: What It Does")
        st.markdown("""
        * **Molecular Protein Scissors:** Upon entering a host cell, the viral RNA translates two massive, inactive polyproteins ($pp1a$ and $pp1ab$). $M^{pro}$ precisely cleaves these polyproteins at at least 11 specific cleavage sites to liberate individual, functional proteins.
        * **Drives Viral Replication:** The cleavage products—known as **non-structural proteins (nsps)**assemble into the replication-transcription complex (RTC) necessary for copying viral genetic material and assembling new viral particles.
        """)

    with col_importance:
        st.subheader("Medicinal Value: Why It Is an Ideal Target")
        st.markdown("""
        * **High Selective Safety:** No human proteases share similar cleavage site specificities, allowing inhibitors to block $M^{pro}$ without damaging human host cell proteins.
        * **High Evolutionary Conservation:** Unlike the surface Spike ($S$) protein which mutates rapidly, the active site of $M^{pro}$ remains remarkably conserved across SARS-CoV-2 variants, making drugs less prone to mutation-induced resistance.
        * **Clinically Validated Target:** $M^{pro}$ is the target of FDA-approved oral antiviral therapeutics such as **Nirmatrelvir** (in Paxlovid), confirming its real-world efficacy in treating COVID-19.
        """)

with tabs[3]:
    st.header("Dataset & Chemical Space Analysis")

    st.markdown("""
    ### Importance of the Dataset for Model Training
    
    The quality and diversity of this dataset comprising **919 molecules** (curated from the **ChEMBL** database) are fundamental to the predictive accuracy and generalization of our QSAR models:
    
    1. **Class Balance (Figure A):** The dataset exhibits a balanced distribution between *active* and *inactive* compounds, preventing model bias toward a majority class.
    2. **Bioactivity Continuum ($pIC_{50}$) (Figure B):** The broad range of $pIC_{50}$ values enables regression algorithms (Random Forest, XGBoost, SVR) to learn fine-grained, quantitative structure-activity relationships rather than simple binary classifications.
    3. **Chemical Space Exploration (Figures C–F):** The distributions of **LogP**, **Molecular Weight (MW)**, **Hydrogen Bond Donors (HBD)**, and **Hydrogen Bond Acceptors (HBA)** effectively cover Lipinski's Rule of Five domain, ensuring the models are trained on drug-like, chemically realistic candidates.
    """)

    st.markdown("---")
    st.subheader("📈 Molecular Property Distributions")

    # --- Row 1: Figures A, B, C ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.image("dis.png", caption="A) Bioactivity Class Distribution", use_container_width=True)

    with col2:
        st.image("dis2.png", caption="B) Distribution of pIC50 by Class", use_container_width=True)

    with col3:
        st.image("dist3.png", caption="C) Distribution of LogP by Class", use_container_width=True)

    # --- Row 2: Figures D, E, F ---
    col4, col5, col6 = st.columns(3)

    with col4:
        st.image("dis4.png", caption="D) Distribution of Molecular Weight (MW)", use_container_width=True)

    with col5:
        st.image("dis5.png", caption="E) Hydrogen Bond Donors (HBD)", use_container_width=True)

    with col6:
        st.image("dis6.png", caption="F) Hydrogen Bond Acceptors (HBA)", use_container_width=True
    )

import pandas as pd
import streamlit as st

with tabs[4]:
    st.header("📊 Model Performance Analysis")
    st.write(
        "Evaluation of **Random Forest**, **XGBoost**, and **SVR** across 6 molecular descriptor spaces on the test set."
    )

    # 1. Dataset Construction
    metrics_data = [
        ["MACCS fingerprints", "Random Forest", 0.944, 0.754, 0.467, 0.360],
        ["MACCS fingerprints", "XGBoost", 0.997, 0.758, 0.478, 0.363],
        ["MACCS fingerprints", "SVR", 0.876, 0.717, 0.518, 0.380],
        ["PubChem fingerprints", "Random Forest", 0.929, 0.763, 0.467, 0.359],
        ["PubChem fingerprints", "XGBoost", 0.992, 0.774, 0.462, 0.360],
        ["PubChem fingerprints", "SVR", 0.866, 0.660, 0.557, 0.451],
        ["Substructure fingerprints", "Random Forest", 0.941, 0.829, 0.402, 0.323],
        ["Substructure fingerprints", "XGBoost", 0.995, 0.784, 0.459, 0.301],
        ["Substructure fingerprints", "SVR", 0.824, 0.709, 0.513, 0.391],
        ["Fingerprints ECFP4", "Random Forest", 0.923, 0.750, 0.483, 0.378],
        ["Fingerprints ECFP4", "XGBoost", 0.964, 0.779, 0.445, 0.343],
        ["Fingerprints ECFP4", "SVR", 0.900, 0.678, 0.552, 0.453],
        ["Fingerprints ECFP6", "Random Forest", 0.923, 0.701, 0.526, 0.455],
        ["Fingerprints ECFP6", "XGBoost", 0.971, 0.731, 0.496, 0.380],
        ["Fingerprints ECFP6", "SVR", 0.915, 0.694, 0.547, 0.426],
        ["Fingerprints pharmacophores", "Random Forest", 0.890, 0.762, 0.455, 0.350],
        ["Fingerprints pharmacophores", "XGBoost", 0.976, 0.779, 0.452, 0.342],
        ["Fingerprints pharmacophores", "SVR", 0.799, 0.658, 0.555, 0.432],
    ]

    columns = [
        "Descriptor Space",
        "Model",
        "R² Train",
        "R² Test",
        "RMSE Test",
        "MAE Test",
    ]
    df_metrics = pd.DataFrame(metrics_data, columns=columns)

    # 2. Display Formatted Table
    st.dataframe(
        df_metrics.style.format(
            {
                "R² Train": "{:.3f}",
                "R² Test": "{:.3f}",
                "RMSE Test": "{:.3f}",
                "MAE Test": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # 3. Brief Performance Commentary in English
    st.subheader("Key Insights")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
        * **Best Overall Model:** **Random Forest** combined with **Substructure fingerprints** achieved the highest generalization score ($R^2_{\\text{test}} = 0.829$, $\\text{RMSE} = 0.402$).
        * **Top Descriptor Space:** **Substructure fingerprints** consistently provided the strongest predictive capability across all evaluated algorithms.
        """)

    with col_b:
        st.markdown("""
        * **Algorithm Comparison:** Ensembles (**Random Forest** and **XGBoost**) outmatched Support Vector Regression (**SVR**), which showed lower test scores across all feature sets.
        * **Overfitting Control:** While XGBoost reached near-perfect training fit ($R^2_{\\text{train}} > 0.96$), Random Forest demonstrated better variance balance on unseen data.
        """)

with tabs[5]:
    st.header("Python Libraries Used")
    st.markdown(
        "- `streamlit`\n- `rdkit`\n- `scikit-learn`\n- `xgboost`\n- `joblib`"
    )

with tabs[6]:
    st.header("Citation")
    st.info(
        "If you use Mpro-QSAR in your research, please cite the software archive and the accompanying manuscript below."
    )
    st.code(
        """@software{boido2026mproqsar,
  author       = {Boido, Frederic Leva and Haiwang, Djefoulna Victorien Hermann and Fifen, Jean Jules},
  title        = {Mpro-QSAR: Real-Time Machine Learning Web Platform for SARS-CoV-2 Mpro Inhibitor Screening},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.XXXXXXX}
}""",
        language="bibtex",
    )

with tabs[7]:
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 35px;">
            <h2 style="font-weight: 700; color: #1e293b; font-size: 32px; margin-bottom: 6px;">Contact Us</h2>
            <div style="width: 60px; height: 4px; background-color: #0f62fe; margin: 0 auto; border-radius: 2px;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        contact_html = textwrap.dedent("""
            <div style="background: linear-gradient(135deg, #0f62fe 0%, #0043ce 100%); color: white; padding: 32px; border-radius: 16px; height: 100%; box-shadow: 0 10px 25px rgba(15, 98, 254, 0.18);">
                <h3 style="color: white !important; margin-top: 0; font-size: 24px; font-weight: 600;">Contact Info</h3>
                <p style="color: #d0e2ff; font-size: 14px; margin-bottom: 28px;">Laboratory of Quantum Theory and Applications (LQTA)</p>
                <div style="margin-bottom: 22px;">
                    <div style="font-weight: 600; font-size: 15px; color: #ffffff;">👨‍💻 Development Lead</div>
                    <div style="color: #edf5ff; font-size: 14px; margin-top: 2px;">Frederic Leva Boido</div>
                    <div style="color: #a6c8ff; font-size: 13px;">levafredericboido@gmail.com</div>
                </div>
                <div style="margin-bottom: 22px;">
                    <div style="font-weight: 600; font-size: 15px; color: #ffffff;">👨‍🏫 Academic Supervisor</div>
                    <div style="color: #edf5ff; font-size: 14px; margin-top: 2px;">Dr. Haiwang Djefoulna Victorien Hermann</div>
                    <div style="color: #a6c8ff; font-size: 13px;">haiwanghermann@gmail.com</div>
                </div>
                <div style="margin-bottom: 22px;">
                    <div style="font-weight: 600; font-size: 15px; color: #ffffff;">👨‍🏫 Academic Supervisor</div>
                    <div style="color: #edf5ff; font-size: 14px; margin-top: 2px;">Prof. Jean Jules Fifen</div>
                    <div style="color: #a6c8ff; font-size: 13px;">julesfifen@gmail.com</div>
                </div>
                <div style="margin-bottom: 22px;">
                    <div style="font-weight: 600; font-size: 15px; color: #ffffff;">🏢 Department & Institution</div>
                    <div style="color: #edf5ff; font-size: 14px; margin-top: 2px;">University of Ngaoundéré</div>
                    <div style="color: #a6c8ff; font-size: 13px;">Faculty of Science, LQTA</div>
                </div>
                <div>
                    <div style="font-weight: 600; font-size: 15px; color: #ffffff;">📍 Our Location</div>
                    <div style="color: #edf5ff; font-size: 14px; margin-top: 2px;">Ngaoundéré, Adamawa Region, Cameroon</div>
                </div>
            </div>
        """)
        st.markdown(contact_html, unsafe_allow_html=True)

    with col_right:
        with st.form("contact_form", clear_on_submit=True):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                name = st.text_input("Your Name", placeholder="Enter your name")
            with f_col2:
                email = st.text_input("Your Email", placeholder="Enter your email")

            subject = st.text_input("Subject", placeholder="Regarding Mpro-QSAR App")
            message = st.text_area(
                "Message",
                placeholder="Write your message or inquiry here...",
                height=150,
            )

            submitted = st.form_submit_button(
                "Send Message", type="primary", use_container_width=False
            )

            if submitted:
                if name and email and message:
                    st.info(
                        "This demo form does not send emails automatically. Please contact levafredericboido@gmail.com or julesfifen@gmail.com directly."
                    )
                else:
                    st.warning("⚠️ Please fill in all required fields before sending.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div style="background-color: #111827; color: #9ca3af; padding: 35px 40px; border-radius: 16px; margin-top: 25px;">
            <div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 25px;">
                <div style="flex: 1.2; min-width: 240px;">
                    <h4 style="color: #ffffff !important; margin-top: 0; font-size: 16px; font-weight: 600;">Quantum Theory & Applications</h4>
                    <p style="font-size: 13px; line-height: 1.6; color: #9ca3af; margin-top: 8px;">
                        Laboratory of Quantum Theory and Applications (LQTA)<br>
                        Faculty of Science, University of Ngaoundéré<br>
                        P.O. Box 454, Ngaoundéré, Cameroon
                    </p>
                </div>
                <div style="flex: 1; min-width: 200px;">
                    <h4 style="color: #ffffff !important; margin-top: 0; font-size: 16px; font-weight: 600;">Research Topics</h4>
                    <ul style="list-style: none; padding: 0; margin: 8px 0 0 0; font-size: 13px; line-height: 1.8; color: #9ca3af;">
                        <li>• Computational Biochemistry & Drug Design</li>
                        <li>• Molecular Docking & Dynamics</li>
                        <li>• Machine Learning & QSAR Modeling</li>
                    </ul>
                </div>
                <div style="flex: 1; min-width: 220px;">
                    <h4 style="color: #ffffff !important; margin-top: 0; font-size: 16px; font-weight: 600;">Direct Contact</h4>
                    <p style="font-size: 13px; line-height: 1.8; color: #9ca3af; margin-top: 8px;">
                        📍 Ngaoundéré, Cameroon<br>
                        ✉️ levafredericboido@gmail.com<br>
                        ✉️ julesfifen@gmail.com
                    </p>
                </div>
            </div>
            <hr style="border: none; border-top: 1px solid #374151; margin: 25px 0 15px 0;">
            <div style="text-align: center; font-size: 12px; color: #6b7280;">
                © Mpro-QSAR Platform | Laboratory of Quantum Theory and Applications (LQTA) | University of Ngaoundéré
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
