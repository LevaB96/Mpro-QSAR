# Mpro-QSAR: Real-Time Machine Learning Web Platform for SARS-CoV-2 Mpro Inhibitor Screening

- **Live Web App**: https://streamlit.app
- **Source Code**: https://github.com
- **Zenodo Archive (DOI)**: https://doi.org

Interactive Streamlit web application for predicting inhibitory potency ($pIC_{50}$) and binary activity class (`Active (≥ 6.0)` / `Inactive (< 6.0)`) against the SARS-CoV-2 main protease ($M^{\text{pro}}$ / $3CL^{\text{pro}}$).

## Features

- **Input modes**: single SMILES string with 2D structure rendering, or batch upload (`.csv`, `.txt`, `.smi`).
- **Molecular descriptors (RDKit)**: MACCS (166 bits), PubChem/RDKit (881 bits), Substructure/Pattern (307 bits), ECFP4 (2048 bits), ECFP6 (2048 bits), and 2D Gobbi Pharmacophore fingerprints.
- **Regression models**: Random Forest, XGBoost, and Support Vector Regression (SVR) trained on 919 curated ChEMBL compounds (best test performance: Random Forest + Substructure fingerprints, $R^2_{\text{test}} = 0.829$, $\text{RMSE} = 0.402$).
- **Export**: one-click CSV download (`predictions_3CLpro.csv`).

## Installation & Launch

Run all commands from the repository root so relative model (`.joblib`) and figure (`.png`) paths resolve properly:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app1.py
```

## Citation

Please cite the Zenodo archive DOI (assigned upon release `v1.0.0`) and the accompanying manuscript. See `CITATION.cff` for machine-readable metadata.
