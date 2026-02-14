# Titanic Survival Prediction (Classic ML)

This project is a complete, academic‑grade implementation of a classic machine learning pipeline for predicting survival on the Titanic dataset. It includes full EDA, preprocessing, baseline and improved models, evaluation, and a Streamlit demo.

## Project Structure
```
.
├── app/                    # Streamlit demo
├── data/
│   ├── raw/                # Raw dataset (titanic.csv)
│   └── processed/          # Processed data (optional)
├── models/                 # Trained models + metadata (not tracked by git)
├── notebooks/              # Phase 1 & Phase 2 notebooks
├── results/                # Metrics, plots, trained models
├── scripts/                # Helper scripts (download/train)
└── src/                    # Core ML modules
    ├── preprocessing/
    ├── models/
    ├── training/
    ├── evaluation/
    └── utils/
```

## Setup
Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Download
The dataset is automatically downloaded if missing:
```bash
python scripts/download_data.py
```
It will be saved to `data/raw/titanic.csv`.

**Dataset source:** Public Titanic CSV from Data Science Dojo (download URL is defined in `src/utils/config.py`).

## Input Data
Tabular data with columns مثل `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`, `Name`, `Cabin`, و هدف `Survived`.

## Phase 1 (EDA + Design)
Open the notebook:
```bash
jupyter notebook notebooks/phase1_eda_preprocessing.ipynb
```
This notebook includes:
- Objective definition
- Data exploration and missing value analysis
- EDA (6+ plots)
- Preprocessing and feature engineering plan
- Baseline model justification

## Phase 2 (Modeling + Evaluation)
Run the notebook:
```bash
jupyter notebook notebooks/phase2_modeling_evaluation.ipynb
```
Includes:
- Logistic Regression baseline
- Random Forest tuned model
- SVM, KNN, XGBoost comparisons
- Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC
- Model comparison and analysis

## Train Models (Script)
```bash
python scripts/train_models.py
```
Outputs saved in `results/`.
This script also runs evaluation and saves metrics/plots.

## Streamlit Demo
```bash
streamlit run app/streamlit_app.py
```
Enter passenger details and get survival prediction.
Note: Run `python scripts/train_models.py` first to generate models in `models/`.

## Models Implemented
- Logistic Regression (baseline)
- Random Forest (tuned)
- SVM (RBF)
- KNN
- XGBoost

## Notes
- The pipeline automatically handles missing values and encoding.
- Feature engineering includes Title extraction, FamilySize, IsAlone, and HasCabin.
- The training script saves trained models and metadata into `models/` (excluded from git).
- Naming: `model_name_vX_f1-0.XXX.joblib` + `*.metadata.json`

## Preprocessing Steps
- Missing values: median (numeric), most-frequent (categorical)
- Encoding: One‑Hot for categorical features
- Scaling: StandardScaler for numeric features
- Feature engineering: Title, FamilySize, IsAlone, HasCabin

## Training & Evaluation
- Training scripts: `python scripts/train_models.py`
- Evaluation outputs: metrics text files, confusion matrices, ROC curves, learning curves, and error analysis in `results/`
 - Feature importance plots and comparison charts are also stored in `results/`

## Notebook Execution
Run the notebooks to reproduce EDA and experiments:
```bash
jupyter notebook notebooks/phase1_eda_preprocessing.ipynb
jupyter notebook notebooks/phase2_modeling_evaluation.ipynb
```

## Reports (PDF)
If `pandoc` is available:
```bash
pandoc report/phase1_report.md -o report/phase1_report.pdf
pandoc report/final_report.md -o report/final_report.pdf
```

---
Prepared for academic submission with full modular code, notebooks, and demo.
