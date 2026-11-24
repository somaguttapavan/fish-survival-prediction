# Fish Survival Prediction — Streamlit App

This app wraps the existing `Fish_Survival_Prediction_Complete(2).ipynb` model pipeline in a Streamlit UI.

## Project structure

```text
fish_survival_streamlit/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── fish_survival_data.csv
└── artifacts/
    ├── gru_model.keras             # or the selected best model
    ├── feature_scaler.joblib
    ├── target_scaler.joblib
    └── model_comparison.csv        # optional
```

## 1. Prepare model artifacts from your notebook

Run the notebook through its training and evaluation cells. Run the final cell that saves:
- the best model as `fish_survival_artifacts/<model>_model.keras`
- `feature_scaler.joblib`
- `target_scaler.joblib`
- `model_comparison.csv`

Copy the files from `fish_survival_artifacts/` into this project's `artifacts/` folder.

## 2. Add your dataset

Copy `fish_survival_data.csv` into the `data/` folder. The CSV must contain:
`pH`, `Temperature`, `Turbidity`, `Dissolved_Oxygen`, `Survival_Probability`.

## 3. Install and run (Windows PowerShell)

Open PowerShell in this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, you can use the environment's Python directly:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Notes and limitations

- The app loads one model file from `artifacts/`. If you want a model selector, save all four trained models and add a selector to the app.
- Keep the model's training feature order exactly as `pH`, `Temperature`, `Turbidity`, `Dissolved_Oxygen`.
- The notebook uses 10 previous rows to predict the next target. CSV row order is assumed to represent time because timestamps are not present.
- Reported R² scores were close to zero; prediction quality is currently weak. The Streamlit UI does not fix model quality.
- TensorFlow installation support depends on the Python version and operating system. If installation fails, use a supported Python version such as Python 3.11 or 3.12 in a separate environment.
