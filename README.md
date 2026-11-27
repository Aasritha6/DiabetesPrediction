# Diabetes Prediction

Three-class diabetes prediction (**No Diabetes / Type 1 / Type 2**) from four public datasets, using a two-stage SVM + LDA ensemble.

No single public dataset contains all three classes, and only age and gender are recorded in all four. A single pooled 3-class model trained on the merged data reached 68.6% accuracy, but a random forest could tell which dataset a patient came from with 0.988 balanced accuracy, so the model was mostly recognising the dataset rather than the disease. This project splits the task into two binary stages that each use only the datasets and values that support them.

## Datasets

| Dataset | Patients | Classes |
|---|---|---|
| Pima Indians Diabetes | 768 | No Diabetes, Type 2 |
| Indian health dataset | 5,292 | No Diabetes, Type 2 |
| USA 130-Hospitals (one row per patient) | 10,160 | Type 1, Type 2 |
| T1DiabetesGranada | 735 | Type 1 |

All four are merged into `combined_dataset_final.csv` (16,955 patients, 57 features). The CSV is not stored in this repository.

## How it works

```text
Patient record
    → Pima / Indian (screening)  → Stage 1: No Diabetes vs diabetic
                                 → Stage 2: Type 1 vs Type 2 (prior-corrected)
    → USA / Granada (diagnosed)  → Stage 2: Type 1 vs Type 2 (+ HbA1c band if recorded)
    → combine: P(No DM) = 1 − p1,  P(T1) = p1·q,  P(T2) = p1·(1 − q)
```

- **Stage 1** (Pima + Indian): glucose, BMI, age, pregnancies, hypertension.
- **Stage 2** (USA + Granada): age band, gender, hypertension, plus an HbA1c band for patients who had the test.
- Each stage is a weighted soft-voting ensemble of a tuned **SVM** and **LDA**. The weight is chosen on out-of-fold training predictions.
- Pipeline: median imputation → RobustScaler → SMOTE (optional) → classifier. SMOTE, kernel, C, gamma and the ensemble weight are chosen by 5-fold cross-validation on training data only.
- A **dataset-leak check** (a random forest predicting the source dataset) is run on every feature set before its accuracy is trusted.

## Results

One stratified 70/30 split; 5,087 test patients.

| Model | Accuracy | Macro F1 | Recall No DM | Recall Type 1 | Recall Type 2 |
|---|---|---|---|---|---|
| **Two-stage SVM + LDA (final)** | **0.709** | **0.621** | 0.548 | 0.526 | 0.806 |
| Two-stage random forest | 0.702 | 0.609 | 0.648 | 0.424 | 0.826 |
| Two-stage gradient boosting | 0.709 | 0.620 | 0.676 | 0.435 | 0.828 |

The notebook also covers:

- all features vs the selected features, and the cost of using all of them
- random forest feature importance
- kernel and SMOTE comparisons
- per-dataset results
- an MLP comparison

## Running

1. Open `DiabetesPrediction.ipynb` in Google Colab.
2. Put `combined_dataset_final.csv` in your Google Drive (or next to the notebook) and add its path to `PATHS` in the first code cell.
3. Run all cells. A full run takes about 30 minutes, mostly the grid searches.

To run locally instead:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook DiabetesPrediction.ipynb
```

## Files

- `DiabetesPrediction.ipynb`: data checks, leak check, both stages, the combined 3-class result, and the model comparisons, with outputs saved.
- `requirements.txt`: Python packages used.

## Limitations

- Stage 1 errors are carried into Stage 2: a healthy patient called diabetic is still given a type, and a missed diabetic never reaches Stage 2.
- With age band, gender and hypertension alone, Stage 2 cannot exceed about 0.693 accuracy.
- No dataset contains all three classes, so the full path cannot be tested end to end on one dataset.
- All test results come from a single split.

This is a course research project and is not a clinical tool.
