# Diabetes Prediction System

A complete educational machine-learning project that predicts Glycosylated Hemoglobin (GlyHb) levels and a diabetes class from patient health measurements. It includes the original notebook experiments plus a reproducible Python training pipeline, saved model pipelines, a Gradio app, automated tests, linting, formatting, and CI.

## About the Project

This project applies machine learning techniques to patient health data to perform two prediction tasks:

- **Regression:** Predicts GlyHb percentage.
- **Classification:** Predicts the diabetes class (0 or 1).

The project supports regression for continuous GlyHb estimation and classification using the documented rule `glyhb > 7.0`.

## Main Features

- Data loading with a raw-data path and processed-data fallback.
- Defensive cleaning and categorical whitespace normalization.
- Missing-value imputation, numeric scaling, and categorical one-hot encoding.
- BMI and waist-to-hip-ratio feature engineering.
- Reproducible train/test splitting with stratification for classification.
- Cross-validation and grid-search hyperparameter tuning.
- Calibrated classification probabilities and out-of-fold threshold selection.
- Regression and classification evaluation reports.
- Complete saved pipelines containing feature engineering, preprocessing, and the estimator.
- Input validation and clear missing-artifact errors in the Gradio app.
- Automated tests, Ruff, Black, and GitHub Actions CI.

## Machine Learning Workflow

1. Load `data/raw/diabetes.csv` when available; otherwise use `data/processed/diabetes_cleaned.csv`.
2. Validate required columns and normalize categorical values.
3. Remove rows without a known `glyhb` target.
4. Split into training and testing partitions; classification uses stratification.
5. Apply BMI and waist-to-hip-ratio engineering inside the model pipeline.
6. Impute, scale, and encode features using training data only.
7. Tune candidate models with five-fold cross-validation.
8. Select the best regression model by CV RMSE and the best classifier by CV F1-score.
9. Calibrate the classifier and select its decision threshold using out-of-fold probabilities.
10. Evaluate on the untouched test partition.
11. Save complete pipelines and JSON results.
12. Load the pipelines in the Gradio application and validate user input before prediction.

## Model Comparison Results

Multiple algorithms were compared for both regression and classification.

Among the regression models evaluated, **Random Forest achieved the best overall performance**, with the lowest MAE, MSE, and RMSE and the highest R² score.

For classification, **Random Forest achieved the highest F1-score** among the evaluated models.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost and CatBoost
- Matplotlib
- Gradio
- Joblib

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/getabalewKemaw/DiabetesDetection.git
cd DiabetesDetection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows (Git Bash):**

```bash
source .venv/Scripts/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Configuration

Place the dataset in:

```text
data/raw/diabetes.csv
```

The original notebook workflow used the following artifact layout:

```text
models/
├── regression/
│   └── best_regression_model.pkl
├── classification/
│   └── best_classification_model.pkl
└── preprocessing/
    ├── regression_preprocessor.pkl
    └── classification_preprocessor.pkl
```

The active artifacts are:

```text
models/regression/regression_pipeline.pkl
models/classification/classification_pipeline.pkl
reports/model_results.json
```

The legacy notebook artifacts are now written under `models/notebook_artifacts/`; the application uses only the complete pipelines under `models/regression/` and `models/classification/`.

## Run the Application

From the project root directory:

```bash
python app/gradio_app.py
```

Open the local URL displayed in your terminal.

## Train the Models

The project now includes a reproducible training pipeline. From the project root:

```bash
python main.py train
```

This command loads the available dataset, validates and cleans it, performs five-fold grid-search tuning, calibrates the selected classifier, selects a classification threshold, saves complete pipelines to `models/`, and writes evaluation results and metadata to `reports/model_results.json`.

To start the application through the project entry point:

```bash
python main.py app
```

The application displays a clear message if model artifacts have not been generated yet.

## Development Checks

Install development tools and run the checks with:

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check src app main.py tests
black --check src app main.py tests
```

The model pipeline includes feature engineering, missing-value handling, categorical encoding, and the estimator in one saved artifact. This keeps training and application inference consistent.

Training also performs grid-search tuning for the candidate models, selects the classification decision threshold using out-of-fold predictions, and calibrates the selected classifier's probabilities. Results include the selected parameters, threshold analysis, ROC-AUC, F1-score, recall, and Brier score.

## Project Structure

```text
app/
└── gradio_app.py              Interactive prediction interface

data/
├── raw/                       Place the original diabetes.csv here
└── processed/                 Cleaned and experiment datasets

src/
├── config.py                  Shared paths, features, ranges, and constants
├── preprocessing/
│   ├── data_loader.py         Dataset loading and fallback behavior
│   ├── clean_data.py          Schema checks and categorical cleanup
│   ├── feature_engineering.py BMI and waist-to-hip-ratio transformer
│   ├── preprocessor.py        Reusable ColumnTransformer builder
│   └── data_splitter.py       Reproducible splitting helper
├── regression/                Regression training/evaluation helpers
├── classification/            Classification training/evaluation helpers
└── training/
    └── train_all.py           End-to-end tuned training pipeline

tests/                         Unit and smoke tests
notebooks/                     Original exploratory and experiment notebooks
notebooks/figures/             PNG visualizations generated by the notebooks
docs/improvementplan.md        Baseline review and implementation record
main.py                        Project command-line entry point
```

## Dataset and Features

The expected dataset contains these model inputs:

| Group | Columns |
| --- | --- |
| Numeric measurements | `chol`, `stab.glu`, `hdl`, `ratio`, `age`, `height`, `weight`, `bp.1s`, `bp.1d`, `waist`, `hip`, `time.ppn` |
| Categorical measurements | `location`, `gender`, `frame` |
| Regression target | `glyhb` |
| Record identifier | `id` (retained for tracking but excluded from model features) |

The pipeline creates two additional numeric features:

- `bmi = weight * 703 / height²` for pounds and inches.
- `waist_hip_ratio = waist / hip`.

Zero height or hip values are converted to missing derived values and then handled by the numeric imputer. The application also rejects invalid zero or out-of-range inputs before prediction.

## Baseline Workflow and Improvements

The original project provided notebooks for EDA, cleaning, splitting, preprocessing, regression experiments, and classification experiments. That baseline remains in `notebooks/` for learning and traceability.

The implementation improvements add the following:

1. A runnable `python main.py train` command instead of requiring notebook execution order.
2. Centralized configuration in `src/config.py`.
3. Defensive schema validation and clear dataset errors.
4. Feature engineering inside the saved scikit-learn pipeline.
5. Cross-validation and grid-search tuning instead of relying only on default parameters.
6. A final untouched test set for reporting.
7. Calibrated classifier probabilities and a threshold chosen from out-of-fold training predictions.
8. Saved JSON results containing model choices, parameters, threshold scores, and metrics.
9. Gradio validation for missing, empty, zero, and unrealistic values.
10. Automated unit tests, linting, formatting, and CI.

## Models and Evaluation

Regression candidates:

- Random Forest Regressor.
- Gradient Boosting Regressor.

Classification candidates:

- Balanced Logistic Regression.
- Balanced Random Forest Classifier.

The training process uses five-fold cross-validation on the training partition. The test partition is held back for final evaluation. Regression selection uses cross-validated RMSE. Classification selection uses cross-validated F1-score, followed by probability calibration and threshold selection.

The classification report includes:

- Accuracy, precision, recall, and F1-score.
- ROC-AUC and average precision.
- Confusion matrix.
- False-negative rate.
- Brier score for probability quality.
- F1-score at multiple candidate decision thresholds.

Exact values depend on the dataset and dependency versions. Always inspect `reports/model_results.json` after running training rather than relying on a hard-coded README result.

## Generated Visualizations

The notebooks both display plots inline and save PNG copies to `notebooks/figures/`. These files are repository-relative and can be committed, so they remain visible after pushing the repository to GitHub.

Current generated plots include:

![Missing values](notebooks/figures/eda_missing_values.png)

![Numeric distributions](notebooks/figures/eda_numeric_distributions.png)

![Correlation heatmap](notebooks/figures/eda_correlation_heatmap.png)

![Regression RMSE comparison](notebooks/figures/regression_rmse_comparison.png)

![Regression R2 comparison](notebooks/figures/regression_r2_comparison.png)

![Actual versus predicted GlyHb](notebooks/figures/regression_actual_vs_predicted.png)

![Residual distribution](notebooks/figures/regression_residual_distribution.png)

![Classification model comparison](notebooks/figures/classification_model_comparison.png)

To regenerate the notebook outputs and images locally:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_data_cleaning.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_data_splitting.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/04_data_preprocessing.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/05_regression_experment.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/06_classification_experment.ipynb
```

Run those commands from the repository root. The notebooks also discover the project root when opened from inside the `notebooks/` directory.

## Application Behavior

The Gradio application provides two tabs:

1. **GlyHb Regression:** returns a predicted GlyHb percentage.
2. **Diabetes Classification:** returns the predicted class, estimated class-1 probability, and the selected decision threshold.

The app loads the complete pipelines from `models/`. If they do not exist, it stays importable and displays a message instructing the user to run `python main.py train`.

The classification result is not simply the estimator's default `0.5` prediction. It uses the threshold selected during training and stored in `reports/model_results.json`.

## Testing and Quality Checks

The test suite covers:

- Categorical cleanup.
- BMI and waist-to-hip-ratio calculations.
- Zero-denominator handling.
- Pipeline construction.
- Application rejection of invalid input.

Run all local checks with:

```bash
pytest -q
ruff check src app main.py tests
black --check src app main.py tests
```

GitHub Actions runs the same test, lint, and formatting checks on pushes and pull requests.

## Troubleshooting

### The app says that a model is missing

Run:

```bash
python main.py train
python main.py app
```

The deployable pipelines and evaluation report are included in this repository. Notebook-only legacy artifacts and preprocessing-only pickles remain ignored. If the artifacts are regenerated, run the tests and commit the updated pipeline/report together.

### The dataset cannot be found

Place the source CSV at:

```text
data/raw/diabetes.csv
```

The current workspace also supports the included processed fallback at `data/processed/diabetes_cleaned.csv`.

### Training produces different results

The workflow fixes the random seed at `42`, but results can still vary across Python, NumPy, scikit-learn, and model-library versions. Use the pinned requirements files and record the generated JSON report with any experiment.

## Limitations and Medical Safety

This is an educational machine-learning project, not a clinical diagnostic system. The predictions have not been clinically validated and should not be used to make medical decisions.

In particular:

- A predicted class is not a confirmed diagnosis.
- A model probability is an estimate from this dataset, not a patient's true medical risk.
- The dataset is small and may not represent other populations.
- The selected `glyhb > 7.0` rule is a project target definition and must be reviewed by a qualified domain expert before any real-world use.
- False negatives and false positives have different consequences and require domain-specific threshold decisions.
- External validation, fairness analysis, monitoring, and privacy controls would be required for deployment.

## Author

[Getabalew Kemaw](https://github.com/getabalewKemaw)  
Software Engineering Student

## Repository

[GitHub – Diabetes Prediction System](https://github.com/getabalewKemaw/DiabetesDetection)

## Note

This project is intended for educational and machine learning research purposes. Its predictions are not a substitute for professional medical diagnosis.
