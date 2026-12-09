# Material Science Property Prediction

A beginner-friendly, end-to-end machine learning web application that predicts the
**tensile strength (MPa)** of fibre-reinforced composite materials from their composition
and manufacturing parameters.

The project uses the **actual Kaggle Composite Material Tensile Strength Dataset**, trains a
Linear Regression baseline and a Random Forest regressor, saves the complete preprocessing +
prediction pipeline with Joblib, and serves real predictions through a Flask API and a
responsive HTML/CSS/JavaScript interface.

> **Important:** the Kaggle dataset is **synthetic** (confirmed in its Kaggle description).
> Predictions are estimates for learning, demonstrations and research. They are **not**
> experimental material certifications and must not be used for safety-critical engineering.

---

## 1. What the application does

1. Loads the real CSV with Pandas and verifies its schema.
2. Explores the data: shape, types, missing values, duplicates, statistics and target distribution.
3. Builds a scikit-learn preprocessing + regression pipeline.
4. Trains and compares Linear Regression and Random Forest.
5. Selects the model with the better **test-set R²** while checking the train/test gap for overfitting.
6. Saves the selected complete pipeline to `backend/model.pkl`.
7. Loads the pipeline in Flask and exposes:
   - `GET /health` – backend and model status
   - `GET /api/schema` – real feature names, categories, ranges and metrics
   - `POST /predict` – validated prediction endpoint
8. Builds the website form dynamically from the real dataset schema, validates inputs in the
   browser **and** on the server, and displays the real model prediction.

No prediction is hardcoded, mocked or randomly generated.

---

## 2. Dataset

| Item | Details |
| --- | --- |
| Dataset | Composite Material Tensile Strength Dataset |
| Author | Meruva Kodanda Suraj |
| Source | https://www.kaggle.com/datasets/meruvakodandasuraj/composite-material-tensile-strength-dataset |
| License | CC0: Public Domain |
| Kaggle file | `composite_material_strength.csv` |
| Local file used here | `dataset/composite_materials.csv` |
| Rows | 10,000 |
| Columns | 7 input features + 1 target |
| Nature | **Synthetic**, physics-inspired regression data |

The actual CSV schema was inspected and matches the Kaggle description. The seven input
features and the target are:

| Feature | Type | Unit | Values / observed range |
| --- | --- | --- | --- |
| `fiber_type` | Categorical | — | Aramid, Basalt, Carbon, Glass |
| `resin_type` | Categorical | — | Epoxy, Phenolic, Polyester, Vinyl Ester |
| `density_g_cm3` | Numerical | g/cm³ | 1.40 – 2.20 |
| `layer_count` | Numerical (integer) | layers | 6 – 24 |
| `curing_temperature_c` | Numerical | °C | 60.1 – 160.0 |
| `fiber_volume_fraction` | Numerical | fraction (0–1) | 0.35 – 0.70 |
| `void_content_pct` | Numerical | % | 0.50 – 3.50 |
| **`tensile_strength_mpa`** | **Target** | **MPa** | **456.4 – 4667.3** |

> If a downloaded CSV has a different schema, `train_model.py` stops with a clear error instead
> of guessing or renaming columns silently.

### Is the dataset already included?

Yes. The actual Kaggle CSV is already saved at:

```text
D:\material_science_property_prediction\dataset\composite_materials.csv
```

**No manual dataset step is required in this workspace.** If you delete the file or move the
project, you can download it again:

1. Open the Kaggle dataset page and sign in.
2. Download the dataset ZIP.
3. Extract `composite_material_strength.csv`.
4. Rename/copy it to `dataset/composite_materials.csv`.
5. Run `python train_model.py`.

Kaggle downloads normally require a Kaggle account (or API token). This project does **not**
invent a replacement dataset.

### EDA summary from the actual CSV

`python train_model.py` prints the full EDA report each time it runs. Key results:

- Shape: **10,000 rows × 8 columns**
- Data types: 2 text columns, 5 float columns, 1 integer column
- Missing values: **0 in every column**
- Duplicate rows: **0**
- Target mean: **1605.76 MPa**; standard deviation: **621.90 MPa**
- Target median: **1485.80 MPa**; minimum: **456.40 MPa**; maximum: **4667.30 MPa**
- Target skewness: **0.89** (right-skewed; most values are between roughly 878 and 2141 MPa)
- No target values are removed as outliers; they are retained as part of the real dataset.

Missing-value handling is still built into the pipeline (median for numbers, most frequent
value for categories) so prediction remains safe if a value is ever absent.

---

## 3. Machine learning workflow

1. **Load and verify** the CSV with Pandas.
2. **EDA**: print shape, column names/types, missing values, duplicates, descriptive statistics
   and a text histogram of the target.
3. **Feature/target split**:
   - `X` = the seven input features in the CSV order.
   - `y` = `tensile_strength_mpa`.
4. **Train/test split**: 80% training (8,000 rows), 20% testing (2,000 rows),
   `random_state=42`.
5. **Preprocessing pipeline**:
   - Categorical: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
   - Numerical: `SimpleImputer(strategy="median")` → `StandardScaler` for Linear Regression
     (passthrough for Random Forest, which does not need scaling).
6. **Models**:
   - **Linear Regression** – simple baseline.
   - **Random Forest Regressor** – main non-linear model, 100 trees, `min_samples_leaf=2`,
     `random_state=42`.
7. **Evaluation** on both train and test sets using MAE, MSE, RMSE and R².
8. **Selection** by highest test R², with an explicit overfitting check
   (`train R² − test R²`).
9. **Save** the selected pipeline as one Joblib object in `backend/model.pkl`, plus metadata
   in `backend/model_info.json` for the form and metrics display.
10. **Serve** the pipeline through Flask; the same one-hot encoding and imputation are applied
    to every prediction.

---

## 4. Actual model evaluation results

These are real results from training on the included Kaggle CSV
(80:20 split, `random_state=42`, scikit-learn 1.9.0). No numbers are invented.

| Model | Split | MAE (MPa) | MSE | RMSE (MPa) | R² |
| --- | --- | ---: | ---: | ---: | ---: |
| Linear Regression | Train | 99.9755 | 18997.8961 | 137.8329 | 0.9507 |
| Linear Regression | **Test** | **97.2777** | **18773.7621** | **137.0174** | **0.9523** |
| Random Forest Regressor | Train | 27.4946 | 1376.7062 | 37.1040 | 0.9964 |
| Random Forest Regressor | **Test** | **60.7537** | **6295.5748** | **79.3447** | **0.9840** |

**Selected model:** Random Forest Regressor — highest test R² (0.9840) and lower test error.

**Overfitting check:** train R² 0.9964 vs test R² 0.9840, a gap of only **0.0124**. This does
not indicate serious overfitting. The smaller, regularised forest (100 trees,
`min_samples_leaf=2`) is also only about 30 MB on disk.

Interpretation for a viva:

- R² = 0.984 means the model explains about 98.4% of the variance in the held-out test target.
- Test RMSE ≈ 79.3 MPa is the typical prediction error magnitude.
- Test MAE ≈ 60.8 MPa is the average absolute error.
- Random Forest clearly beats the Linear Regression baseline, showing non-linear
  relationships in the data.
- The dataset target has a wide range (456–4667 MPa), so these errors should always be
  reported alongside the target scale.

---

## 5. Project structure

```text
material_science_property_prediction/
├── dataset/
│   └── composite_materials.csv      # actual Kaggle CSV (10,000 rows)
├── frontend/
│   ├── index.html                   # Home, Prediction, Results, About sections
│   ├── style.css                    # dark navy scientific theme, responsive layout
│   └── script.js                    # dynamic form, validation, fetch, results
├── backend/
│   ├── app.py                       # Flask server and API
│   ├── model.pkl                    # saved preprocessing + Random Forest pipeline
│   └── model_info.json              # schema, ranges, metrics, metadata
├── train_model.py                   # EDA + training + evaluation + saving
├── package.json                     # optional npm shortcut for the Flask server
├── requirements.txt
├── README.md
└── .gitignore
```

Flask serves the files in `frontend/` using `template_folder` and `static_folder`
configuration in `backend/app.py`. There is no Node.js server and no database.

---

## 6. Installation (Windows PowerShell)

Open **PowerShell** in VS Code and run:

```powershell
cd "D:\material_science_property_prediction"

# Create and activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks the activation script, run this once for the session:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
# Then activate again.

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.10+ is recommended. This project was trained and tested with Python 3.13.1,
pandas 2.3.3, NumPy 2.4.4, scikit-learn 1.9.0, Flask 3.1.1 and joblib 1.5.3.

If you do not want a virtual environment, you can install the packages globally and still run
the same commands; a virtual environment is simply cleaner.

---

## 7. Train the model

```powershell
python train_model.py
```

This prints the EDA report and the full model comparison, then writes:

- `backend/model.pkl`
- `backend/model_info.json`

Training takes a few seconds on a normal laptop. **Retrain after installing dependencies in a
new environment** if scikit-learn warns that the saved model was created with a different
version.

---

## 8. Run the Flask application

```powershell
python backend/app.py
```

You should see:

```text
Starting Material Science Property Prediction app on http://127.0.0.1:5000
```

Open this URL in your browser:

**http://127.0.0.1:5000**

Keep the PowerShell window running while you use the site. Press `Ctrl+C` to stop the server.

Useful checks:

```powershell
Invoke-RestMethod http://127.0.0.1:5000/health
Invoke-RestMethod http://127.0.0.1:5000/api/schema
```

If port 5000 is busy:

```powershell
$env:PORT = 5001
python backend/app.py
# then open http://127.0.0.1:5001
```

### Optional npm shortcut

The application itself is **not** a Node.js application. A small `package.json` is included
only as a command shortcut for people who prefer npm:

```powershell
npm run dev      # runs: python backend/app.py
npm run train    # runs: python train_model.py
```

`npm install` is not required because the shortcut has no npm dependencies.

---

## 9. Using the website

### Home

Shows the project objective, dataset facts loaded from the backend, actual test R², and a
button to start prediction.

### Prediction

- The seven input fields are generated from `backend/model_info.json`, which comes from the
  actual CSV.
- Categorical fields are dropdowns containing only the real dataset categories.
- Numeric fields show the real training range and use suitable step sizes.
- The browser validates required values, numbers, whole-number layers and ranges.
- The Flask API independently validates feature names, types, categories and ranges.
- While predicting, the button shows a loading indicator.
- Errors are shown clearly above the form and next to invalid fields.

Example values (all valid for this dataset):

| Feature | Example |
| --- | --- |
| Fiber type | Carbon |
| Resin type | Epoxy |
| Density | 1.80 g/cm³ |
| Number of layers | 15 |
| Curing temperature | 110.6 °C |
| Fiber volume fraction | 0.53 |
| Void content | 1.99 % |

### Results

Shows the model estimate in MPa, the selected model, the exact inputs used, a comparison of
both models' actual test metrics, and a disclaimer. You can edit the parameters or start over.

### About

Explains tensile strength, the dataset, regression, preprocessing, the two models, the
evaluation metrics and the limitations in beginner-friendly language.

---

## 10. API reference

### `GET /health`

Returns `200` when both backend and model are ready; `503` with a fix message if the model
files are missing.

### `GET /api/schema`

Returns the real feature schema, categories, training ranges, selected model and metrics.

### `POST /predict`

Request body (`Content-Type: application/json`) containing all seven features:

```json
{
  "fiber_type": "Carbon",
  "resin_type": "Epoxy",
  "density_g_cm3": 1.8,
  "layer_count": 15,
  "curing_temperature_c": 110.6,
  "fiber_volume_fraction": 0.53,
  "void_content_pct": 1.99
}
```

PowerShell example:

```powershell
$body = @{
    fiber_type            = "Carbon"
    resin_type            = "Epoxy"
    density_g_cm3         = 1.8
    layer_count           = 15
    curing_temperature_c  = 110.6
    fiber_volume_fraction = 0.53
    void_content_pct      = 1.99
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" `
    -Method Post -ContentType "application/json" -Body $body
```

Successful response:

```json
{
  "success": true,
  "prediction": {
    "tensile_strength_mpa": 2908.05,
    "unit": "MPa",
    "model": "Random Forest Regressor"
  },
  "inputs": { "...": "..." },
  "disclaimer": "Estimated from a synthetic dataset. Not a material certification or a substitute for laboratory testing."
}
```

The exact prediction value may differ if you retrain with different library versions, because
Random Forest training can vary slightly across versions.

Invalid input returns `400` with an `error` and a `details` list. Missing model files return
`503` with instructions to run `python train_model.py`.

---

## 11. Validation and error handling implemented

- Required feature names: all seven must be present.
- Unknown feature names are rejected.
- Numeric types, finite values, dataset range limits and integer layer counts are checked.
- Categorical values are matched case-insensitively and normalised to the exact dataset label.
- Empty or malformed JSON is rejected.
- Wrong HTTP methods return JSON errors for API paths.
- Missing `model.pkl` / `model_info.json` does not crash the server: `/health` and `/predict`
  return a useful `503` message.
- Frontend network and server errors are displayed to the user.

---

## 12. Troubleshooting

| Problem | Fix |
| --- | --- |
| `Model file not found` / `/health` returns 503 | Run `python train_model.py`, then restart Flask. |
| `Dataset not found` | Put the real CSV at `dataset/composite_materials.csv`. |
| Schema mismatch error | Use the actual Kaggle dataset; do not rename or fabricate columns. |
| PowerShell blocks `.venv` activation | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| Port 5000 already in use | `$env:PORT = 5001` before starting, then use port 5001. |
| `InconsistentVersionWarning` when loading the model | The saved model came from a different scikit-learn version; run `python train_model.py` to rebuild it locally. |
| Frontend loads but form is missing | Check that the Flask server is running and `/api/schema` returns 200; read the error box on the page. |
| Browser shows an old page | Press `Ctrl+F5` to bypass the cache. |

---

## 13. Limitations and responsible use

- The training data is **synthetic**; it only approximates real composite behaviour.
- Important real-world factors such as fibre orientation, stacking sequence, manufacturing
  defects, temperature history and test standard are not fully represented.
- The model interpolates within the ranges observed in the CSV. Inputs outside those ranges are
  rejected rather than extrapolated.
- A high R² on synthetic data does **not** prove real-world engineering accuracy.
- This application is an educational project, not a certified design tool.

---

## 14. Quick viva explanation

1. **Problem type:** supervised regression, because tensile strength is a continuous target.
2. **Inputs:** 2 categorical + 5 numerical features from the actual CSV.
3. **Preprocessing:** median/most-frequent imputation, one-hot encoding, scaling for Linear
   Regression. All steps live inside one saved Pipeline.
4. **Split:** 80:20, `random_state=42`, to evaluate on unseen rows.
5. **Models:** Linear Regression baseline vs Random Forest main model.
6. **Metrics:** MAE, MSE, RMSE, R². Random Forest achieved test R² 0.9840 vs 0.9523 for
   Linear Regression.
7. **Overfitting:** train-test R² gap of 0.0124, so the selected model generalises well.
8. **Deployment:** Flask serves the frontend and exposes validation + prediction endpoints;
   the frontend builds its form from the saved schema and calls the real model with `fetch()`.

---

## 15. Commands to run (summary)

```powershell
cd "D:\material_science_property_prediction"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
python backend/app.py
```

Then open **http://127.0.0.1:5000**.

No manual dataset download is needed in this workspace; the actual Kaggle CSV is already
included and was used for the metrics above.
