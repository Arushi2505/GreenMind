# GreenMind - Intelligent Crop Recommendation System

GreenMind is a machine learning web application that recommends the most suitable crop based on soil nutrients and climate conditions. It uses a trained crop classification pipeline, compares multiple ML models, and exposes both a Flask web interface and JSON API endpoints for prediction, model metadata, and explainability.

## Features

- Crop recommendation from nitrogen, phosphorus, potassium, temperature, humidity, pH, and rainfall values
- Flask-based web app with an interactive UI
- Training workflow that generates reusable model artifacts in `saved_models/`
- 22 supported crop classes, including rice, maize, cotton, coffee, mango, banana, apple, and more
- Feature engineering for nutrient ratios, climate index, soil quality, and rainfall category
- Model comparison results across classical ML, boosting, ensemble, and neural network approaches
- Explainability outputs using SHAP, LIME, permutation importance, confusion matrices, and probability breakdowns
- REST API endpoints for predictions, explanations, metadata, model results, and evaluation artifacts

## Project Structure

```text
.
|-- app.py                         # Flask application and API routes
|-- crop-recommendation.ipynb      # Main notebook for exploration/training workflow
|-- crop_explainability.py         # Explainability and visualization script
|-- requirements.txt               # Python dependencies
|-- Data/
|   `-- Crop_recommendation.csv    # Crop recommendation dataset
|-- saved_models/                  # Generated after running the notebook
|   |-- best_model.joblib          # Best trained model
|   |-- scaler.joblib              # Fitted scaler
|   |-- label_encoder.joblib       # Fitted label encoder
|   |-- metadata.json              # Model metadata and feature names
|   |-- ml_models/                 # Saved ML model variants
|   `-- dl_models/                 # Saved deep learning models
|-- explainability_output/         # SHAP, LIME, permutation, and dashboard plots
|-- templates/
|   `-- index.html                 # Web UI
`-- *.png / *.csv                  # Training, evaluation, and analysis outputs
```

## Model Summary

The current best model is **Extra Trees**, trained on 18 engineered features and 22 crop classes.

Top recorded model performance:

| Model                | Test Accuracy | F1-Score |
| -------------------- | ------------: | -------: |
| Extra Trees          |        99.32% |   99.32% |
| XGBoost              |        99.09% |   99.09% |
| Gaussian Naive Bayes |        99.09% |   99.09% |
| MLP                  |        99.09% |   99.09% |
| Bagging              |        99.09% |   99.08% |

## Input Features

The app accepts these base inputs:

- `N`: Nitrogen content
- `P`: Phosphorus content
- `K`: Potassium content
- `temperature`: Temperature in Celsius
- `humidity`: Relative humidity percentage
- `ph`: Soil pH
- `rainfall`: Rainfall in mm

The application also derives additional features such as N:P ratio, N:K ratio, NPK statistics, heat-humidity interaction, climate index, soil quality, and encoded rainfall category.

## Installation

1. Clone the repository:

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Recommended Workflow

Because serialized model files can be sensitive to Python and library versions, `saved_models/` is treated as generated output. After installing the dependencies, run the project in this order.

1. Train models and generate model artifacts:

```bash
jupyter notebook crop-recommendation.ipynb
```

Run all cells in the notebook. This should create or refresh the `saved_models/` directory with the trained model, scaler, label encoder, metadata, metrics, and supporting artifacts.

2. Generate explainability outputs:

```bash
python crop_explainability.py
```

This creates SHAP, LIME, permutation importance, confusion matrix, and dashboard plots in `explainability_output/`.

3. Start the Flask app:

```bash
python app.py
```

Then open:

```text
http://localhost:5000
```

The app runs on `0.0.0.0:5000` by default.

## API Usage

### Predict Crop

Endpoint:

```text
POST /api/predict
```

Example request:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"N\":90,\"P\":42,\"K\":43,\"temperature\":20.8,\"humidity\":82,\"ph\":6.5,\"rainfall\":202.9}"
```

### Explain Prediction

Endpoint:

```text
POST /api/explain
```

Uses SHAP when available, otherwise falls back to an importance-by-z-score explanation.

### Other Endpoints

| Endpoint                         | Description                                                              |
| -------------------------------- | ------------------------------------------------------------------------ |
| `GET /api/metadata`              | Returns model metadata, feature names, crop classes, and best model name |
| `GET /api/model-results`         | Returns model comparison and cross-validation results                    |
| `GET /api/feature-importance`    | Returns saved feature importance values                                  |
| `GET /api/classification-report` | Returns classification metrics                                           |
| `GET /api/confusion-matrix`      | Returns confusion matrix data                                            |
| `GET /api/models-list`           | Lists available saved models                                             |

## Notes for GitHub Deployment

- Do not commit local virtual environments such as `myenv/`, `.venv/`, or `venv/`.
- `saved_models/` is ignored because model files are generated artifacts and may not load reliably across different Python or library versions.
- Users should run `crop-recommendation.ipynb` first to regenerate compatible model artifacts on their own system.
- If you want the app to run immediately after cloning, publish model artifacts separately using Git LFS, a release asset, Google Drive, or another download link.
- The UI loads external fonts and Chart.js from CDNs, so internet access is useful for the full frontend experience.

## Tech Stack

- Python
- Flask
- Pandas, NumPy
- scikit-learn
- XGBoost
- LightGBM
- TensorFlow/Keras
- SHAP and LIME
- Matplotlib and Seaborn
- HTML, CSS, JavaScript

## License

This project does not currently include a license file. Add a license before publishing if you want others to use, modify, or distribute the code.
