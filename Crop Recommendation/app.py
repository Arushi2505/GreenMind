import os
import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

MODELS_DIR = "saved_models"

FEATURE_LABELS = {
    "N": ("Nitrogen", "kg/ha"),
    "P": ("Phosphorus", "kg/ha"),
    "K": ("Potassium", "kg/ha"),
    "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"),
    "ph": ("Soil pH", ""),
    "rainfall": ("Rainfall", "mm"),
    "N_P_ratio": ("N:P Ratio", ""),
    "N_K_ratio": ("N:K Ratio", ""),
    "P_K_ratio": ("P:K Ratio", ""),
    "NPK_sum": ("Total NPK", "kg/ha"),
    "NPK_mean": ("Average NPK", "kg/ha"),
    "NPK_std": ("NPK Variability", ""),
    "temp_humidity_interaction": ("Heat-Humidity", ""),
    "temp_squared": ("Heat Intensity", ""),
    "climate_index": ("Climate Index", ""),
    "soil_quality": ("Soil Quality", ""),
    "rainfall_cat_encoded": ("Rainfall Class", ""),
}

PRIORITY_FEATURES = {"N", "P", "K", "temperature", "humidity", "ph", "rainfall"}


def load_artifacts():
    """Load saved models and preprocessors once at startup."""
    artifacts = {}

    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        artifacts["metadata"] = json.load(f)

    artifacts["le"] = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
    artifacts["scaler"] = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    artifacts["best_model"] = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))

    ml_dir = os.path.join(MODELS_DIR, "ml_models")
    artifacts["ml_models"] = {}
    if os.path.isdir(ml_dir):
        for fname in os.listdir(ml_dir):
            if fname.endswith(".joblib"):
                name = fname.replace(".joblib", "").replace("_", " ")
                artifacts["ml_models"][name] = joblib.load(os.path.join(ml_dir, fname))

    artifacts["model_results"] = pd.read_csv(
        os.path.join(MODELS_DIR, "model_results.csv")
    ).to_dict(orient="records")
    artifacts["cv_results"] = pd.read_csv(
        os.path.join(MODELS_DIR, "cv_results.csv")
    ).to_dict(orient="records")

    with open(os.path.join(MODELS_DIR, "feature_importances.json")) as f:
        artifacts["feature_importances"] = json.load(f)

    with open(os.path.join(MODELS_DIR, "classification_report.json")) as f:
        artifacts["classification_report"] = json.load(f)

    with open(os.path.join(MODELS_DIR, "confusion_matrix.json")) as f:
        artifacts["confusion_matrix"] = json.load(f)

    artifacts["shap_bg"] = None
    DATA_PATH = "Data/Crop_recommendation.csv"
    if SHAP_AVAILABLE and os.path.exists(DATA_PATH):
        try:
            df = pd.read_csv(DATA_PATH)
            df = _engineer_df(df)
            feat_names = artifacts["metadata"]["feature_names"]
            X_all = artifacts["scaler"].transform(df[feat_names].values)
            bg_idx = np.random.default_rng(42).choice(
                len(X_all), size=min(200, len(X_all)), replace=False
            )
            artifacts["shap_bg"] = X_all[bg_idx]
        except Exception as e:
            print(f"  [WARN] SHAP background sample skipped: {e}")

    print("✓ All artifacts loaded successfully.")
    return artifacts


def _engineer_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["N_P_ratio"] = df["N"] / (df["P"] + 1)
    df["N_K_ratio"] = df["N"] / (df["K"] + 1)
    df["P_K_ratio"] = df["P"] / (df["K"] + 1)
    df["NPK_sum"] = df["N"] + df["P"] + df["K"]
    df["NPK_mean"] = df[["N", "P", "K"]].mean(axis=1)
    df["NPK_std"] = df[["N", "P", "K"]].std(axis=1)
    df["temp_humidity_interaction"] = df["temperature"] * df["humidity"]
    df["temp_squared"] = df["temperature"] ** 2
    df["climate_index"] = (df["temperature"] * df["humidity"]) / (df["rainfall"] + 1)
    df["soil_quality"] = df["ph"] * df["NPK_mean"]
    df["rainfall_category"] = pd.cut(
        df["rainfall"],
        bins=5,
        labels=["very_low", "low", "medium", "high", "very_high"],
    )
    df["rainfall_cat_encoded"] = df["rainfall_category"].cat.codes
    return df


ARTIFACTS = load_artifacts()


CROP_INFO = {
    "rice": {"emoji": "🌾", "season": "Kharif", "water": "High", "temp": "20–35°C"},
    "maize": {"emoji": "🌽", "season": "Kharif", "water": "Medium", "temp": "18–27°C"},
    "chickpea": {"emoji": "🫘", "season": "Rabi", "water": "Low", "temp": "15–25°C"},
    "kidneybeans": {
        "emoji": "🫘",
        "season": "Kharif",
        "water": "Medium",
        "temp": "18–24°C",
    },
    "pigeonpeas": {
        "emoji": "🌿",
        "season": "Kharif",
        "water": "Low",
        "temp": "18–29°C",
    },
    "mothbeans": {"emoji": "🌿", "season": "Kharif", "water": "Low", "temp": "25–35°C"},
    "mungbean": {"emoji": "🫘", "season": "Kharif", "water": "Low", "temp": "25–35°C"},
    "blackgram": {"emoji": "🫘", "season": "Kharif", "water": "Low", "temp": "25–35°C"},
    "lentil": {"emoji": "🫘", "season": "Rabi", "water": "Low", "temp": "15–25°C"},
    "pomegranate": {
        "emoji": "🍎",
        "season": "Annual",
        "water": "Low",
        "temp": "25–35°C",
    },
    "banana": {"emoji": "🍌", "season": "Annual", "water": "High", "temp": "20–30°C"},
    "mango": {"emoji": "🥭", "season": "Annual", "water": "Medium", "temp": "24–27°C"},
    "grapes": {"emoji": "🍇", "season": "Annual", "water": "Medium", "temp": "15–40°C"},
    "watermelon": {
        "emoji": "🍉",
        "season": "Summer",
        "water": "Medium",
        "temp": "18–28°C",
    },
    "muskmelon": {
        "emoji": "🍈",
        "season": "Summer",
        "water": "Medium",
        "temp": "25–35°C",
    },
    "apple": {"emoji": "🍏", "season": "Annual", "water": "Medium", "temp": "21–24°C"},
    "orange": {"emoji": "🍊", "season": "Annual", "water": "Medium", "temp": "15–30°C"},
    "papaya": {"emoji": "🍈", "season": "Annual", "water": "Medium", "temp": "22–26°C"},
    "coconut": {"emoji": "🥥", "season": "Annual", "water": "High", "temp": "27–32°C"},
    "cotton": {"emoji": "🌱", "season": "Kharif", "water": "Medium", "temp": "21–35°C"},
    "jute": {"emoji": "🌿", "season": "Kharif", "water": "High", "temp": "24–37°C"},
    "coffee": {"emoji": "☕", "season": "Annual", "water": "Medium", "temp": "15–24°C"},
}


def engineer_features(base: dict) -> np.ndarray:
    N, P, K = base["N"], base["P"], base["K"]
    T, H, pH, R = base["temperature"], base["humidity"], base["ph"], base["rainfall"]

    features = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": T,
        "humidity": H,
        "ph": pH,
        "rainfall": R,
        "N_P_ratio": N / (P + 1),
        "N_K_ratio": N / (K + 1),
        "P_K_ratio": P / (K + 1),
        "NPK_sum": N + P + K,
        "NPK_mean": (N + P + K) / 3,
        "NPK_std": float(np.std([N, P, K])),
        "temp_humidity_interaction": T * H,
        "temp_squared": T**2,
        "climate_index": (T * H) / (R + 1),
        "soil_quality": pH * ((N + P + K) / 3),
        "rainfall_cat_encoded": int(pd.cut([R], bins=5, labels=[0, 1, 2, 3, 4])[0]),
    }

    feature_names = ARTIFACTS["metadata"]["feature_names"]
    return np.array([[features[f] for f in feature_names]])


def _fallback_explain(
    model, X_raw: np.ndarray, X_scaled: np.ndarray, feature_names: list
) -> list:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        importances = np.ones(len(feature_names)) / len(feature_names)

    rows = []
    for i, fname in enumerate(feature_names):
        label, unit = FEATURE_LABELS.get(fname, (fname, ""))
        raw_val = float(X_raw[0, i])
        z_val = float(X_scaled[0, i])
        imp = float(importances[i])
        contrib = imp * z_val
        rows.append(
            {
                "feature": fname,
                "label": label,
                "unit": unit,
                "value": round(raw_val, 3),
                "contribution": round(contrib, 6),
                "favorable": contrib >= 0,
                "method": "importance×zscore",
            }
        )
    return rows


def _shap_explain(model, X_scaled: np.ndarray, pred_class: int) -> np.ndarray | None:
    """
    Attempt TreeExplainer, fall back to KernelExplainer.
    Returns a 1-D array of SHAP values for the predicted class (n_features,),
    or None on failure.
    """
    if not SHAP_AVAILABLE:
        return None

    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_scaled)
        sv = np.array(shap_vals)

        if isinstance(shap_vals, list):
            return np.array(shap_vals[pred_class][0])

        if sv.ndim == 3 and sv.shape[0] == X_scaled.shape[0]:
            return sv[0, :, pred_class]

        if sv.ndim == 3:
            return sv[pred_class][0]

        if sv.ndim == 2:
            return sv[0]

    except Exception:
        pass

    if ARTIFACTS.get("shap_bg") is not None:
        try:
            ke = shap.KernelExplainer(model.predict_proba, ARTIFACTS["shap_bg"])
            sv = ke.shap_values(X_scaled, nsamples=80)
            if isinstance(sv, list):
                return np.array(sv[pred_class][0])
            return np.array(sv)[0]
        except Exception:
            pass

    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    POST JSON: { N, P, K, temperature, humidity, ph, rainfall, model? }
    Returns: { crop, confidence, top3, crop_info, model_used }
    """
    data = request.get_json(force=True)

    required = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        base = {k: float(data[k]) for k in required}
        model_name = data.get("model", "best")

        if model_name == "best":
            model = ARTIFACTS["best_model"]
            model_used = ARTIFACTS["metadata"]["best_model_name"]
        else:
            safe = model_name.replace(" ", "_").replace("(", "").replace(")", "")
            model = ARTIFACTS["ml_models"].get(safe, ARTIFACTS["best_model"])
            model_used = model_name

        X = engineer_features(base)
        X_sc = ARTIFACTS["scaler"].transform(X)

        pred_idx = model.predict(X_sc)[0]
        crop_name = ARTIFACTS["le"].inverse_transform([pred_idx])[0]

        top3, confidence = [], 100.0
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_sc)[0]
            confidence = float(proba[pred_idx]) * 100
            top3 = [
                {
                    "crop": ARTIFACTS["le"].inverse_transform([i])[0],
                    "probability": round(float(proba[i]) * 100, 2),
                }
                for i in np.argsort(proba)[::-1][:3]
            ]
        else:
            top3 = [{"crop": crop_name, "probability": 100.0}]

        info = CROP_INFO.get(
            crop_name.lower(),
            {"emoji": "🌱", "season": "N/A", "water": "N/A", "temp": "N/A"},
        )

        return jsonify(
            {
                "crop": crop_name,
                "confidence": round(confidence, 2),
                "top3": top3,
                "crop_info": info,
                "model_used": model_used,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/explain", methods=["POST"])
def explain():
    """
    POST JSON: same payload as /api/predict
    Returns:
      {
        factors: [
          {
            feature, label, unit, value,
            contribution,   # raw SHAP value (or importance×zscore fallback)
            pct,            # 0–100 normalised magnitude for bar width
            favorable,      # bool — pushes toward this crop recommendation
            method          # 'shap' | 'importance×zscore'
          }, ...            # top 6, sorted by |contribution|
        ],
        method: 'shap' | 'importance×zscore'
      }
    """
    data = request.get_json(force=True)
    required = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        base = {k: float(data[k]) for k in required}
        model_name = data.get("model", "best")

        model = (
            ARTIFACTS["best_model"]
            if model_name == "best"
            else ARTIFACTS["ml_models"].get(model_name, ARTIFACTS["best_model"])
        )

        X = engineer_features(base)
        X_sc = ARTIFACTS["scaler"].transform(X)

        pred_class = int(model.predict(X_sc)[0])
        feature_names = ARTIFACTS["metadata"]["feature_names"]

        shap_vec = _shap_explain(model, X_sc, pred_class)
        used_method = "importance×zscore"
        contributions = []

        if shap_vec is not None and len(shap_vec) == len(feature_names):
            used_method = "shap"
            for i, fname in enumerate(feature_names):
                label, unit = FEATURE_LABELS.get(fname, (fname, ""))
                sv = float(shap_vec[i])
                contributions.append(
                    {
                        "feature": fname,
                        "label": label,
                        "unit": unit,
                        "value": round(float(X[0, i]), 3),
                        "contribution": round(sv, 6),
                        "favorable": sv >= 0,
                        "method": "shap",
                    }
                )
        else:
            contributions = _fallback_explain(model, X, X_sc, feature_names)

        contributions.sort(key=lambda c: abs(c["contribution"]), reverse=True)
        top6 = contributions[:6]

        max_abs = max((abs(c["contribution"]) for c in top6), default=1.0)
        for c in top6:
            c["pct"] = round(abs(c["contribution"]) / max_abs * 100, 1)

        return jsonify({"factors": top6, "method": used_method})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/metadata")
def metadata():
    return jsonify(ARTIFACTS["metadata"])


@app.route("/api/model-results")
def model_results():
    return jsonify(
        {"results": ARTIFACTS["model_results"], "cv_results": ARTIFACTS["cv_results"]}
    )


@app.route("/api/feature-importance")
def feature_importance():
    return jsonify(ARTIFACTS["feature_importances"])


@app.route("/api/classification-report")
def classification_report_api():
    return jsonify(ARTIFACTS["classification_report"])


@app.route("/api/confusion-matrix")
def confusion_matrix_api():
    return jsonify(ARTIFACTS["confusion_matrix"])


@app.route("/api/models-list")
def models_list():
    names = ["best"] + list(ARTIFACTS["ml_models"].keys())
    return jsonify({"models": names})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Crop Recommendation API — Starting")
    print("=" * 60)
    print(f"  Best model : {ARTIFACTS['metadata']['best_model_name']}")
    print(f"  Classes    : {ARTIFACTS['metadata']['num_classes']}")
    print(f"  Features   : {ARTIFACTS['metadata']['num_features']}")
    print(
        f"  SHAP       : {'enabled' if SHAP_AVAILABLE else 'disabled (pip install shap)'}"
    )
    print("=" * 60 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
