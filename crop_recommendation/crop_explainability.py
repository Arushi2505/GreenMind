import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-darkgrid")

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed  ->  pip install shap")

try:
    import lime.lime_tabular

    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("LIME not installed  ->  pip install lime")

SAVE_DIR = "saved_models"
OUTPUT_DIR = "explainability_output"
DATA_PATH = r"Data\Crop_recommendation.csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def savefig(name):
    plt.savefig(os.path.join(OUTPUT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()


def load_artifacts():
    print("=" * 65)
    print("LOADING ARTIFACTS")
    print("=" * 65)

    le = joblib.load(os.path.join(SAVE_DIR, "label_encoder.joblib"))
    scaler = joblib.load(os.path.join(SAVE_DIR, "scaler.joblib"))

    with open(os.path.join(SAVE_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    with open(os.path.join(SAVE_DIR, "metadata.json")) as f:
        metadata = json.load(f)

    results_df = pd.read_csv(os.path.join(SAVE_DIR, "model_results.csv"))
    cv_results_df = pd.read_csv(os.path.join(SAVE_DIR, "cv_results.csv"))

    ml_models = {}
    for fname in os.listdir(os.path.join(SAVE_DIR, "ml_models")):
        if fname.endswith(".joblib"):
            name = fname[:-7].replace("_", " ")
            ml_models[name] = joblib.load(os.path.join(SAVE_DIR, "ml_models", fname))

    best_model = joblib.load(os.path.join(SAVE_DIR, "best_model.joblib"))
    best_name = metadata["best_model_name"]

    print(f"  Classes    : {len(le.classes_)}")
    print(f"  Features   : {len(feature_names)}")
    print(f"  ML models  : {len(ml_models)}")
    print(f"  Best model : {best_name}")

    return (
        le,
        scaler,
        feature_names,
        metadata,
        results_df,
        cv_results_df,
        ml_models,
        best_model,
        best_name,
    )


def load_test_data(le, scaler, feature_names):
    print("\n" + "=" * 65)
    print("LOADING TEST DATA")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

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

    X_raw = df[feature_names].values
    y = le.transform(df["label"])
    X_scaled = scaler.transform(X_raw)

    print(f"  Samples : {len(y)}")
    return X_scaled, y


def run_shap_analysis(
    model, X_scaled, feature_names, class_names, model_name, n_bg=200, n_exp=500
):
    if not SHAP_AVAILABLE:
        return

    print(f"\n  [SHAP] {model_name}")
    X_bg = shap.sample(X_scaled, n_bg, random_state=42)
    X_exp = X_scaled[:n_exp]
    tag = model_name.replace(" ", "_")

    # Build explainer
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_exp)
    except Exception:
        try:
            explainer = shap.KernelExplainer(model.predict_proba, X_bg)
            shap_values = explainer.shap_values(X_exp, nsamples=100)
        except Exception as e:
            print(f"    SHAP skipped: {e}")
            return

    sv = np.array(shap_values)
    if sv.ndim == 2:
        sv_2d = sv
        mean_abs = np.abs(sv_2d).mean(axis=0)
        is_multiclass = False
    elif sv.ndim == 3 and sv.shape[0] == len(X_exp):
        mean_abs = np.abs(sv).mean(axis=(0, 2))
        sv_2d = sv[:, :, 0]
        is_multiclass = True
    elif sv.ndim == 3:
        mean_abs = np.abs(sv).mean(axis=(0, 1))
        sv_2d = sv[0]
        is_multiclass = True
    else:
        print(f"    SHAP skipped — unrecognised shape {sv.shape}")
        return

    if sv_2d.shape[1] != len(feature_names):
        print(
            f"    SHAP skipped — feature count mismatch {sv_2d.shape[1]} vs {len(feature_names)}"
        )
        return

    sorted_idx = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.38)))
    ax.barh(
        np.array(feature_names)[sorted_idx],
        mean_abs[sorted_idx],
        color="steelblue",
        edgecolor="white",
    )
    ax.set_xlabel("Mean |SHAP value|", fontweight="bold")
    ax.set_title(f"SHAP Feature Importance — {model_name}", fontweight="bold")
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    savefig(f"shap_bar_{tag}.png")

    suffix = f" (class: {class_names[0]})" if is_multiclass else ""
    plt.figure(figsize=(12, 8))
    shap.summary_plot(sv_2d, X_exp, feature_names=feature_names, show=False)
    plt.title(f"SHAP Beeswarm — {model_name}{suffix}", fontweight="bold")
    plt.tight_layout()
    savefig(f"shap_beeswarm_{tag}.png")

    try:
        base = explainer.expected_value
        base_val = (
            float(base[0]) if isinstance(base, (list, np.ndarray)) else float(base)
        )
        exp_obj = shap.Explanation(
            values=sv_2d[0],
            base_values=base_val,
            data=X_exp[0],
            feature_names=feature_names,
        )
        plt.figure(figsize=(10, 7))
        shap.waterfall_plot(exp_obj, show=False)
        plt.title(f"SHAP Waterfall — Sample 0 — {model_name}", fontweight="bold")
        plt.tight_layout()
        savefig(f"shap_waterfall_{tag}.png")
    except Exception as e:
        print(f"    Waterfall skipped: {e}")

    print(f"    Saved SHAP plots for {model_name}")


def run_lime_analysis(
    model, X_scaled, y_test, feature_names, class_names, model_name, n_samples=4
):
    if not LIME_AVAILABLE:
        return

    print(f"\n  [LIME] {model_name}")
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_scaled,
        feature_names=feature_names,
        class_names=class_names,
        discretize_continuous=True,
        random_state=42,
    )

    indices = np.random.choice(len(X_scaled), size=n_samples, replace=False)
    tag = model_name.replace(" ", "_")

    for idx in indices:
        true_lbl = class_names[y_test[idx]]
        pred_lbl = class_names[model.predict(X_scaled[[idx]])[0]]
        try:

            exp = explainer.explain_instance(
                X_scaled[idx],
                model.predict_proba,
                num_features=min(12, len(feature_names)),
                top_labels=1,
            )
            fig = exp.as_pyplot_figure(label=exp.top_labels[0])
            plt.title(
                f"LIME — {model_name}\n"
                f"Sample {idx}  True: {true_lbl}  Pred: {pred_lbl}",
                fontsize=10,
                fontweight="bold",
            )
            plt.tight_layout()
            savefig(f"lime_{tag}_s{idx}.png")
        except Exception as e:
            print(f"    LIME sample {idx} skipped: {e}")

    print(f"    Saved LIME plots for {model_name}")


def run_permutation_importance(
    model, X_scaled, y_test, feature_names, model_name, n_repeats=20
):
    print(f"\n  [Permutation Importance] {model_name}")
    result = permutation_importance(
        model,
        X_scaled,
        y_test,
        n_repeats=n_repeats,
        random_state=42,
        scoring="accuracy",
        n_jobs=-1,
    )
    sorted_idx = result.importances_mean.argsort()[::-1]

    fig, ax = plt.subplots(figsize=(10, max(5, len(feature_names) * 0.38)))
    ax.barh(
        np.array(feature_names)[sorted_idx],
        result.importances_mean[sorted_idx],
        xerr=result.importances_std[sorted_idx],
        color="steelblue",
        edgecolor="white",
        capsize=3,
    )
    ax.set_xlabel("Mean accuracy decrease", fontweight="bold")
    ax.set_title(f"Permutation Importance — {model_name}", fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.4)
    plt.tight_layout()
    savefig(f'perm_importance_{model_name.replace(" ","_")}.png')
    print(f"    Saved permutation importance for {model_name}")


def plot_decision_boundary(model, X_scaled, y_test, class_names, model_name):
    print(f"\n  [Decision Boundary] {model_name}")

    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_scaled)

    pad = 0.5
    x0_min, x0_max = X_2d[:, 0].min() - pad, X_2d[:, 0].max() + pad
    x1_min, x1_max = X_2d[:, 1].min() - pad, X_2d[:, 1].max() + pad
    xx, yy = np.meshgrid(
        np.linspace(x0_min, x0_max, 250), np.linspace(x1_min, x1_max, 250)
    )
    Z = model.predict(pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])).reshape(
        xx.shape
    )

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.contourf(xx, yy, Z, alpha=0.22, cmap=plt.get_cmap("tab20", n))
    sc = ax.scatter(
        X_2d[:, 0], X_2d[:, 1], c=y_test, cmap=plt.get_cmap("tab20", n), s=12, alpha=0.7
    )
    cbar = plt.colorbar(sc, ax=ax, ticks=range(n))
    cbar.ax.set_yticklabels(class_names, fontsize=7)
    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)", fontsize=11)
    ax.set_title(
        f"Decision Boundary (PCA 2-D) — {model_name}", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    savefig(f'decision_boundary_{model_name.replace(" ","_")}.png')
    print(f"    Saved decision boundary for {model_name}")


def plot_prob_breakdown(model, X_scaled, y_test, class_names, model_name, n_samples=6):
    if not hasattr(model, "predict_proba"):
        return

    print(f"\n  [Probability Breakdown] {model_name}")
    idx = np.random.choice(len(X_scaled), n_samples, replace=False)
    probs = model.predict_proba(X_scaled[idx])
    preds = model.predict(X_scaled[idx])

    n_cols = 2
    n_rows = int(np.ceil(n_samples / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 3.5 * n_rows))
    axes = axes.ravel()
    chance = 1 / len(class_names)

    for i, (raw_idx, prob, pred) in enumerate(zip(idx, probs, preds)):
        true = y_test[raw_idx]
        colors = [
            (
                "#2ecc71"
                if j == true
                else "#e74c3c" if j == pred and j != true else "#aab7c4"
            )
            for j in range(len(class_names))
        ]
        axes[i].barh(class_names, prob, color=colors, edgecolor="white")
        axes[i].axvline(chance, color="grey", linestyle="--", linewidth=0.9)
        axes[i].set_xlim(0, 1)
        correct = pred == true
        axes[i].set_title(
            f"Sample {raw_idx} | True: {class_names[true]} | "
            f'Pred: {class_names[pred]} | {"OK" if correct else "WRONG"}',
            fontsize=8,
            fontweight="bold",
            color="#27ae60" if correct else "#c0392b",
        )

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle(
        f"Class Probability Breakdown — {model_name}", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()
    savefig(f'prob_breakdown_{model_name.replace(" ","_")}.png')
    print(f"    Saved probability breakdown for {model_name}")


def plot_confusion_matrix(model, X_scaled, y_test, class_names, model_name):
    print(f"\n  [Confusion Matrix] {model_name}")
    y_pred = model.predict(X_scaled)
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for ax, data, fmt, title, cmap in zip(
        axes,
        [cm, cm_pct],
        ["d", ".1f"],
        ["Counts", "Row % (Recall)"],
        ["Blues", "YlOrRd"],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            ax=ax,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.2,
            vmin=0,
            vmax=None if fmt == "d" else 100,
        )
        ax.set_title(f"Confusion Matrix ({title})", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    acc = accuracy_score(y_test, y_pred)
    plt.suptitle(
        f"{model_name}  |  Accuracy = {acc:.4f}", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    savefig(f'conf_matrix_{model_name.replace(" ","_")}.png')
    print(classification_report(y_test, y_pred, target_names=class_names))


def plot_dashboard(results_df, cv_results_df):
    print("\n  [Dashboard]")

    fig = plt.figure(figsize=(20, 13))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    top = results_df.sort_values("Test Accuracy", ascending=True).tail(15)
    bars = ax1.barh(
        top["Model"], top["Test Accuracy"], color="steelblue", edgecolor="white"
    )
    for bar, v in zip(bars, top["Test Accuracy"]):
        ax1.text(
            min(v + 0.004, 0.97),
            bar.get_y() + bar.get_height() / 2,
            f"{v:.4f}",
            va="center",
            fontsize=8,
        )
    ax1.set_xlim(0, 1)
    ax1.set_title("Test Accuracy - Top 15", fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    cv_top = cv_results_df.sort_values("CV Mean Accuracy", ascending=True).tail(15)
    ax2.barh(
        cv_top["Model"],
        cv_top["CV Mean Accuracy"],
        xerr=cv_top["CV Std Accuracy"],
        color="darksalmon",
        edgecolor="white",
        capsize=3,
    )
    ax2.set_xlim(0, 1)
    ax2.set_title("5-Fold CV Accuracy (mean +/- std)", fontweight="bold")

    ax3 = fig.add_subplot(gs[1, 0])
    top10 = results_df.head(10)
    metrics = ["Test Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
    x, w = np.arange(len(top10)), 0.2
    for i, (m, c) in enumerate(zip(metrics, colors)):
        ax3.bar(x + i * w, top10[m], w, label=m, color=c, edgecolor="white")
    ax3.set_xticks(x + w * 1.5)
    ax3.set_xticklabels(top10["Model"], rotation=40, ha="right", fontsize=8)
    ax3.set_ylim(0, 1.05)
    ax3.legend(fontsize=9)
    ax3.grid(axis="y", alpha=0.3)
    ax3.set_title("Multi-Metric Comparison - Top 10", fontweight="bold")

    ax4 = fig.add_subplot(gs[1, 1])
    gap = (results_df["Train Accuracy"] - results_df["Test Accuracy"]).clip(lower=0)
    ax4.barh(
        results_df["Model"],
        gap,
        color=["#e74c3c" if g > 0.02 else "#2ecc71" for g in gap],
        edgecolor="white",
    )
    ax4.axvline(
        0.02, color="orange", linestyle="--", linewidth=1.2, label="2% threshold"
    )
    ax4.legend(fontsize=9)
    ax4.invert_yaxis()
    ax4.set_title("Overfitting Gap (red = concern)", fontweight="bold")

    plt.suptitle(
        "Crop Recommendation - Model Comparison Dashboard",
        fontsize=15,
        fontweight="bold",
    )
    savefig("model_comparison_dashboard.png")
    print("    Saved dashboard")


def explain_single_prediction(model, scaler, le, feature_names, raw_input):
    """Pass a dict with raw sensor values; prints prediction + top-5 probs."""
    N, P, K = raw_input["N"], raw_input["P"], raw_input["K"]
    T, H, R = raw_input["temperature"], raw_input["humidity"], raw_input["rainfall"]
    PH = raw_input["ph"]

    eng = dict(
        N=N,
        P=P,
        K=K,
        temperature=T,
        humidity=H,
        ph=PH,
        rainfall=R,
        N_P_ratio=N / (P + 1),
        N_K_ratio=N / (K + 1),
        P_K_ratio=P / (K + 1),
        NPK_sum=N + P + K,
        NPK_mean=(N + P + K) / 3,
        NPK_std=np.std([N, P, K]),
        temp_humidity_interaction=T * H,
        temp_squared=T**2,
        climate_index=(T * H) / (R + 1),
        soil_quality=PH * ((N + P + K) / 3),
        rainfall_cat_encoded=2,
    )

    row = np.array([[eng[f] for f in feature_names]])
    row_sc = scaler.transform(row)
    pred = le.inverse_transform(model.predict(row_sc))[0]

    print(f"\n  Input      : {raw_input}")
    print(f"  Prediction : {pred}")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(row_sc)[0]
        top5 = np.argsort(probs)[::-1][:5]
        print("  Top-5 probabilities:")
        for j in top5:
            print(f"    {le.classes_[j]:20s} {probs[j]*100:6.2f}%")

    return pred


print("\n" + "=" * 65)
print(" CROP RECOMMENDATION - EXPLAINABILITY PIPELINE")
print("=" * 65)

(
    le,
    scaler,
    feature_names,
    metadata,
    results_df,
    cv_results_df,
    ml_models,
    best_model,
    best_name,
) = load_artifacts()

class_names = le.classes_.tolist()
X_scaled, y_test = load_test_data(le, scaler, feature_names)

plot_dashboard(results_df, cv_results_df)

# Best model + up to 3 more from top results
target_models = {best_name: best_model}
for name in results_df.head(4)["Model"]:
    if name in ml_models and name != best_name:
        target_models[name] = ml_models[name]

for model_name, model in target_models.items():
    print(f"\n{'='*65}")
    print(f"  EXPLAINING: {model_name}")
    print("=" * 65)

    plot_confusion_matrix(model, X_scaled, y_test, class_names, model_name)
    run_permutation_importance(model, X_scaled, y_test, feature_names, model_name)
    plot_prob_breakdown(model, X_scaled, y_test, class_names, model_name)
    plot_decision_boundary(model, X_scaled, y_test, class_names, model_name)
    run_shap_analysis(model, X_scaled, feature_names, class_names, model_name)
    run_lime_analysis(model, X_scaled, y_test, feature_names, class_names, model_name)

print("\n" + "=" * 65)
print("  SINGLE SAMPLE DEMO")
print("=" * 65)
explain_single_prediction(
    best_model,
    scaler,
    le,
    feature_names,
    {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    },
)

print("\n" + "=" * 65)
print(f"  All outputs saved to: ./{OUTPUT_DIR}/")
print("=" * 65)
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"    {f}")
print("\nDone.")
