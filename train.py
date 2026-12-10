"""
Intelligent Resume Screening & Candidate Scoring System
========================================================
Complete ML Training Pipeline

Stages:
    1. Data Loading & Validation
    2. Feature Engineering  (suitability_score)
    3. Exploratory Data Analysis
    4. Regression Models    (Simple LR · Multiple LR · Polynomial · KNN)
    5. Classification Models(LDA · KNN)
    6. Unsupervised Learning (K-Means · PCA)
    7. Model + Results Export

Usage:
    python train.py
"""

# ── Stdlib ────────────────────────────────────────────────────────────────────
import os
import json
import warnings
warnings.filterwarnings("ignore")

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error,
    precision_score, r2_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

# Paths — works whether candidates.csv is at root or inside data/
_ROOT = os.path.dirname(os.path.abspath(__file__))

def _find_csv(name: str) -> str:
    """Return path to <name> checking root then data/ subfolder."""
    candidates = [
        os.path.join(_ROOT, name),
        os.path.join(_ROOT, "data", name),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return candidates[0]   # will fail gracefully with a clear error

DATA_PATH   = _find_csv("candidates.csv")
MODELS_DIR  = os.path.join(_ROOT, "models")
PLOTS_DIR   = os.path.join(_ROOT, "plots")
DATA_DIR    = os.path.dirname(DATA_PATH)

FEATURE_COLUMNS = [
    "experience_years",
    "cgpa",
    "internships",
    "projects",
    "certifications",
    "skills_score",
    "soft_skills_score",
]

SCORE_WEIGHTS = {
    "experience_years":  0.20,
    "cgpa":              0.15,
    "internships":       0.10,
    "projects":          0.15,
    "certifications":    0.10,
    "skills_score":      0.20,
    "soft_skills_score": 0.10,
}

OPTIMAL_K = 4   # K-Means clusters

# Palette (matches dashboard)
COLORS = ["#6C63FF", "#FF6584", "#43E97B", "#FFB347", "#4FACFE", "#F093FB", "#FE6B8B"]
CLUSTER_HEX = ["#6C63FF", "#FF6584", "#43E97B", "#FFB347"]

# Plot style
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except OSError:
    try:
        plt.style.use("seaborn-darkgrid")
    except OSError:
        plt.style.use("ggplot")


# ═════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _banner(title: str) -> None:
    print(f"\n{'═'*62}")
    print(f"  {title}")
    print(f"{'═'*62}")


def _ok(msg: str) -> None:
    print(f"   ✅  {msg}")


def _info(msg: str) -> None:
    print(f"   ℹ️   {msg}")


def _save_fig(filename: str) -> None:
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    _ok(filename)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    _banner("STEP 1 · DATA LOADING")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'.\n"
            "Place candidates.csv in the project root or in data/ and re-run."
        )

    df = pd.read_csv(DATA_PATH)
    _ok(f"Loaded  '{DATA_PATH}'")
    _info(f"Shape   {df.shape[0]:,} rows × {df.shape[1]} columns")
    _info(f"Columns {list(df.columns)}")

    # Validate required columns
    missing_cols = [c for c in FEATURE_COLUMNS + ["hired"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Handle missing values
    n_missing = df[FEATURE_COLUMNS].isnull().sum().sum()
    if n_missing > 0:
        _info(f"Filling {n_missing} missing values with column medians")
        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(df[FEATURE_COLUMNS].median())
    else:
        _ok("No missing values in feature columns")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def engineer_suitability_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a synthetic suitability score (0–100) that:
      • Is a weighted linear combo of normalised features  (base)
      • Has non-linear interaction terms  (so poly > linear)
      • Has Gaussian noise               (irreducible error)
    """
    _banner("STEP 2 · FEATURE ENGINEERING — Suitability Score")

    scaler = MinMaxScaler()
    norm = pd.DataFrame(
        scaler.fit_transform(df[FEATURE_COLUMNS]),
        columns=FEATURE_COLUMNS,
        index=df.index,
    )
    joblib.dump(scaler, os.path.join(MODELS_DIR, "score_scaler.pkl"))

    base = sum(norm[col] * w for col, w in SCORE_WEIGHTS.items()) * 100

    interaction = (
        norm["cgpa"] * norm["skills_score"] * 8.0
        + norm["experience_years"] * norm["projects"] * 5.0
    )

    np.random.seed(42)
    noise = np.random.normal(0, 3.5, len(df))

    df["suitability_score"] = np.round(np.clip(base * 0.85 + interaction + noise, 0, 100), 2)

    _info(f"Range  {df['suitability_score'].min():.1f} – {df['suitability_score'].max():.1f}")
    _info(f"Mean   {df['suitability_score'].mean():.2f}")
    _info(f"Std    {df['suitability_score'].std():.2f}")
    _ok("'suitability_score' column added")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — EXPLORATORY DATA ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def perform_eda(df: pd.DataFrame) -> None:
    _banner("STEP 3 · EXPLORATORY DATA ANALYSIS")

    all_cols = FEATURE_COLUMNS + ["suitability_score", "hired"]

    # ── 1. Correlation heatmap ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 9))
    corr = df[all_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlBu_r", center=0, square=True,
        linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()
    _save_fig("correlation_heatmap.png")

    # ── 2. Feature distributions ────────────────────────────────────────────
    plot_cols = FEATURE_COLUMNS + ["suitability_score"]
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for i, (col, ax) in enumerate(zip(plot_cols, axes.flatten())):
        ax.hist(df[col], bins=35, color=COLORS[i % len(COLORS)],
                alpha=0.8, edgecolor="white", linewidth=0.5)
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", alpha=0.3)
    axes.flatten()[-1].set_visible(False)
    plt.suptitle("Feature Distributions", fontsize=18, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save_fig("feature_distributions.png")

    # ── 3. Hiring decision bar chart ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["hired"].value_counts().sort_index()
    bars = ax.bar(
        ["Rejected (0)", "Selected (1)"],
        counts.values,
        color=["#FF6584", "#43E97B"],
        edgecolor="white", width=0.5,
    )
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 30,
            f"{val:,}", ha="center", fontsize=14, fontweight="bold",
        )
    ax.set_title("Hiring Decision Distribution", fontsize=16, fontweight="bold")
    ax.set_ylabel("Number of Candidates")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_fig("hiring_distribution.png")

    # ── 4. Box plots by hiring status ───────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    for i, (col, ax) in enumerate(zip(FEATURE_COLUMNS, axes.flatten())):
        bp = ax.boxplot(
            [df[df["hired"] == 0][col], df[df["hired"] == 1][col]],
            tick_labels=["Rejected", "Selected"],
            patch_artist=True, widths=0.5,
            medianprops=dict(color="black", linewidth=2),
        )
        for box, colour in zip(bp["boxes"], ["#FF6584", "#43E97B"]):
            box.set_facecolor(colour)
            box.set_alpha(0.65)
        ax.set_title(col.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    axes.flatten()[-1].set_visible(False)
    plt.suptitle("Feature Comparison: Rejected vs Selected",
                 fontsize=18, fontweight="bold")
    plt.tight_layout()
    _save_fig("features_by_hired.png")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — REGRESSION MODELS
# ═════════════════════════════════════════════════════════════════════════════

def _reg_metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 4),
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
    }


def _print_reg(m: dict) -> None:
    print(f"      RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R²={m['R2']:.4f}")


def train_regression_models(
    X_train, X_test, y_train, y_test
) -> dict:
    _banner("STEP 4 · REGRESSION — Predicting Suitability Score")

    results: dict = {}
    predictions: dict = {}

    # 1. Simple Linear Regression (CGPA only)
    print("\n   1️⃣  Simple Linear Regression  (CGPA only)")
    idx = FEATURE_COLUMNS.index("cgpa")
    Xc_train, Xc_test = X_train[:, idx:idx+1], X_test[:, idx:idx+1]
    slr = LinearRegression().fit(Xc_train, y_train)
    y_pred = slr.predict(Xc_test)
    results["Simple Linear Regression"] = _reg_metrics(y_test, y_pred)
    predictions["Simple Linear Regression"] = y_pred
    joblib.dump(slr, os.path.join(MODELS_DIR, "simple_linear_regression.pkl"))
    _print_reg(results["Simple Linear Regression"])

    # 2. Multiple Linear Regression
    print("\n   2️⃣  Multiple Linear Regression  (all features)")
    mlr = LinearRegression().fit(X_train, y_train)
    y_pred = mlr.predict(X_test)
    results["Multiple Linear Regression"] = _reg_metrics(y_test, y_pred)
    predictions["Multiple Linear Regression"] = y_pred
    joblib.dump(mlr, os.path.join(MODELS_DIR, "multiple_linear_regression.pkl"))
    _print_reg(results["Multiple Linear Regression"])

    # 3. Polynomial Regression (degree 2)
    print("\n   3️⃣  Polynomial Regression  (degree 2)")
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xp_train = poly.fit_transform(X_train)
    Xp_test  = poly.transform(X_test)
    pr = LinearRegression().fit(Xp_train, y_train)
    y_pred = pr.predict(Xp_test)
    results["Polynomial Regression"] = _reg_metrics(y_test, y_pred)
    predictions["Polynomial Regression"] = y_pred
    joblib.dump(pr,   os.path.join(MODELS_DIR, "polynomial_regression.pkl"))
    joblib.dump(poly, os.path.join(MODELS_DIR, "polynomial_features.pkl"))
    _print_reg(results["Polynomial Regression"])

    # 4. KNN Regressor
    print("\n   4️⃣  KNN Regressor  (k=5, distance-weighted)")
    knn = KNeighborsRegressor(n_neighbors=5, weights="distance").fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    results["KNN Regressor"] = _reg_metrics(y_test, y_pred)
    predictions["KNN Regressor"] = y_pred
    joblib.dump(knn, os.path.join(MODELS_DIR, "knn_regressor.pkl"))
    _print_reg(results["KNN Regressor"])

    _plot_regression(y_test, predictions, results)
    return results


def _plot_regression(y_test, predictions: dict, results: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for ax, (name, y_pred), colour in zip(
        axes.flatten(), predictions.items(), COLORS
    ):
        ax.scatter(y_test, y_pred, alpha=0.3, color=colour, s=12, edgecolors="none")
        lims = [
            min(y_test.min(), y_pred.min()) - 2,
            max(y_test.max(), y_pred.max()) + 2,
        ]
        ax.plot(lims, lims, "r--", lw=2, alpha=0.8, label="Perfect prediction")
        ax.set_xlabel("Actual Score", fontsize=11)
        ax.set_ylabel("Predicted Score", fontsize=11)
        ax.set_title(
            f"{name}\nR² = {results[name]['R2']:.4f}",
            fontsize=12, fontweight="bold",
        )
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    plt.suptitle(
        "Regression: Actual vs Predicted Suitability Score",
        fontsize=16, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    _save_fig("regression_comparison.png")

    # Horizontal bar — metric comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    model_names = list(results.keys())
    short = [
        n.replace(" Regression", "\nRegression").replace(" Regressor", "\nRegressor")
        for n in model_names
    ]
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        vals = [results[m][metric] for m in model_names]
        bars = ax.barh(short, vals, color=COLORS[:len(model_names)],
                       edgecolor="white", alpha=0.85)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_width() + 0.005 * (max(vals) or 1),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontweight="bold", fontsize=10,
            )
        ax.set_title("R² Score" if metric == "R2" else metric,
                     fontsize=14, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
    plt.suptitle("Regression Model Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig("regression_metrics.png")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — CLASSIFICATION MODELS
# ═════════════════════════════════════════════════════════════════════════════

def _cls_metrics(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "Accuracy":         round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision":        round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall":           round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1-Score":         round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Confusion Matrix": cm.tolist(),
    }


def _print_cls(name: str, m: dict) -> None:
    cm = np.array(m["Confusion Matrix"])
    print(f"      Accuracy={m['Accuracy']:.4f}  Precision={m['Precision']:.4f}"
          f"  Recall={m['Recall']:.4f}  F1={m['F1-Score']:.4f}")
    print(f"      TN={cm[0,0]}  FP={cm[0,1]}  FN={cm[1,0]}  TP={cm[1,1]}")


def train_classification_models(
    X_train, X_test, y_train, y_test
) -> dict:
    _banner("STEP 5 · CLASSIFICATION — Selected / Rejected")

    results: dict = {}

    # 1. LDA
    print("\n   1️⃣  Linear Discriminant Analysis (LDA)")
    lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
    results["LDA"] = _cls_metrics(y_test, lda.predict(X_test))
    joblib.dump(lda, os.path.join(MODELS_DIR, "lda_classifier.pkl"))
    _print_cls("LDA", results["LDA"])
    _plot_cm(np.array(results["LDA"]["Confusion Matrix"]), "LDA", "Blues")

    # 2. KNN Classifier
    print("\n   2️⃣  KNN Classifier  (k=5, distance-weighted)")
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance").fit(X_train, y_train)
    results["KNN Classifier"] = _cls_metrics(y_test, knn.predict(X_test))
    joblib.dump(knn, os.path.join(MODELS_DIR, "knn_classifier.pkl"))
    _print_cls("KNN Classifier", results["KNN Classifier"])
    _plot_cm(np.array(results["KNN Classifier"]["Confusion Matrix"]),
             "KNN Classifier", "Purples")

    _plot_cls_comparison(results)
    return results


def _plot_cm(cm: np.ndarray, model_name: str, cmap: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=cmap,
        xticklabels=["Rejected", "Selected"],
        yticklabels=["Rejected", "Selected"],
        ax=ax, annot_kws={"size": 18},
        linewidths=1, linecolor="white",
    )
    ax.set_title(f"{model_name} — Confusion Matrix", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    plt.tight_layout()
    fname = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    _save_fig(fname)


def _plot_cls_comparison(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(metrics))
    width = 0.3
    palette = ["#6C63FF", "#FF6584"]

    for i, (name, m) in enumerate(results.items()):
        vals = [m[k] for k in metrics]
        bars = ax.bar(x + i * width, vals, width, label=name,
                      color=palette[i], edgecolor="white", alpha=0.85)
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.3f}",
                ha="center", fontweight="bold", fontsize=10,
            )

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Classification Model Comparison", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_fig("classification_comparison.png")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — UNSUPERVISED LEARNING
# ═════════════════════════════════════════════════════════════════════════════

def perform_clustering(X_scaled: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    _banner("STEP 6 · UNSUPERVISED LEARNING — K-Means + PCA")

    # ── Elbow method ──────────────────────────────────────────────────────────
    print("\n   📍 Elbow method: K = 2 … 10")
    K_range = range(2, 11)
    inertias = [
        KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled).inertia_
        for k in K_range
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(list(K_range), inertias, "o-", lw=2.5, ms=9, color="#6C63FF")
    ax.axvline(OPTIMAL_K, color="#FF6584", ls="--", lw=2, alpha=0.8,
               label=f"Chosen K = {OPTIMAL_K}")
    ax.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax.set_ylabel("Inertia (WCSS)", fontsize=12)
    ax.set_title("Elbow Method for Optimal K", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_fig("elbow_method.png")

    # ── K-Means ───────────────────────────────────────────────────────────────
    print(f"\n   📍 K-Means  K={OPTIMAL_K}")
    kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df["cluster"] = clusters
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans.pkl"))

    profile_cols = FEATURE_COLUMNS + ["suitability_score", "hired"]
    profiles = df.groupby("cluster")[profile_cols].mean().round(2)
    profiles.to_csv(os.path.join(MODELS_DIR, "cluster_profiles.csv"))
    print("\n" + profiles.to_string())

    # ── PCA (2D) ──────────────────────────────────────────────────────────────
    print(f"\n   📍 PCA: {len(FEATURE_COLUMNS)} → 2 components")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    joblib.dump(pca, os.path.join(MODELS_DIR, "pca.pkl"))
    ev = pca.explained_variance_ratio_
    _info(f"PC1={ev[0]*100:.1f}%  PC2={ev[1]*100:.1f}%  Total={sum(ev)*100:.1f}%")

    # Scatter: PCA clusters
    fig, ax = plt.subplots(figsize=(12, 8))
    for i in range(OPTIMAL_K):
        mask = clusters == i
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=CLUSTER_HEX[i], label=f"Cluster {i}",
            alpha=0.45, s=18, edgecolors="none",
        )
    centroids_2d = pca.transform(kmeans.cluster_centers_)
    ax.scatter(
        centroids_2d[:, 0], centroids_2d[:, 1],
        c="black", marker="X", s=220, edgecolors="white", lw=2,
        label="Centroids", zorder=5,
    )
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% variance)", fontsize=12)
    ax.set_title("Candidate Clusters — PCA 2D Projection",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=11, markerscale=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_fig("pca_clusters.png")

    # Cluster size bar
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["cluster"].value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values,
                  color=CLUSTER_HEX, edgecolor="white", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 15,
            f"{val:,}", ha="center", fontweight="bold", fontsize=12,
        )
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Number of Candidates", fontsize=12)
    ax.set_title("Candidates per Cluster", fontsize=16, fontweight="bold")
    ax.set_xticks(range(OPTIMAL_K))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_fig("cluster_distribution.png")

    # PCA explained variance (all components)
    pca_full = PCA().fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = len(pca_full.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(1, n_comp + 1), pca_full.explained_variance_ratio_,
           color="#6C63FF", alpha=0.7, edgecolor="white", label="Individual")
    ax.plot(range(1, n_comp + 1), cumvar, "o-", color="#FF6584",
            lw=2.5, ms=8, label="Cumulative")
    ax.set_xlabel("Principal Component", fontsize=12)
    ax.set_ylabel("Explained Variance Ratio", fontsize=12)
    ax.set_title("PCA — Explained Variance per Component",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.set_xticks(range(1, n_comp + 1))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_fig("pca_variance.png")

    return clusters


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    _banner("🚀 INTELLIGENT RESUME SCREENING & CANDIDATE SCORING SYSTEM")
    print("   Complete ML Training Pipeline")
    print("   CSC-350 Artificial Intelligence — Spring 2026")

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ── 1. Data ──────────────────────────────────────────────────────────────
    df = load_data()

    # ── 2. Feature engineering ───────────────────────────────────────────────
    df = engineer_suitability_score(df)

    # ── 3. EDA ───────────────────────────────────────────────────────────────
    perform_eda(df)

    # ── 4–5. Supervised learning ─────────────────────────────────────────────
    _banner("PREPARING TRAIN / TEST SPLIT")

    X = df[FEATURE_COLUMNS].values
    y_score = df["suitability_score"].values
    y_hired = df["hired"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "feature_scaler.pkl"))

    (X_train, X_test,
     ys_train, ys_test,
     yh_train, yh_test) = train_test_split(
        X_scaled, y_score, y_hired,
        test_size=0.2, random_state=42, stratify=y_hired,
    )
    _info(f"Train {X_train.shape[0]:,} samples  |  Test {X_test.shape[0]:,} samples")

    reg_results = train_regression_models(X_train, X_test, ys_train, ys_test)
    cls_results = train_classification_models(X_train, X_test, yh_train, yh_test)

    # ── 6. Unsupervised ──────────────────────────────────────────────────────
    perform_clustering(X_scaled, df)

    # ── 7. Save results ──────────────────────────────────────────────────────
    _banner("SAVING RESULTS")

    payload = {
        "regression": reg_results,
        "classification": {
            name: {k: v for k, v in m.items() if k != "Confusion Matrix"}
            for name, m in cls_results.items()
        },
        "classification_confusion_matrices": {
            name: m["Confusion Matrix"]
            for name, m in cls_results.items()
        },
        "feature_columns": FEATURE_COLUMNS,
        "score_weights": SCORE_WEIGHTS,
        "dataset_shape": list(df.shape),
    }
    with open(os.path.join(MODELS_DIR, "results.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    enriched_path = os.path.join(DATA_DIR, "candidates_enriched.csv")
    df.to_csv(enriched_path, index=False)

    _ok(f"Models    → {MODELS_DIR}/")
    _ok(f"Plots     → {PLOTS_DIR}/")
    _ok(f"Results   → {MODELS_DIR}/results.json")
    _ok(f"Dataset   → {enriched_path}")

    _banner("✅ ALL TRAINING COMPLETE — run: streamlit run app.py")


if __name__ == "__main__":
    main()
