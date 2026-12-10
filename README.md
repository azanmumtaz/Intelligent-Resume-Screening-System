# 🎯 Intelligent Resume Screening & Candidate Scoring System

**CSC-350 Artificial Intelligence — Spring 2026**
**By: Azan Mumtaz**

An AI-powered system that automates resume screening using Machine Learning. It predicts candidate suitability scores, classifies hiring decisions, and clusters candidates into skill-based groups — all accessible through an interactive Streamlit dashboard.

---

## 📋 Table of Contents

1. [Features](#-features)
2. [Tech Stack](#-tech-stack)
3. [Project Structure](#-project-structure)
4. [Setup & Installation](#-setup--installation)
5. [Usage](#-usage)
6. [ML Pipeline](#-ml-pipeline)
7. [Dataset](#-dataset)
8. [Models & Results](#-models--results)

---

## ✨ Features

- **Suitability Score Prediction** — Regression models predict a 0–100 score
- **Hiring Decision** — Classification models determine Selected/Rejected
- **Candidate Clustering** — K-Means groups candidates by skill profile
- **Interactive Dashboard** — Streamlit UI for real-time candidate evaluation
- **Comprehensive EDA** — Correlation heatmaps, distributions, box plots

---

## 🛠 Tech Stack

| Component        | Technology            |
|------------------|-----------------------|
| Language         | Python 3.10+          |
| Data Processing  | Pandas, NumPy         |
| Machine Learning | Scikit-learn          |
| Visualization    | Matplotlib, Seaborn, Plotly |
| Dashboard        | Streamlit             |
| Model Storage    | Joblib                |

---

## 📁 Project Structure

```
Project_Idea/
├── data/
│   ├── generate_dataset.py        # Synthetic dataset generator
│   ├── candidates.csv             # Raw dataset
│   └── candidates_enriched.csv    # Dataset with scores & clusters
├── models/
│   ├── *.pkl                      # Saved model files
│   ├── results.json               # All metrics & results
│   └── cluster_profiles.csv       # Cluster statistics
├── plots/
│   └── *.png                      # All generated visualizations
├── app.py                         # Streamlit dashboard
├── train.py                       # ML training pipeline
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🚀 Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset (or use Kaggle data)
```bash
python data/generate_dataset.py
```

> **Using Kaggle Data:** Download the "Resume Screening Dataset (200K Candidates)" from Kaggle, rename it to `candidates.csv`, and place it in the `data/` folder.

### 3. Train All Models
```bash
python train.py
```

### 4. Launch Dashboard
```bash
streamlit run app.py
```

---

## 📊 ML Pipeline

### Stage 1: Data Preprocessing
- Missing value handling (median imputation)
- Feature scaling (StandardScaler)
- Feature engineering (suitability score from weighted formula)

### Stage 2: Regression (Predict Suitability Score)
| Model | Description |
|-------|-------------|
| Simple Linear Regression | Single feature (CGPA) baseline |
| Multiple Linear Regression | All 7 features |
| Polynomial Regression (Degree 2) | Captures non-linear patterns |
| KNN Regressor (K=5) | Distance-weighted nearest neighbors |

**Metrics:** RMSE, MAE, R² Score

### Stage 3: Classification (Selected/Rejected)
| Model | Description |
|-------|-------------|
| Linear Discriminant Analysis (LDA) | Linear decision boundary |
| KNN Classifier (K=5) | Majority-vote classification |

**Metrics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix

### Stage 4: Unsupervised Learning
| Technique | Purpose |
|-----------|---------|
| K-Means (K=4) | Candidate segmentation into skill groups |
| PCA (2 components) | Dimensionality reduction & visualization |

---

## 📦 Dataset

The dataset contains structured candidate profiles with these features:

| Feature | Description | Range |
|---------|-------------|-------|
| `experience_years` | Professional work experience | 0–15 years |
| `cgpa` | Academic performance | 2.0–4.0 |
| `internships` | Number of internships | 0–5 |
| `projects` | Completed projects | 0–10 |
| `certifications` | Professional certifications | 0–6 |
| `skills_score` | Technical test score | 0–100 |
| `soft_skills_score` | Communication rating | 0–100 |
| `hired` | Hiring outcome (target) | 0 or 1 |

**Engineered Feature:**
- `suitability_score` — Weighted combination of all features (0–100)

---

## 📈 Models & Results

After running `python train.py`, all metrics are saved to `models/results.json` and visualizations to the `plots/` directory.

The Streamlit dashboard at `streamlit run app.py` provides:
1. 🏠 **Dashboard** — Overview with key metrics
2. 🔮 **Predict** — Input candidate details for instant evaluation
3. 📈 **Performance** — Side-by-side model comparison
4. 🔬 **Explore** — Interactive data visualizations
5. 👥 **Clusters** — K-Means segmentation insights
