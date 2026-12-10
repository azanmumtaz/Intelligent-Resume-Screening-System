"""
Intelligent Resume Screening & Candidate Scoring System
========================================================
Streamlit Dashboard  —  v2.1

Pages:
    🏠  Dashboard       Key metrics & pipeline overview
    🔮  Predict         Real-time candidate evaluation
    📈  Models          Regression & classification metrics
    🔬  Explore         Interactive EDA visualizations
    👥  Clusters        K-Means + PCA insights

Usage:
    streamlit run app.py
"""

# ── Stdlib ────────────────────────────────────────────────────────────────────
import json
import os
from typing import List

# ── Third-party ───────────────────────────────────────────────────────────────
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════════════
# PATH RESOLUTION
# ═════════════════════════════════════════════════════════════════════════════

_ROOT = os.path.dirname(os.path.abspath(__file__))


def _find(name: str, subdirs: List[str] = ("", "data", "models")) -> str:
    """Return the first existing path for `name` across `subdirs`."""
    for sub in subdirs:
        p = os.path.join(_ROOT, sub, name) if sub else os.path.join(_ROOT, name)
        if os.path.exists(p):
            return p
    return os.path.join(_ROOT, name)  # fallback — will surface a clear error


MODELS_DIR = _find("models", ["", "."])
PLOTS_DIR  = _find("plots",  ["", "."])

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

FEATURES = [
    "experience_years", "cgpa", "internships", "projects",
    "certifications", "skills_score", "soft_skills_score",
]

NICE = {
    "experience_years":  "Years of Experience",
    "cgpa":              "CGPA",
    "internships":       "Internships",
    "projects":          "Projects",
    "certifications":    "Certifications",
    "skills_score":      "Technical Score",
    "soft_skills_score": "Communication",
}

CLUSTER_HEX = ["#6C63FF", "#FF6584", "#43E97B", "#FFB347"]

# FIX 1: rgba() strings defined ONCE at module level (not inside loops, not 8-digit hex)
CLUSTER_RGBA = [
    "rgba(108, 99, 255, 0.16)",
    "rgba(255, 101, 132, 0.16)",
    "rgba(67, 233, 123, 0.16)",
    "rgba(255, 179, 71, 0.16)",
]

# FIX 2: Dataframe highlight props use plain rgba() — not 8-digit hex
_HL_BEST = "background-color: rgba(67, 233, 123, 0.15); color: #43E97B"

# ═════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — Glassmorphism dark theme
# ═════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Mono:wght@400;700&display=swap');

/* ── Reset & base ── */
html, body, .stApp {
    font-family: 'DM Sans', sans-serif;
    background: #0a0a14 !important;
    color: #e0e0f0 !important;
}
.stApp { background: radial-gradient(ellipse at 20% 10%, #1a1040 0%, #0a0a14 60%) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a14; }
::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.33); border-radius: 3px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(15, 12, 35, 0.95) !important;
    border-right: 1px solid rgba(108, 99, 255, 0.2) !important;
}
[data-testid="stSidebar"] * { color: #c0b8f0 !important; }
[data-testid="stSidebarContent"] { padding: 1.5rem 1rem; }

/* ── Radio buttons (nav) ── */
.stRadio [role="radiogroup"] { gap: 4px; display: flex; flex-direction: column; }
.stRadio label {
    padding: .55rem 1rem !important;
    border-radius: 10px !important;
    cursor: pointer;
    font-size: .92rem !important;
    transition: background .2s;
}
.stRadio label:hover { background: rgba(108,99,255,.2) !important; }
.stRadio [aria-checked="true"] > div {
    background: rgba(108,99,255,.35) !important;
    border-left: 3px solid #6C63FF !important;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1e1646 0%, #2d1b69 50%, #1a1246 100%);
    border: 1px solid rgba(108,99,255,.35);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute;
    top: -40px; right: -40px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(108,99,255,.25) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: "";
    position: absolute;
    bottom: -30px; left: 30%;
    width: 160px; height: 160px;
    background: radial-gradient(circle, rgba(255,101,132,.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    font-size: 1.9rem;
    font-weight: 700;
    color: #fff;
    margin: 0 0 .35rem;
    letter-spacing: -.3px;
    position: relative;
}
.hero p {
    font-size: .95rem;
    color: rgba(200,190,255,.8);
    margin: 0;
    position: relative;
}

/* ── Glass KPI cards ── */
.kpi {
    background: rgba(255,255,255,.04);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    transition: transform .2s, border-color .2s;
}
.kpi:hover { transform: translateY(-4px); border-color: rgba(108,99,255,.5); }
.kpi .val {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #a78fff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: .4rem 0 .2rem;
    display: block;
}
.kpi .lbl {
    font-size: .72rem;
    color: rgba(200,190,255,.55);
    text-transform: uppercase;
    letter-spacing: 1.4px;
    font-weight: 600;
}
.kpi .icon { font-size: 1.4rem; }

/* ── Score box ── */
.score-box {
    border-radius: 20px;
    padding: 2rem 1.5rem;
    text-align: center;
    margin: .75rem 0;
    backdrop-filter: blur(8px);
}
.score-high { background: rgba(67,233,123,.08);  border: 1.5px solid #43E97B; }
.score-mid  { background: rgba(255,179,71,.08);   border: 1.5px solid #FFB347; }
.score-low  { background: rgba(255,101,132,.08);  border: 1.5px solid #FF6584; }
.score-num  { font-family: 'Space Mono', monospace; font-size: 3.5rem; font-weight: 700; margin: 0; }
.score-sub  { font-size: .8rem; color: rgba(200,190,255,.55); margin: 0; text-transform: uppercase; letter-spacing: 1px; }

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: .6rem 1.8rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: .5px;
}
.badge-yes {
    background: linear-gradient(135deg, #43E97B, #38F9D7);
    color: #0a2015;
    box-shadow: 0 4px 20px rgba(67,233,123,.3);
}
.badge-no {
    background: linear-gradient(135deg, #FF6584, #FF4C70);
    color: #fff;
    box-shadow: 0 4px 20px rgba(255,101,132,.3);
}

/* ── Pipeline rows ── */
.pip-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: .8rem 1.2rem;
    border-radius: 12px;
    margin: .4rem 0;
    background: rgba(255,255,255,.03);
    border: 1px solid rgba(255,255,255,.06);
    transition: background .2s;
}
.pip-row:hover { background: rgba(108,99,255,.1); }
.pip-icon  { font-size: 1.3rem; width: 2rem; text-align: center; }
.pip-stage { font-weight: 600; color: #c0b8f0; min-width: 130px; font-size: .9rem; }
.pip-tech  { color: rgba(160,155,200,.8); font-size: .88rem; flex: 1; }
.pip-badge {
    padding: .25rem .8rem;
    border-radius: 20px;
    font-size: .75rem;
    font-weight: 600;
    background: rgba(108,99,255,.2);
    color: #a078ff;
    white-space: nowrap;
}

/* ── Divider ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(108,99,255,.4), transparent);
    border: none;
    margin: 1.8rem 0;
}

/* ── Section headings ── */
.sec-head {
    font-size: 1.05rem;
    font-weight: 600;
    color: #c0b8f0;
    letter-spacing: .3px;
    margin: 1.2rem 0 .8rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.sec-head::after {
    content: "";
    flex: 1;
    height: 1px;
    background: rgba(108,99,255,.25);
    margin-left: .5rem;
}

/* ── Confidence pill ── */
.pill {
    display: inline-block;
    padding: .25rem .9rem;
    border-radius: 20px;
    font-size: .82rem;
    font-weight: 600;
    background: rgba(108,99,255,.2);
    color: #a078ff;
}

/* ── Streamlit overrides ── */
.stButton button {
    background: linear-gradient(135deg, #6C63FF, #9b59f7) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: .3px !important;
    padding: .65rem 1.5rem !important;
    transition: opacity .2s, transform .1s !important;
    box-shadow: 0 4px 20px rgba(108,99,255,.35) !important;
}
.stButton button:hover { opacity: .9 !important; transform: translateY(-1px) !important; }
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,.03) !important;
    border-radius: 12px !important;
    padding: .3rem !important;
    gap: .3rem !important;
    border: 1px solid rgba(255,255,255,.06) !important;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    color: rgba(200,190,255,.7) !important;
    font-weight: 500 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(108,99,255,.35) !important;
    color: #fff !important;
}
div[data-testid="stMetric"] {
    background: rgba(255,255,255,.04);
    border: 1px solid rgba(255,255,255,.08);
    border-radius: 14px;
    padding: .8rem 1rem;
}
div[data-testid="stMetric"] label {
    color: rgba(200,190,255,.6) !important;
    font-size: .8rem !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #fff !important;
    font-family: 'Space Mono', monospace !important;
}
[data-testid="stExpander"] {
    background: rgba(255,255,255,.03) !important;
    border: 1px solid rgba(255,255,255,.07) !important;
    border-radius: 14px !important;
}

/* ── Hide Streamlit branding ── */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PLOTLY DEFAULTS
# ═════════════════════════════════════════════════════════════════════════════

_PL = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.02)",
    font=dict(family="DM Sans", color="#c0b8f0"),
    margin=dict(t=40, b=40, l=40, r=40),
)

# ═════════════════════════════════════════════════════════════════════════════
# LOADERS
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_models() -> dict:
    files = {
        "mlr":          "multiple_linear_regression.pkl",
        "poly":         "polynomial_regression.pkl",
        "poly_feat":    "polynomial_features.pkl",
        "knn_reg":      "knn_regressor.pkl",
        "lda":          "lda_classifier.pkl",
        "knn_cls":      "knn_classifier.pkl",
        "kmeans":       "kmeans.pkl",
        "pca":          "pca.pkl",
        "scaler":       "feature_scaler.pkl",
        "score_scaler": "score_scaler.pkl",
    }
    return {
        k: joblib.load(os.path.join(MODELS_DIR, f))
        for k, f in files.items()
        if os.path.exists(os.path.join(MODELS_DIR, f))
    }


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    for name in ("candidates_enriched.csv", "candidates.csv"):
        for sub in ("", "data"):
            p = os.path.join(_ROOT, sub, name) if sub else os.path.join(_ROOT, name)
            if os.path.exists(p):
                return pd.read_csv(p)
    raise FileNotFoundError("No candidate CSV found. Run  python train.py  first.")


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    p = os.path.join(MODELS_DIR, "results.json")
    with open(p) as fh:
        return json.load(fh)

# ═════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

def predict(models: dict, vals: dict) -> dict:
    X  = np.array([[vals[c] for c in FEATURES]])
    Xs = models["scaler"].transform(X)
    score   = float(np.clip(models["mlr"].predict(Xs)[0], 0, 100))
    proba   = models["lda"].predict_proba(Xs)[0]
    hired   = int(models["lda"].predict(Xs)[0])
    cluster = int(models["kmeans"].predict(Xs)[0])
    return {
        "score":      round(score, 2),
        "hired":      hired,
        "confidence": round(float(max(proba)) * 100, 1),
        "cluster":    cluster,
    }

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### 🎯 &nbsp;Navigation")
    page = st.radio(
        "nav",
        ["🏠  Dashboard", "🔮  Predict", "📈  Models", "🔬  Explore", "👥  Clusters"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        '<p style="text-align:center;opacity:.45;font-size:.78rem;line-height:1.7;">'
        '<b style="color:#8878ff">AI Resume Screener</b><br>'
        'CSC-350 · Spring 2026<br>'
        'By Azan Mumtaz</p>',
        unsafe_allow_html=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═════════════════════════════════════════════════════════════════════════════

try:
    with st.spinner("Loading models & data…"):
        models  = load_models()
        df      = load_data()
        results = load_results()
except Exception as exc:
    st.error(
        f"⚠️ Could not load project data. "
        f"Run **`python train.py`** first.\n\n`{exc}`"
    )
    st.stop()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠  Dashboard":
    st.markdown(
        '<div class="hero">'
        '<h1>🎯 Intelligent Resume Screening System</h1>'
        '<p>AI-powered candidate evaluation — Regression · Classification · Clustering</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    best_r2   = max(results["regression"].values(),     key=lambda x: x["R2"])["R2"]
    best_acc  = max(results["classification"].values(), key=lambda x: x["Accuracy"])["Accuracy"]
    hire_rate = df["hired"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, lbl, val in [
        (c1, "👥", "Total Candidates", f"{len(df):,}"),
        (c2, "✅", "Selected",         f"{int(df['hired'].sum()):,}"),
        (c3, "📐", "Best R² Score",    f"{best_r2:.4f}"),
        (c4, "🎯", "Best Accuracy",    f"{best_acc * 100:.1f}%"),
    ]:
        col.markdown(
            f'<div class="kpi">'
            f'<div class="icon">{icon}</div>'
            f'<div class="val">{val}</div>'
            f'<div class="lbl">{lbl}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="sec-head">📊 Score Distribution</div>', unsafe_allow_html=True)
        fig = px.histogram(
            df, x="suitability_score", nbins=50,
            color_discrete_sequence=["#6C63FF"],
            template="plotly_dark",
        )
        fig.update_traces(marker_line_color="rgba(0,0,0,0)", opacity=0.85)
        fig.update_layout(
            xaxis_title="Suitability Score", yaxis_title="Count",
            showlegend=False, height=360, **_PL,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown('<div class="sec-head">🎯 Hiring Decision</div>', unsafe_allow_html=True)
        hc = df["hired"].value_counts().sort_index()
        fig = px.pie(
            values=hc.values,
            names=["Rejected", "Selected"],
            color_discrete_sequence=["#FF6584", "#43E97B"],
            hole=0.62,
            template="plotly_dark",
        )
        fig.update_traces(textinfo="percent+label", pull=[0, 0.04])
        fig.update_layout(
            height=360, showlegend=True,
            legend=dict(orientation="h", y=-0.1),
            # FIX 3: font properties nested inside font=dict() — flat keys are deprecated
            annotations=[dict(
                text=f"<b>{hire_rate:.0f}%</b><br>hired",
                x=0.5, y=0.5,
                font=dict(size=18, color="#43E97B", family="Space Mono"),
                showarrow=False,
            )],
            **_PL,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="sec-head">🔄 ML Pipeline Overview</div>', unsafe_allow_html=True)
    pipeline = [
        ("📐", "Regression",    "Simple LR · Multiple LR · Polynomial · KNN Regressor",   "Predict score 0–100"),
        ("🎯", "Classification","LDA · KNN Classifier",                                    "Selected / Rejected"),
        ("🔬", "Clustering",    "K-Means (K=4) + PCA (2D)",                                "Skill-group segments"),
        ("⚖️", "Preprocessing", "StandardScaler · MinMaxScaler · 80/20 split",             "Clean, normalised data"),
    ]
    for icon, stage, tech, badge in pipeline:
        st.markdown(
            f'<div class="pip-row">'
            f'<span class="pip-icon">{icon}</span>'
            f'<span class="pip-stage">{stage}</span>'
            f'<span class="pip-tech">{tech}</span>'
            f'<span class="pip-badge">{badge}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="sec-head">⚖️ Feature Weights (Score Formula)</div>',
                unsafe_allow_html=True)
    w = results.get("score_weights", {
        "experience_years": 0.20, "cgpa": 0.15, "internships": 0.10,
        "projects": 0.15, "certifications": 0.10,
        "skills_score": 0.20, "soft_skills_score": 0.10,
    })
    feat_labels = [NICE.get(k, k) for k in w]
    feat_vals   = list(w.values())
    fig = px.bar(
        x=feat_vals, y=feat_labels,
        orientation="h",
        color=feat_vals,
        color_continuous_scale=["#3b1f8c", "#6C63FF", "#a78fff"],
        template="plotly_dark",
    )
    fig.update_traces(marker_line_color="rgba(0,0,0,0)")
    fig.update_layout(
        xaxis_title="Weight", yaxis_title="",
        showlegend=False, coloraxis_showscale=False,
        height=320, **_PL,
    )
    st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🔮  Predict":
    st.markdown(
        '<div class="hero">'
        '<h1>🔮 Candidate Evaluation</h1>'
        '<p>Enter candidate details below for an instant AI-powered assessment</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="sec-head">📝 Candidate Profile</div>', unsafe_allow_html=True)
        experience     = st.slider("Years of Experience",  0.0, 15.0, 3.0,  0.5)
        cgpa           = st.slider("CGPA  (out of 4.0)",   2.0,  4.0, 3.0,  0.05)
        internships    = st.slider("Internships",          0,    5,   1)
        projects       = st.slider("Projects Completed",   0,   10,   3)
        certifications = st.slider("Certifications",       0,    6,   2)
        skills         = st.slider("Technical Test Score", 0.0,100.0,60.0,  0.5)
        soft           = st.slider("Communication Rating", 0.0,100.0,55.0,  0.5)
        go_btn = st.button("🚀  Evaluate Candidate", use_container_width=True, type="primary")

    with right:
        if go_btn:
            vals = dict(
                experience_years=experience, cgpa=cgpa,
                internships=internships,     projects=projects,
                certifications=certifications,
                skills_score=skills,         soft_skills_score=soft,
            )
            r  = predict(models, vals)
            sc = r["score"]

            if sc >= 65:
                tier, clr, css = "High",   "#43E97B", "score-high"
            elif sc >= 40:
                tier, clr, css = "Medium", "#FFB347", "score-mid"
            else:
                tier, clr, css = "Low",    "#FF6584", "score-low"

            st.markdown('<div class="sec-head">📊 Evaluation Results</div>',
                        unsafe_allow_html=True)
            st.markdown(
                f'<div class="score-box {css}">'
                f'<p class="score-sub">Suitability Score</p>'
                f'<p class="score-num" style="color:{clr}">{sc:.1f}</p>'
                f'<p class="score-sub">/ 100 &nbsp;·&nbsp; {tier} Match</p>'
                f'</div>',
                unsafe_allow_html=True,
            )

            d1, d2 = st.columns(2)
            with d1:
                badge_cls  = "badge-yes" if r["hired"] else "badge-no"
                badge_text = "✅  SELECTED" if r["hired"] else "❌  REJECTED"
                st.markdown(
                    f'<div style="text-align:center;margin-top:.8rem">'
                    f'<span class="badge {badge_cls}">{badge_text}</span><br>'
                    f'<span class="pill" style="margin-top:.5rem;display:inline-block">'
                    f'Confidence: {r["confidence"]}%</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with d2:
                ci = r["cluster"]
                st.markdown(
                    f'<div style="text-align:center;margin-top:.8rem">'
                    f'<span class="badge" style="background:{CLUSTER_HEX[ci]};color:#fff">'
                    f'👥  Cluster {ci}</span><br>'
                    f'<span class="pill" style="margin-top:.5rem;display:inline-block">'
                    f'Skill Group</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown('<div class="sec-head" style="margin-top:1.2rem">🕸️ Profile Radar</div>',
                        unsafe_allow_html=True)
            maxes  = [15, 4, 5, 10, 6, 100, 100]
            norm   = [v / m for v, m in zip(
                [experience, cgpa, internships, projects, certifications, skills, soft],
                maxes,
            )]
            labels = list(NICE.values())
            fig = go.Figure(go.Scatterpolar(
                r=norm + [norm[0]],
                theta=labels + [labels[0]],
                fill="toself",
                fillcolor="rgba(108, 99, 255, 0.18)",   # rgba — NOT 8-digit hex
                line=dict(color="#6C63FF", width=2.5),
                marker=dict(size=6, color="#6C63FF"),
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True, range=[0, 1], showticklabels=False,
                        gridcolor="rgba(255, 255, 255, 0.08)",
                    ),
                    angularaxis=dict(tickfont=dict(size=11, color="#c0b8f0")),
                    bgcolor="rgba(0,0,0,0)",
                ),
                showlegend=False, height=380, **_PL,
            )
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.markdown(
                '<div style="text-align:center;padding:5rem 2rem;opacity:.35;">'
                '<div style="font-size:3rem">🔮</div>'
                '<h3 style="font-weight:500;margin:.8rem 0 .4rem">Awaiting Input</h3>'
                '<p style="font-size:.9rem">Fill in the profile, then click <b>Evaluate</b></p>'
                '</div>',
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📈  Models":
    st.markdown(
        '<div class="hero">'
        '<h1>📈 Model Performance</h1>'
        '<p>Side-by-side comparison of regression and classification metrics</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    PAL = ["#6C63FF", "#FF6584", "#43E97B", "#FFB347"]
    tab_reg, tab_cls = st.tabs(["📐  Regression", "🎯  Classification"])

    with tab_reg:
        st.markdown('<div class="sec-head">Predicting Suitability Score (0–100)</div>',
                    unsafe_allow_html=True)
        reg    = results["regression"]
        reg_df = pd.DataFrame(reg).T.rename_axis("Model").round(4)

        # FIX 2: props uses plain rgba() — not 8-digit hex like #43E97B33
        st.dataframe(
            reg_df.style
                .highlight_max(axis=0, subset=["R2"],         props=_HL_BEST)
                .highlight_min(axis=0, subset=["RMSE", "MAE"], props=_HL_BEST)
                .format("{:.4f}"),
            use_container_width=True,
        )

        fig = go.Figure()
        for i, (name, m) in enumerate(reg.items()):
            fig.add_trace(go.Bar(
                name=name,
                x=["RMSE", "MAE", "R²"],
                y=[m["RMSE"], m["MAE"], m["R2"]],
                marker_color=PAL[i],
                marker_opacity=0.85,
                text=[f"{m['RMSE']:.3f}", f"{m['MAE']:.3f}", f"{m['R2']:.3f}"],
                textposition="outside",
            ))
        fig.update_layout(
            barmode="group", height=460,
            title="Regression Metrics — All Models",
            template="plotly_dark", **_PL,
        )
        st.plotly_chart(fig, use_container_width=True)

        p = os.path.join(PLOTS_DIR, "regression_comparison.png")
        if os.path.exists(p):
            st.markdown('<div class="sec-head">Actual vs Predicted</div>',
                        unsafe_allow_html=True)
            st.image(p, use_container_width=True)

    with tab_cls:
        st.markdown('<div class="sec-head">Hiring Decision: Selected / Rejected</div>',
                    unsafe_allow_html=True)
        cls    = results["classification"]
        cls_df = pd.DataFrame(cls).T.rename_axis("Model").round(4)

        st.dataframe(
            cls_df.style
                .highlight_max(axis=0, props=_HL_BEST)
                .format("{:.4f}"),
            use_container_width=True,
        )

        metrics_list = ["Accuracy", "Precision", "Recall", "F1-Score"]
        fig = go.Figure()
        for i, (name, m) in enumerate(cls.items()):
            fig.add_trace(go.Bar(
                name=name,
                x=metrics_list,
                y=[m[k] for k in metrics_list],
                marker_color=PAL[i],
                marker_opacity=0.85,
                text=[f"{m[k]:.3f}" for k in metrics_list],
                textposition="outside",
            ))
        fig.update_layout(
            barmode="group", height=460,
            yaxis=dict(range=[0, 1.15]),
            title="Classification Metrics — All Models",
            template="plotly_dark", **_PL,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="sec-head">Confusion Matrices</div>', unsafe_allow_html=True)
        cm1, cm2 = st.columns(2)
        for col, fname in zip(
            [cm1, cm2],
            ["confusion_matrix_lda.png", "confusion_matrix_knn_classifier.png"],
        ):
            p = os.path.join(PLOTS_DIR, fname)
            if os.path.exists(p):
                col.image(p, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — DATA EXPLORATION
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🔬  Explore":
    st.markdown(
        '<div class="hero">'
        '<h1>🔬 Data Exploration</h1>'
        '<p>Interactive EDA across 5,000 candidate profiles</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rows",   f"{len(df):,}")
    c2.metric("Feature Cols", f"{len(FEATURES)}")
    c3.metric("Hiring Rate",  f"{df['hired'].mean() * 100:.1f}%")

    with st.expander("📊 Statistical Summary", expanded=False):
        st.dataframe(
            df[FEATURES + ["suitability_score"]].describe().round(2),
            use_container_width=True,
        )

    p_corr = os.path.join(PLOTS_DIR, "correlation_heatmap.png")
    if os.path.exists(p_corr):
        st.markdown('<div class="sec-head">🔥 Feature Correlation Heatmap</div>',
                    unsafe_allow_html=True)
        st.image(p_corr, use_container_width=True)

    st.markdown('<div class="sec-head">🔍 Interactive Feature Explorer</div>',
                unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    x_feat = s1.selectbox("X-axis", FEATURES, index=1)
    y_feat = s2.selectbox("Y-axis", FEATURES + ["suitability_score"], index=len(FEATURES))

    sample = df.sample(min(2500, len(df)), random_state=42)
    fig = px.scatter(
        sample, x=x_feat, y=y_feat,
        color="hired",
        color_continuous_scale=["#FF6584", "#6C63FF", "#43E97B"],
        opacity=0.45,
        template="plotly_dark",
        title=f"{NICE.get(x_feat, x_feat)}  vs  {NICE.get(y_feat, y_feat)}",
    )
    fig.update_traces(marker=dict(size=5, line=dict(width=0)))
    fig.update_layout(height=480, **_PL)
    st.plotly_chart(fig, use_container_width=True)

    for img_file, heading in [
        ("feature_distributions.png", "📈 Feature Distributions"),
        ("features_by_hired.png",     "📦 Features by Hiring Decision"),
    ]:
        p = os.path.join(PLOTS_DIR, img_file)
        if os.path.exists(p):
            st.markdown(f'<div class="sec-head">{heading}</div>', unsafe_allow_html=True)
            st.image(p, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — CLUSTERS
# ═════════════════════════════════════════════════════════════════════════════

elif page == "👥  Clusters":
    st.markdown(
        '<div class="hero">'
        '<h1>👥 Candidate Clusters</h1>'
        '<p>K-Means segmentation (K=4) with PCA dimensionality reduction</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if "cluster" not in df.columns:
        st.warning("Cluster data not found. Run `python train.py` first.")
        st.stop()

    n_cl = df["cluster"].nunique()

    cols = st.columns(n_cl)
    for i, col in enumerate(cols):
        sub = df[df["cluster"] == i]
        col.markdown(
            f'<div class="kpi" style="border-left:3px solid {CLUSTER_HEX[i]}">'
            f'<div class="icon">👥</div>'
            f'<div class="val" style="font-size:1.6rem">{len(sub):,}</div>'
            f'<div class="lbl">Cluster {i}</div>'
            f'<div style="font-size:.78rem;color:rgba(180,170,230,.55);margin-top:.3rem">'
            f'Hired {sub["hired"].mean()*100:.0f}% · Score {sub["suitability_score"].mean():.1f}'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    lc, rc = st.columns([2, 1])
    with lc:
        p_pca = os.path.join(PLOTS_DIR, "pca_clusters.png")
        if os.path.exists(p_pca):
            st.markdown('<div class="sec-head">🗺️ PCA 2-D Projection</div>',
                        unsafe_allow_html=True)
            st.image(p_pca, use_container_width=True)
    with rc:
        p_elbow = os.path.join(PLOTS_DIR, "elbow_method.png")
        if os.path.exists(p_elbow):
            st.markdown('<div class="sec-head">📐 Elbow Method</div>',
                        unsafe_allow_html=True)
            st.image(p_elbow, use_container_width=True)

    prof_path = os.path.join(MODELS_DIR, "cluster_profiles.csv")
    if os.path.exists(prof_path):
        st.markdown('<div class="sec-head">📋 Cluster Profiles — Mean Values</div>',
                    unsafe_allow_html=True)
        prof = pd.read_csv(prof_path, index_col=0)
        st.dataframe(
            prof.style
                .background_gradient(cmap="Purples", axis=0)
                .format("{:.2f}"),
            use_container_width=True,
        )

    st.markdown('<div class="sec-head">🕸️ Cluster Radar Comparison</div>',
                unsafe_allow_html=True)
    fig    = go.Figure()
    labels = list(NICE.values())

    # FIX 1: CLUSTER_RGBA defined at module level — not inside this loop
    for i in range(n_cl):
        means = df[df["cluster"] == i][FEATURES].mean()
        norm  = [
            (means[c] - df[c].min()) / (df[c].max() - df[c].min() + 1e-9)
            for c in FEATURES
        ]
        fig.add_trace(go.Scatterpolar(
            r=norm + [norm[0]],
            theta=labels + [labels[0]],
            fill="toself",
            fillcolor=CLUSTER_RGBA[i],
            line=dict(color=CLUSTER_HEX[i], width=2),
            name=f"Cluster {i}",
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True, range=[0, 1], showticklabels=False,
                gridcolor="rgba(255, 255, 255, 0.08)",
            ),
            angularaxis=dict(tickfont=dict(size=11, color="#c0b8f0")),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=520,
        template="plotly_dark",
        legend=dict(orientation="h", y=-0.12),
        **_PL,
    )
    st.plotly_chart(fig, use_container_width=True)

    p_var = os.path.join(PLOTS_DIR, "pca_variance.png")
    if os.path.exists(p_var):
        st.markdown('<div class="sec-head">📉 PCA Explained Variance</div>',
                    unsafe_allow_html=True)
        st.image(p_var, use_container_width=True)