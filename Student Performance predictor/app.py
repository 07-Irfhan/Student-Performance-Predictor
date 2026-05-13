"""
=============================================================
  Student Performance Predictor — Streamlit Web App
=============================================================
Ensure you have run  train_model.py  first to generate the
model artifacts in the  models/  folder.

Usage:
    streamlit run app.py
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────
#  CUSTOM CSS — clean academic theme
# ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;600;700&family=IBM+Plex+Mono&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

.hero {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 80% 20%, rgba(229,57,53,0.15) 0%, transparent 60%);
}
.hero h1 { font-size: 2.4rem; font-weight: 700; margin: 0; letter-spacing: -1px; }
.hero p  { font-size: 1rem; opacity: 0.75; margin: 0.4rem 0 0; }

.card {
    background: #f8f9fb;
    border: 1px solid #e3e6eb;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.card h3 { margin: 0 0 0.8rem; font-size: 1rem; font-weight: 600; color: #444; text-transform: uppercase; letter-spacing: 0.05em; }

.grade-badge {
    font-size: 3.5rem; font-weight: 700;
    text-align: center; padding: 1.2rem;
    border-radius: 12px;
    font-family: 'IBM Plex Mono', monospace;
}
.pass-badge  { background: #e8f5e9; color: #2e7d32; border: 2px solid #81c784; }
.fail-badge  { background: #ffebee; color: #c62828; border: 2px solid #ef9a9a; }

.metric-row { display: flex; gap: 1rem; margin-bottom: 1rem; }
.metric-box {
    flex: 1; padding: 1rem;
    border-radius: 10px; text-align: center;
    background: white; border: 1px solid #e0e0e0;
}
.metric-box .val { font-size: 1.7rem; font-weight: 700; color: #0f3460; font-family: 'IBM Plex Mono', monospace; }
.metric-box .lbl { font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 0.08em; }

.tip-box {
    padding: 0.9rem 1.1rem; border-radius: 8px;
    margin-bottom: 0.5rem; font-size: 0.9rem;
    display: flex; align-items: flex-start; gap: 0.6rem;
}
.tip-warn { background: #fff8e1; border-left: 4px solid #f9a825; color: #5d4037; }
.tip-good { background: #e8f5e9; border-left: 4px solid #43a047; color: #1b5e20; }
.tip-info { background: #e3f2fd; border-left: 4px solid #1e88e5; color: #0d47a1; }

.section-header {
    font-size: 1.15rem; font-weight: 700; color: #1a1a2e;
    border-bottom: 3px solid #0f3460;
    padding-bottom: 0.4rem; margin: 1.5rem 0 1rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────
#  LOAD ARTIFACTS
# ─────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    """Load all saved models and helpers."""
    with open('models/best_regressor.pkl', 'rb') as f:
        reg = pickle.load(f)
    with open('models/classifier.pkl', 'rb') as f:
        clf = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/features.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('models/feature_importances.pkl', 'rb') as f:
        importances = pickle.load(f)
    return reg, clf, scaler, features, importances

# Check models exist before loading
if not os.path.exists('models/best_regressor.pkl'):
    st.error("⚠️  Model files not found. Please run `python train_model.py` first!")
    st.stop()

reg_model, clf_model, scaler, FEATURES, importances = load_artifacts()

# ─────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────
def encode_inputs(raw: dict) -> pd.DataFrame:
    """Convert raw user inputs into a scaled feature DataFrame."""
    row = {feat: 0 for feat in FEATURES}   # Start with zeros for all features

    # Direct numeric features
    row['age']        = raw['age']
    row['studytime']  = raw['studytime']
    row['absences']   = raw['absences']
    row['failures']   = raw['failures']
    row['G1']         = raw['G1']
    row['G2']         = raw['G2']
    row['Medu']       = raw['Medu']
    row['Fedu']       = raw['Fedu']
    row['famrel']     = raw['famrel']
    row['freetime']   = raw['freetime']
    row['goout']      = raw['goout']
    row['health']     = raw['health']
    row['Dalc']       = raw['Dalc']
    row['Walc']       = raw['Walc']
    row['traveltime'] = raw['traveltime']

    # Binary yes/no
    row['higher']     = 1 if raw['higher']   == 'Yes' else 0
    row['internet']   = 1 if raw['internet'] == 'Yes' else 0
    row['famsup']     = 1 if raw['famsup']   == 'Yes' else 0
    row['paid']       = 1 if raw['paid']     == 'Yes' else 0
    row['activities'] = 1 if raw['activities'] == 'Yes' else 0
    row['schoolsup']  = 1 if raw['schoolsup'] == 'Yes' else 0
    row['nursery']    = 1 if raw['nursery']  == 'Yes' else 0
    row['romantic']   = 1 if raw['romantic'] == 'Yes' else 0

    # Encoded categoricals (simple fixed mapping matching LabelEncoder order)
    row['sex']        = 0 if raw['sex'] == 'Female' else 1   # F=0, M=1
    row['school']     = 0 if raw['school'] == 'GP' else 1    # GP=0, MS=1
    row['address']    = 1 if raw['address'] == 'Urban' else 0  # R=0, U=1
    row['famsize']    = 0 if raw['famsize'] == 'GT3 (> 3)' else 1
    row['Pstatus']    = 1 if raw['Pstatus'] == 'Together' else 0
    # Mjob: at_home=0, health=1, other=2, services=3, teacher=4
    mjob_map = {'at_home': 0, 'health': 1, 'other': 2, 'services': 3, 'teacher': 4}
    row['Mjob'] = mjob_map.get(raw['Mjob'], 2)
    fjob_map = {'at_home': 0, 'health': 1, 'other': 2, 'services': 3, 'teacher': 4}
    row['Fjob'] = fjob_map.get(raw['Fjob'], 2)
    reason_map = {'course': 0, 'home': 1, 'other': 2, 'reputation': 3}
    row['reason'] = reason_map.get(raw['reason'], 2)
    guardian_map = {'father': 0, 'mother': 1, 'other': 2}
    row['guardian'] = guardian_map.get(raw['guardian'], 1)

    df_row = pd.DataFrame([row])[FEATURES]
    df_scaled = pd.DataFrame(scaler.transform(df_row), columns=FEATURES)
    return df_scaled


def generate_suggestions(raw: dict, grade: float, result: str) -> list:
    """Return a list of (type, emoji, message) performance suggestions."""
    tips = []

    if raw['studytime'] <= 2:
        tips.append(('warn', '📚', 'Your study time is low (≤ 2 hrs/week). '
                     'Even increasing to 5–10 hrs/week can raise your grade by 1–2 points.'))
    elif raw['studytime'] >= 3:
        tips.append(('good', '✅', 'Great study habits! Maintaining 5+ hrs/week is one of '
                     'the top drivers of academic success.'))

    if raw['absences'] >= 10:
        tips.append(('warn', '⚠️', f"You have {raw['absences']} absences. "
                     'High absenteeism strongly correlates with lower grades. Try to attend regularly.'))
    elif raw['absences'] <= 3:
        tips.append(('good', '🙌', 'Excellent attendance! Low absenteeism is a key predictor of success.'))

    if raw['failures'] >= 1:
        tips.append(('warn', '🔄', f"You have {raw['failures']} past failure(s). "
                     'Consider seeking extra tutoring or school support (schoolsup).'))

    if raw['G1'] < 10 or raw['G2'] < 10:
        tips.append(('warn', '📉', 'Your mid-term grades (G1/G2) are below passing. '
                     'Focus intensively on core subjects before finals.'))

    if raw['higher'] == 'No':
        tips.append(('info', '🎯', 'Students who aspire to higher education tend to perform better. '
                     'Setting long-term academic goals can boost motivation.'))

    if raw['internet'] == 'No':
        tips.append(('info', '🌐', 'Access to the internet supports self-study. '
                     'Public libraries or school resources can help bridge this gap.'))

    if raw['Walc'] >= 4:
        tips.append(('warn', '🍺', 'High weekend alcohol consumption is linked to lower academic performance. '
                     'Moderation can positively impact focus and memory.'))

    if raw['health'] <= 2:
        tips.append(('info', '❤️', 'Your reported health is low. Physical and mental wellbeing '
                     'directly affect academic performance. Prioritise sleep and exercise.'))

    if grade >= 16:
        tips.append(('good', '🌟', 'Outstanding predicted grade! Keep up the excellent work.'))
    elif grade >= 13:
        tips.append(('good', '👍', 'Solid performance predicted. A little more effort can push you to excellence.'))

    if not tips:
        tips.append(('info', '📋', 'Your profile looks balanced. Maintain consistency and seek feedback from teachers.'))

    return tips


def grade_bar(grade: float):
    """Render a styled grade bar using matplotlib."""
    fig, ax = plt.subplots(figsize=(6, 0.7))
    fig.patch.set_facecolor('none')
    ax.set_facecolor('none')
    # Background bar
    ax.barh(0, 20, color='#e0e0e0', height=0.55)
    # Grade bar
    color = '#43a047' if grade >= 10 else '#e53935'
    ax.barh(0, grade, color=color, height=0.55)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.5, 0.5)
    ax.axis('off')
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout(pad=0)
    return fig

# ─────────────────────────────────────────────────
#  SIDEBAR — INPUT FORM
# ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Profile")
    st.markdown("---")

    st.markdown("**📊 Academic Record**")
    G1 = st.slider("Period 1 Grade (G1)", 0, 20, 10)
    G2 = st.slider("Period 2 Grade (G2)", 0, 20, 10)
    studytime = st.selectbox("Weekly Study Time",
                             options=[1, 2, 3, 4],
                             format_func=lambda x: {1: '< 2 hrs', 2: '2–5 hrs',
                                                     3: '5–10 hrs', 4: '> 10 hrs'}[x],
                             index=1)
    failures = st.number_input("Past Class Failures", 0, 4, 0)
    absences = st.number_input("Number of Absences", 0, 93, 4)

    st.markdown("---")
    st.markdown("**👤 Personal Info**")
    sex     = st.selectbox("Gender", ['Female', 'Male'])
    age     = st.slider("Age", 15, 22, 17)
    address = st.selectbox("Home Address", ['Urban', 'Rural'])
    higher  = st.selectbox("Wants Higher Education?", ['Yes', 'No'])
    internet= st.selectbox("Internet at Home?", ['Yes', 'No'])
    romantic= st.selectbox("In a Romantic Relationship?", ['No', 'Yes'])

    st.markdown("---")
    st.markdown("**👨‍👩‍👧 Family Background**")
    Medu    = st.slider("Mother's Education (0–4)", 0, 4, 2)
    Fedu    = st.slider("Father's Education (0–4)", 0, 4, 2)
    Mjob    = st.selectbox("Mother's Job",
                           ['at_home', 'health', 'other', 'services', 'teacher'])
    Fjob    = st.selectbox("Father's Job",
                           ['at_home', 'health', 'other', 'services', 'teacher'])
    famrel  = st.slider("Family Relationship Quality (1–5)", 1, 5, 4)
    famsup  = st.selectbox("Family Educational Support?", ['Yes', 'No'])
    Pstatus = st.selectbox("Parents' Cohabitation", ['Together', 'Apart'])
    famsize = st.selectbox("Family Size", ['GT3 (> 3)', 'LE3 (≤ 3)'])
    guardian= st.selectbox("Guardian", ['mother', 'father', 'other'])

    st.markdown("---")
    st.markdown("**🏫 School & Lifestyle**")
    school     = st.selectbox("School", ['GP', 'MS'])
    reason     = st.selectbox("Reason for Choosing School",
                              ['course', 'home', 'reputation', 'other'])
    traveltime = st.selectbox("Travel Time to School",
                              options=[1, 2, 3, 4],
                              format_func=lambda x: {1: '< 15 min', 2: '15–30 min',
                                                      3: '30–60 min', 4: '> 1 hr'}[x])
    schoolsup  = st.selectbox("Extra Educational Support?", ['No', 'Yes'])
    paid       = st.selectbox("Extra Paid Classes?", ['No', 'Yes'])
    activities = st.selectbox("Extra-Curricular Activities?", ['No', 'Yes'])
    nursery    = st.selectbox("Attended Nursery School?", ['Yes', 'No'])
    freetime   = st.slider("Free Time After School (1–5)", 1, 5, 3)
    goout      = st.slider("Going Out with Friends (1–5)", 1, 5, 3)
    Dalc       = st.slider("Workday Alcohol Consumption (1–5)", 1, 5, 1)
    Walc       = st.slider("Weekend Alcohol Consumption (1–5)", 1, 5, 2)
    health     = st.slider("Current Health Status (1–5)", 1, 5, 3)

    predict_btn = st.button("🔮 Predict My Grade", use_container_width=True, type='primary')

# ─────────────────────────────────────────────────
#  MAIN PANEL
# ─────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🎓 Student Performance Predictor</h1>
  <p>Powered by Random Forest · UCI Student Dataset · 82.8% Accuracy (R²)</p>
</div>
""", unsafe_allow_html=True)

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["📈 Prediction", "📊 Insights", "ℹ️ About"])

# ══════════════════════════════════════════════════
#  TAB 1 — PREDICTION
# ══════════════════════════════════════════════════
with tab1:
    raw_inputs = dict(
        G1=G1, G2=G2, studytime=studytime, failures=failures, absences=absences,
        sex=sex, age=age, address=address, higher=higher, internet=internet,
        romantic=romantic, Medu=Medu, Fedu=Fedu, Mjob=Mjob, Fjob=Fjob,
        famrel=famrel, famsup=famsup, Pstatus=Pstatus, famsize=famsize,
        guardian=guardian, school=school, reason=reason, traveltime=traveltime,
        schoolsup=schoolsup, paid=paid, activities=activities, nursery=nursery,
        freetime=freetime, goout=goout, Dalc=Dalc, Walc=Walc, health=health,
    )

    # Auto-predict on first load; re-predict on button click
    X_input = encode_inputs(raw_inputs)
    pred_grade = float(reg_model.predict(X_input)[0])
    pred_grade = max(0.0, min(20.0, pred_grade))   # clamp to valid range
    pred_class = int(clf_model.predict(X_input)[0])
    result_label = "PASS ✅" if pred_class == 1 else "FAIL ❌"
    badge_class  = "pass-badge" if pred_class == 1 else "fail-badge"

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-header">Predicted Final Grade (G3)</div>',
                    unsafe_allow_html=True)

        st.markdown(f"""
        <div class="grade-badge {badge_class}">
            {pred_grade:.1f} / 20
        </div>
        """, unsafe_allow_html=True)

        # Grade bar
        fig_bar = grade_bar(pred_grade)
        st.pyplot(fig_bar, use_container_width=True)
        plt.close()

        # Pass/Fail + confidence
        pass_prob = clf_model.predict_proba(X_input)[0][1] * 100
        fail_prob = 100 - pass_prob

        st.markdown('<div class="metric-row">', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="display:flex; gap:1rem; margin-top:1rem">
          <div class="metric-box">
            <div class="val">{"Pass" if pred_class else "Fail"}</div>
            <div class="lbl">Classification</div>
          </div>
          <div class="metric-box">
            <div class="val">{pass_prob:.0f}%</div>
            <div class="lbl">Pass Probability</div>
          </div>
          <div class="metric-box">
            <div class="val">{int(round(pred_grade))}</div>
            <div class="lbl">Grade (rounded)</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Grade interpretation
        if pred_grade >= 18:   interpretation = "🌟 Excellent"
        elif pred_grade >= 15: interpretation = "👍 Good"
        elif pred_grade >= 12: interpretation = "😊 Satisfactory"
        elif pred_grade >= 10: interpretation = "⚠️ Sufficient"
        else:                  interpretation = "❌ Insufficient"
        st.info(f"**Performance Level:** {interpretation}")

    with col_right:
        st.markdown('<div class="section-header">Performance Suggestions</div>',
                    unsafe_allow_html=True)

        tips = generate_suggestions(raw_inputs, pred_grade, result_label)
        for tip_type, emoji, msg in tips:
            css_class = {'warn': 'tip-warn', 'good': 'tip-good', 'info': 'tip-info'}[tip_type]
            st.markdown(f"""
            <div class="tip-box {css_class}">
              <span style="font-size:1.2rem">{emoji}</span>
              <span>{msg}</span>
            </div>
            """, unsafe_allow_html=True)

    # Input summary
    st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)
    summary_df = pd.DataFrame({
        'Feature': ['G1', 'G2', 'Study Time', 'Absences', 'Failures',
                    'Higher Education?', 'Internet?', 'Family Support?'],
        'Your Value': [G1, G2,
                       {1:'<2h', 2:'2-5h', 3:'5-10h', 4:'>10h'}[studytime],
                       absences, failures, higher, internet, famsup]
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════
#  TAB 2 — INSIGHTS
# ══════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Model Performance Metrics</div>',
                unsafe_allow_html=True)

    # Hardcoded from training output (for display)
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Best Model",  "Random Forest")
    m_col2.metric("R² Score",    "0.828")
    m_col3.metric("MAE",         "1.12")
    m_col4.metric("Classifier",  "93.7% Acc.")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Top Feature Importances</div>',
                    unsafe_allow_html=True)
        top10 = importances.head(10)
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        colors = ['#0f3460' if i < 3 else '#4d7fad' for i in range(len(top10))]
        top10[::-1].plot(kind='barh', ax=ax2, color=colors[::-1])
        ax2.set_xlabel('Importance Score')
        ax2.set_title('Top 10 Feature Importances', fontweight='bold')
        ax2.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    with col_b:
        st.markdown('<div class="section-header">Saved Plots</div>',
                    unsafe_allow_html=True)
        plot_names = {
            'plots/correlation_heatmap.png': '🌡️ Correlation Heatmap',
            'plots/studytime_vs_grade.png':  '📚 Study Time vs Grade',
            'plots/model_comparison.png':    '⚖️ Model Comparison',
        }
        selected_plot = st.selectbox("Choose a plot:", list(plot_names.values()))
        plot_path = {v: k for k, v in plot_names.items()}[selected_plot]
        if os.path.exists(plot_path):
            st.image(plot_path, use_column_width=True)
        else:
            st.warning("Plot not found — run train_model.py to generate plots.")

    # Feature importance text explanation
    st.markdown('<div class="section-header">🔍 Feature Importance Explanation</div>',
                unsafe_allow_html=True)
    fi_explain = {
        'G2': 'Second period grade — the single strongest predictor of final performance.',
        'G1': 'First period grade — early performance is highly predictive.',
        'failures': 'Number of past failures — strongly negatively correlated with G3.',
        'absences': 'Class absences — more absences typically mean lower grades.',
        'studytime': 'Weekly study hours — a key controllable factor.',
        'Medu': "Mother's education level — higher education correlates with student success.",
        'Fedu': "Father's education level — similar to Medu.",
        'age': 'Older students sometimes have more failures accumulated.',
        'goout': 'Going out frequency — can inversely affect study focus.',
        'health': 'Self-reported health — poor health can reduce academic performance.',
    }
    for feat, expl in list(fi_explain.items())[:6]:
        rank = list(importances.index).index(feat) + 1 if feat in importances.index else '?'
        st.markdown(f"**#{rank} {feat}** — {expl}")

# ══════════════════════════════════════════════════
#  TAB 3 — ABOUT
# ══════════════════════════════════════════════════
with tab3:
    st.markdown("""
    ## About This Project

    ### 📌 Dataset
    - **Source:** UCI Machine Learning Repository — Student Performance Dataset
    - **Students:** 395 (Math class), 649 (Portuguese class)
    - **Features:** 32 attributes covering demographics, family, school, and lifestyle

    ### 🤖 Models Trained
    | Model | Task | Metric |
    |---|---|---|
    | Linear Regression | Grade prediction | R² = 0.755 |
    | Decision Tree Regressor | Grade prediction | R² = 0.748 |
    | **Random Forest** ⭐ | Grade prediction | **R² = 0.828** |
    | Logistic Regression | Pass/Fail | **Acc = 93.7%** |

    ### 🔧 Tech Stack
    - **Python** · pandas · scikit-learn · matplotlib · seaborn
    - **Streamlit** for the web interface
    - **pickle** for model persistence

    ### 📁 Project Structure
    ```
    ├── train_model.py    ← Run first to train & save models
    ├── app.py            ← This Streamlit app
    ├── studentmat.csv    ← Math dataset
    ├── studentpor.csv    ← Portuguese dataset
    ├── models/           ← Saved pickle files
    │   ├── best_regressor.pkl
    │   ├── classifier.pkl
    │   ├── scaler.pkl
    │   ├── features.pkl
    │   └── feature_importances.pkl
    ├── plots/            ← Training visualisations
    └── requirements.txt
    ```

    ### ▶️ How to Run
    ```bash
    # 1. Install dependencies
    pip install -r requirements.txt

    # 2. Train models (run once)
    python train_model.py

    # 3. Launch the app
    streamlit run app.py
    ```

    ### 💡 Key Insights
    - **G1 & G2** (prior grades) are the strongest predictors of G3
    - **Study time** is the most impactful *controllable* factor
    - **Past failures** and **absences** are major risk indicators
    - Random Forest outperforms simpler models on this dataset
    """)
