import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediCost AI | Insurance Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* Global reset */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1b2a 40%, #0a1628 100%);
    color: #e8edf5;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1c2e 0%, #0b1520 100%);
    border-right: 1px solid rgba(64, 196, 255, 0.15);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #40c4ff;
}

/* Main title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #40c4ff, #7b8cff, #e040fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 1rem;
    color: #7a8fa8;
    margin-bottom: 2rem;
    font-weight: 300;
    letter-spacing: 0.05em;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(64,196,255,0.06) 0%, rgba(123,140,255,0.06) 100%);
    border: 1px solid rgba(64, 196, 255, 0.2);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: border-color 0.3s ease;
}
.metric-card:hover {
    border-color: rgba(64, 196, 255, 0.5);
}
.metric-label {
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7a8fa8;
    margin-bottom: 0.4rem;
    font-weight: 500;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #40c4ff;
}
.metric-value.green  { color: #4cffb3; }
.metric-value.purple { color: #b88cff; }
.metric-value.orange { color: #ffaa40; }

/* Prediction result */
.prediction-box {
    background: linear-gradient(135deg, rgba(64,196,255,0.1), rgba(123,140,255,0.1));
    border: 2px solid rgba(64, 196, 255, 0.4);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin: 1.5rem 0;
    position: relative;
    overflow: hidden;
}
.prediction-box::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(64,196,255,0.05) 0%, transparent 60%);
    pointer-events: none;
}
.prediction-label {
    font-size: 0.8rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #7a8fa8;
    margin-bottom: 0.5rem;
}
.prediction-amount {
    font-family: 'Syne', sans-serif;
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #40c4ff, #7b8cff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.prediction-note {
    font-size: 0.8rem;
    color: #7a8fa8;
    margin-top: 0.5rem;
}

/* Risk badge */
.risk-badge {
    display: inline-block;
    padding: 0.35rem 1.2rem;
    border-radius: 50px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 0.8rem;
}
.risk-low    { background: rgba(76,255,179,0.15); color: #4cffb3; border: 1px solid rgba(76,255,179,0.35); }
.risk-medium { background: rgba(255,170,64,0.15);  color: #ffaa40; border: 1px solid rgba(255,170,64,0.35); }
.risk-high   { background: rgba(255,82,82,0.15);   color: #ff7070; border: 1px solid rgba(255,82,82,0.35); }

/* Section headers */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #c8d8f0;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Streamlit widget overrides */
.stSlider > div > div > div > div { background: #40c4ff !important; }
.stSelectbox > div > div { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(64,196,255,0.2) !important; border-radius: 10px !important; color: #e8edf5 !important; }
.stNumberInput > div > div > input { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(64,196,255,0.2) !important; border-radius: 10px !important; color: #e8edf5 !important; }

/* Predict button */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #40c4ff, #7b8cff);
    color: #05080f;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    letter-spacing: 0.06em;
    padding: 0.75rem 1.5rem;
    border: none;
    border-radius: 12px;
    cursor: pointer;
    transition: all 0.2s ease;
    box-shadow: 0 0 24px rgba(64,196,255,0.3);
}
div.stButton > button:hover {
    box-shadow: 0 0 40px rgba(64,196,255,0.55);
    transform: translateY(-1px);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.03);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #7a8fa8;
    border-radius: 8px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: rgba(64,196,255,0.15) !important;
    color: #40c4ff !important;
}

/* DataFrame */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* Factor chip */
.factor-chip {
    display: inline-block;
    background: rgba(64,196,255,0.1);
    border: 1px solid rgba(64,196,255,0.25);
    color: #40c4ff;
    padding: 0.25rem 0.75rem;
    border-radius: 50px;
    font-size: 0.78rem;
    margin: 0.2rem;
}

/* Divider */
hr { border-color: rgba(64,196,255,0.1) !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Artifacts ───────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('best_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_columns.pkl', 'rb') as f:
        feat_cols = pickle.load(f)
    return model, scaler, feat_cols

@st.cache_data
def load_data():
    df = pd.read_csv('Health_Insurance.csv')
    mc = pd.read_csv('model_comparison.csv')
    return df, mc

try:
    model, scaler, feat_cols = load_artifacts()
    df, model_comparison = load_data()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    st.error(f"⚠️ Could not load model files: {e}")
    st.info("Make sure `best_model.pkl`, `scaler.pkl`, `feature_columns.pkl`, `Health_Insurance.csv`, and `model_comparison.csv` are in the same directory as `app.py`.")
    st.stop()


# ─── Prediction Helper ────────────────────────────────────────────────────────
def predict_charges(age, sex, bmi, children, smoker, region):
    sex_enc    = 1 if sex == 'Male' else 0
    smoker_enc = 1 if smoker == 'Yes' else 0
    region_map = {
        'Northeast': {'region_northwest': 0, 'region_southeast': 0, 'region_southwest': 0},
        'Northwest': {'region_northwest': 1, 'region_southeast': 0, 'region_southwest': 0},
        'Southeast': {'region_northwest': 0, 'region_southeast': 1, 'region_southwest': 0},
        'Southwest': {'region_northwest': 0, 'region_southeast': 0, 'region_southwest': 1},
    }
    row = {'age': age, 'sex': sex_enc, 'bmi': bmi,
           'children': children, 'smoker': smoker_enc}
    row.update(region_map[region])
    inp = pd.DataFrame([row])[feat_cols]
    log_pred = model.predict(inp)[0]
    return np.expm1(log_pred)

def risk_category(charge):
    if charge < 8000:
        return "Low Risk", "risk-low", "✦ Low risk profile"
    elif charge < 20000:
        return "Medium Risk", "risk-medium", "✦ Moderate risk profile"
    else:
        return "High Risk", "risk-high", "✦ High risk profile"

def bmi_category(bmi):
    if bmi < 18.5: return "Underweight"
    elif bmi < 25: return "Normal"
    elif bmi < 30: return "Overweight"
    else: return "Obese"


# ─── Matplotlib dark style ────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0d1b2a',
    'axes.facecolor':   '#0f2035',
    'axes.edgecolor':   '#1e3a5a',
    'axes.labelcolor':  '#c8d8f0',
    'text.color':       '#c8d8f0',
    'xtick.color':      '#7a8fa8',
    'ytick.color':      '#7a8fa8',
    'grid.color':       '#1e3a5a',
    'grid.alpha':       0.5,
    'axes.spines.top':  False,
    'axes.spines.right':False,
})
ACCENT   = '#40c4ff'
ACCENT2  = '#7b8cff'
ACCENT3  = '#e040fb'
WARN     = '#ffaa40'
DANGER   = '#ff5252'
SUCCESS  = '#4cffb3'


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem;'>
        <div style='font-size:2.5rem'>🏥</div>
        <div style='font-family:Syne,sans-serif; font-size:1.2rem; font-weight:800;
                    background:linear-gradient(90deg,#40c4ff,#7b8cff);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            MediCost AI
        </div>
        <div style='font-size:0.7rem; color:#7a8fa8; letter-spacing:0.1em; text-transform:uppercase;'>
            Insurance Cost Predictor
        </div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    st.markdown("### 👤 Patient Profile")

    age      = st.slider("Age", 18, 64, 35, help="Age of the primary beneficiary")
    sex      = st.selectbox("Biological Sex", ["Male", "Female"])
    bmi      = st.number_input("BMI (kg/m²)", min_value=10.0, max_value=60.0, value=27.5, step=0.1,
                                help="Body Mass Index")
    children = st.slider("Dependents", 0, 5, 1, help="Number of children covered")
    smoker   = st.selectbox("Smoker", ["No", "Yes"])
    region   = st.selectbox("Region", ["Northeast", "Northwest", "Southeast", "Southwest"])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Predict My Cost")

    st.markdown("<hr>", unsafe_allow_html=True)
    # Quick stats from data
    st.markdown("### 📊 Dataset Stats")
    col_a, col_b = st.columns(2)
    col_a.metric("Records", f"{len(df):,}")
    col_b.metric("Features", "6")
    st.markdown(f"<div style='font-size:0.78rem; color:#7a8fa8;'>Avg charge: <b style='color:#40c4ff'>${df.charges.mean():,.0f}</b></div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.78rem; color:#7a8fa8;'>Smoker premium: <b style='color:#ff5252'>~3.8×</b> more</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero-title'>Medical Insurance<br>Cost Prediction</div>
<div class='hero-sub'>AI-powered premium estimation using ensemble machine learning</div>
""", unsafe_allow_html=True)

# ── Top KPI row ────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown("""<div class='metric-card'>
        <div class='metric-label'>Best Model</div>
        <div class='metric-value' style='font-size:1.1rem; color:#40c4ff;'>GB Tuned</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown("""<div class='metric-card'>
        <div class='metric-label'>Test R² Score</div>
        <div class='metric-value green'>86.5%</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown("""<div class='metric-card'>
        <div class='metric-label'>Test RMSE</div>
        <div class='metric-value purple'>0.3474</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown("""<div class='metric-card'>
        <div class='metric-label'>Overfitting</div>
        <div class='metric-value green'>None ✓</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["💰 Prediction", "📊 EDA & Insights", "🏆 Model Comparison", "📋 Data Preview"])


# ════════════════════════════════════════════════════════════════
#  TAB 1 — PREDICTION
# ════════════════════════════════════════════════════════════════
with tab1:
    col_pred, col_info = st.columns([1.1, 0.9], gap="large")

    with col_pred:
        st.markdown("<div class='section-title'>⚡ Cost Estimate</div>", unsafe_allow_html=True)

        # Always run a prediction (live update)
        charge = predict_charges(age, sex, bmi, children, smoker, region)
        risk_label, risk_cls, risk_desc = risk_category(charge)

        st.markdown(f"""
        <div class='prediction-box'>
            <div class='prediction-label'>Estimated Annual Premium</div>
            <div class='prediction-amount'>${charge:,.0f}</div>
            <div class='prediction-note'>Based on your profile • Tuned Gradient Boosting model</div>
            <br>
            <span class='risk-badge {risk_cls}'>{risk_label}</span>
        </div>
        """, unsafe_allow_html=True)

        # Monthly breakdown
        monthly = charge / 12
        st.markdown(f"""
        <div style='display:flex; gap:1rem; margin-top:1rem;'>
            <div class='metric-card' style='flex:1'>
                <div class='metric-label'>Monthly</div>
                <div class='metric-value orange' style='font-size:1.4rem;'>${monthly:,.0f}</div>
            </div>
            <div class='metric-card' style='flex:1'>
                <div class='metric-label'>Daily</div>
                <div class='metric-value purple' style='font-size:1.4rem;'>${charge/365:,.1f}</div>
            </div>
            <div class='metric-card' style='flex:1'>
                <div class='metric-label'>BMI Status</div>
                <div class='metric-value' style='font-size:1rem; color:#e8edf5;'>{bmi_category(bmi)}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Smoker impact comparison
        if smoker == "No":
            smoker_charge = predict_charges(age, sex, bmi, children, "Yes", region)
            diff = smoker_charge - charge
            st.markdown(f"""
            <div style='margin-top:1.2rem; background:rgba(255,82,82,0.06);
                        border:1px solid rgba(255,82,82,0.2); border-radius:12px; padding:1rem 1.2rem;'>
                <div style='font-size:0.7rem; letter-spacing:0.12em; text-transform:uppercase;
                            color:#7a8fa8; margin-bottom:0.3rem;'>💡 If you were a smoker</div>
                <div style='font-size:1.2rem; font-family:Syne,sans-serif; font-weight:700; color:#ff7070;'>
                    +${diff:,.0f}/year extra
                </div>
                <div style='font-size:0.75rem; color:#7a8fa8; margin-top:0.2rem;'>
                    Smoking adds ${diff/12:,.0f}/month to your premium
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_info:
        st.markdown("<div class='section-title'>📌 Key Risk Factors</div>", unsafe_allow_html=True)

        factors = []
        if smoker == "Yes":
            factors.append(("🚬 Smoker", "danger", "Largest single cost driver — up to 4× premium"))
        if bmi >= 30:
            factors.append(("⚖️ High BMI", "warn", f"BMI {bmi:.1f} classified as Obese"))
        elif bmi >= 25:
            factors.append(("⚖️ Elevated BMI", "warn", f"BMI {bmi:.1f} classified as Overweight"))
        if age >= 50:
            factors.append(("📅 Age 50+", "warn", f"Age {age} increases medical risk"))
        if children >= 3:
            factors.append(("👨‍👩‍👧 Multiple Dependents", "neutral", f"{children} dependents covered"))
        if not factors:
            factors.append(("✅ Low Risk Profile", "success", "No major risk factors detected"))

        color_map = {"danger": "#ff7070", "warn": "#ffaa40", "neutral": "#7b8cff", "success": "#4cffb3"}
        bg_map    = {"danger": "rgba(255,82,82,0.07)", "warn": "rgba(255,170,64,0.07)",
                     "neutral": "rgba(123,140,255,0.07)", "success": "rgba(76,255,179,0.07)"}

        for label, kind, desc in factors:
            c = color_map[kind]
            bg = bg_map[kind]
            st.markdown(f"""
            <div style='background:{bg}; border:1px solid {c}44; border-left:3px solid {c};
                        border-radius:10px; padding:0.75rem 1rem; margin-bottom:0.6rem;'>
                <div style='font-weight:600; color:{c}; font-size:0.9rem;'>{label}</div>
                <div style='font-size:0.78rem; color:#7a8fa8; margin-top:0.2rem;'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        # Profile summary
        st.markdown("<br><div class='section-title'>🧾 Profile Summary</div>", unsafe_allow_html=True)
        profile_items = [
            ("Age", f"{age} years"),
            ("Sex", sex),
            ("BMI", f"{bmi:.1f} ({bmi_category(bmi)})"),
            ("Children", str(children)),
            ("Smoker", smoker),
            ("Region", region),
        ]
        for k, v in profile_items:
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; padding:0.4rem 0;
                        border-bottom:1px solid rgba(64,196,255,0.07);'>
                <span style='font-size:0.82rem; color:#7a8fa8;'>{k}</span>
                <span style='font-size:0.82rem; font-weight:500; color:#c8d8f0;'>{v}</span>
            </div>
            """, unsafe_allow_html=True)

        # Percentile vs dataset
        pct = (df['charges'] < charge).mean() * 100
        st.markdown(f"""
        <div style='margin-top:1rem; background:rgba(64,196,255,0.06);
                    border:1px solid rgba(64,196,255,0.2); border-radius:12px; padding:1rem;'>
            <div style='font-size:0.7rem; color:#7a8fa8; letter-spacing:0.1em; text-transform:uppercase;'>
                Dataset Percentile
            </div>
            <div style='font-size:1.6rem; font-family:Syne,sans-serif; font-weight:700; color:#40c4ff;'>
                {pct:.0f}th
            </div>
            <div style='font-size:0.75rem; color:#7a8fa8;'>
                Your estimate is higher than {pct:.0f}% of all records
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Sensitivity: Charge vs Age ──────────────────────────────────────────────
    st.markdown("<hr><div class='section-title'>📈 How Your Charges Evolve with Age</div>", unsafe_allow_html=True)

    ages_range = list(range(18, 65))
    charges_ns = [predict_charges(a, sex, bmi, children, "No",  region) for a in ages_range]
    charges_s  = [predict_charges(a, sex, bmi, children, "Yes", region) for a in ages_range]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(ages_range, charges_ns, charges_s, alpha=0.08, color=DANGER)
    ax.plot(ages_range, charges_ns, color=SUCCESS, lw=2.5, label='Non-Smoker')
    ax.plot(ages_range, charges_s,  color=DANGER,  lw=2.5, label='Smoker')
    ax.axvline(age, color=ACCENT, lw=1.5, linestyle='--', alpha=0.8)
    ax.axhline(charge, color=ACCENT, lw=1, linestyle=':', alpha=0.5)
    ax.scatter([age], [charge], color=ACCENT, s=80, zorder=5)
    ax.set_xlabel('Age')
    ax.set_ylabel('Predicted Charges ($)')
    ax.legend(facecolor='#0f2035', edgecolor='#1e3a5a', labelcolor='#c8d8f0')
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close()


# ════════════════════════════════════════════════════════════════
#  TAB 2 — EDA
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-title'>📊 Exploratory Data Analysis</div>", unsafe_allow_html=True)

    eda1, eda2 = st.columns(2)

    with eda1:
        # Charges distribution
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df['charges'], bins=40, color=ACCENT, edgecolor='#0d1b2a', alpha=0.8)
        ax.set_title('Distribution of Insurance Charges', color='#c8d8f0', fontweight='bold')
        ax.set_xlabel('Charges ($)')
        ax.set_ylabel('Frequency')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with eda2:
        # Smoker vs Non-smoker charges
        fig, ax = plt.subplots(figsize=(6, 4))
        smoker_data = [df[df.smoker=='no']['charges'].values, df[df.smoker=='yes']['charges'].values]
        bp = ax.boxplot(smoker_data, patch_artist=True, labels=['Non-Smoker', 'Smoker'],
                        medianprops=dict(color='white', lw=2))
        bp['boxes'][0].set_facecolor(SUCCESS + '55')
        bp['boxes'][1].set_facecolor(DANGER  + '55')
        for whisker in bp['whiskers']:   whisker.set_color('#7a8fa8')
        for cap in bp['caps']:           cap.set_color('#7a8fa8')
        for flier in bp['fliers']:       flier.set_markeredgecolor('#7a8fa8')
        ax.set_title('Charges by Smoker Status', color='#c8d8f0', fontweight='bold')
        ax.set_ylabel('Charges ($)')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    eda3, eda4 = st.columns(2)

    with eda3:
        # BMI vs Charges scatter (color by smoker)
        fig, ax = plt.subplots(figsize=(6, 4))
        ns = df[df.smoker=='no']
        s  = df[df.smoker=='yes']
        ax.scatter(ns['bmi'], ns['charges'], alpha=0.4, s=18, color=SUCCESS, label='Non-Smoker')
        ax.scatter(s['bmi'],  s['charges'],  alpha=0.4, s=18, color=DANGER,  label='Smoker')
        ax.set_title('BMI vs Charges', color='#c8d8f0', fontweight='bold')
        ax.set_xlabel('BMI')
        ax.set_ylabel('Charges ($)')
        ax.legend(facecolor='#0f2035', edgecolor='#1e3a5a', labelcolor='#c8d8f0', markerscale=2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with eda4:
        # Age vs Charges scatter
        fig, ax = plt.subplots(figsize=(6, 4))
        scatter = ax.scatter(df['age'], df['charges'], c=df['bmi'], cmap='cool', alpha=0.5, s=18)
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label('BMI', color='#c8d8f0')
        cbar.ax.yaxis.set_tick_params(color='#7a8fa8')
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#7a8fa8')
        ax.set_title('Age vs Charges (color = BMI)', color='#c8d8f0', fontweight='bold')
        ax.set_xlabel('Age')
        ax.set_ylabel('Charges ($)')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    eda5, eda6 = st.columns(2)

    with eda5:
        # Average charges by region
        region_avg = df.groupby('region')['charges'].mean().sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(region_avg.index, region_avg.values, color=[ACCENT, ACCENT2, ACCENT3, WARN], edgecolor='none')
        ax.set_title('Avg Charges by Region', color='#c8d8f0', fontweight='bold')
        ax.set_xlabel('Average Charges ($)')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with eda6:
        # Correlation heatmap
        df_enc = df.copy()
        for c in ['sex', 'smoker', 'region']:
            from sklearn.preprocessing import LabelEncoder
            df_enc[c] = LabelEncoder().fit_transform(df_enc[c])
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(df_enc.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                    ax=ax, linewidths=0.5, linecolor='#0d1b2a',
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Feature Correlation Heatmap', color='#c8d8f0', fontweight='bold')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Key Insights ─────────────────────────────────────────────────────────────
    st.markdown("<div class='section-title'>💡 Key Insights</div>", unsafe_allow_html=True)
    ins1, ins2, ins3, ins4 = st.columns(4)
    insights = [
        ("🚬 Smoking Impact",  f"Smokers pay avg ${df[df.smoker=='yes'].charges.mean():,.0f} vs ${df[df.smoker=='no'].charges.mean():,.0f} for non-smokers — nearly 4× more."),
        ("📅 Age Correlation", "Charges increase ~$250/year of age. Those 50+ face significantly higher premiums."),
        ("⚖️ BMI Effect",     "Obese individuals (BMI ≥ 30) who also smoke show the highest charges — a dangerous combination."),
        ("🗺️ Region",         "Southeast has the highest average charges; Southwest the lowest. Regional diff is ~$500."),
    ]
    for col, (title, text) in zip([ins1, ins2, ins3, ins4], insights):
        col.markdown(f"""
        <div class='metric-card' style='text-align:left; height:140px;'>
            <div style='font-family:Syne,sans-serif; font-weight:700; color:#40c4ff;
                        font-size:0.85rem; margin-bottom:0.5rem;'>{title}</div>
            <div style='font-size:0.78rem; color:#a0b4c8; line-height:1.5;'>{text}</div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL COMPARISON
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-title'>🏆 Model Leaderboard</div>", unsafe_allow_html=True)

    mc = model_comparison.copy()
    mc = mc.sort_values('Test R²', ascending=False).reset_index(drop=True)
    mc.index = mc.index + 1

    # Styled table
    def color_overfit(val):
        return 'color: #ff7070; font-weight:bold' if val == 'Y' else 'color: #4cffb3; font-weight:bold'
    def color_r2(val):
        if val >= 0.86: return 'color: #4cffb3; font-weight:600'
        elif val >= 0.83: return 'color: #ffaa40'
        return 'color: #ff7070'

    styled = (mc.style
              .applymap(color_overfit, subset=['Overfitting'])
              .applymap(color_r2, subset=['Test R²'])
              .format({'Train RMSE': '{:.4f}', 'Test RMSE': '{:.4f}',
                       'Train R²': '{:.4f}', 'Test R²': '{:.4f}'})
              .set_properties(**{'background-color': 'rgba(15,32,53,0.8)',
                                 'color': '#c8d8f0', 'font-size': '13px'}))
    st.dataframe(styled, use_container_width=True)

    mc1, mc2 = st.columns(2)

    with mc1:
        # Test R² bar chart
        fig, ax = plt.subplots(figsize=(7, 5))
        colors = [SUCCESS if m == 'GB Tuned' else ACCENT2 for m in mc['Model']]
        bars = ax.barh(mc['Model'][::-1], mc['Test R²'][::-1], color=colors[::-1], edgecolor='none', height=0.6)
        ax.axvline(0.86, color=ACCENT, lw=1.5, linestyle='--', alpha=0.6, label='0.86 threshold')
        ax.set_xlabel('Test R² Score')
        ax.set_title('Test R² by Model', color='#c8d8f0', fontweight='bold')
        ax.set_xlim(0.7, 1.0)
        for bar, val in zip(bars, mc['Test R²'][::-1]):
            ax.text(val + 0.003, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
                    va='center', fontsize=9, color='#c8d8f0')
        ax.legend(facecolor='#0f2035', edgecolor='#1e3a5a', labelcolor='#c8d8f0')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    with mc2:
        # RMSE train vs test
        fig, ax = plt.subplots(figsize=(7, 5))
        x = np.arange(len(mc))
        w = 0.35
        ax.bar(x - w/2, mc['Train RMSE'], w, color=ACCENT2, alpha=0.8, label='Train RMSE', edgecolor='none')
        ax.bar(x + w/2, mc['Test RMSE'],  w, color=ACCENT,  alpha=0.8, label='Test RMSE',  edgecolor='none')
        ax.set_xticks(x)
        ax.set_xticklabels(mc['Model'], rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('RMSE')
        ax.set_title('Train vs Test RMSE', color='#c8d8f0', fontweight='bold')
        ax.legend(facecolor='#0f2035', edgecolor='#1e3a5a', labelcolor='#c8d8f0')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Winner card
    st.markdown("""
    <div style='background:linear-gradient(135deg, rgba(76,255,179,0.08), rgba(64,196,255,0.08));
                border:1px solid rgba(76,255,179,0.3); border-radius:16px;
                padding:1.5rem 2rem; margin-top:1rem;'>
        <div style='font-family:Syne,sans-serif; font-size:1.1rem; font-weight:700;
                    color:#4cffb3; margin-bottom:0.5rem;'>🥇 Winner: Tuned Gradient Boosting</div>
        <div style='font-size:0.85rem; color:#a0b4c8; line-height:1.8;'>
            <b style='color:#c8d8f0;'>Best parameters:</b> learning_rate=0.05 · max_depth=3 · n_estimators=100 · min_samples_split=5<br>
            <b style='color:#c8d8f0;'>Why it wins:</b> Highest Test R² (86.5%), lowest RMSE (0.3474), and <b style='color:#4cffb3;'>no overfitting</b> — 
            a perfect balance of bias-variance tradeoff. Tuning reduced RMSE by ~3.3% over the base GB model.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
#  TAB 4 — DATA PREVIEW
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-title'>📋 Dataset Preview</div>", unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Total Rows",   f"{len(df):,}")
    p2.metric("Total Cols",   "7")
    p3.metric("Missing Values", "0")
    p4.metric("Target",       "charges")

    st.dataframe(df.head(50), use_container_width=True)

    st.markdown("<div class='section-title'>📐 Statistical Summary</div>", unsafe_allow_html=True)
    st.dataframe(df.describe().T.style.format("{:.2f}").set_properties(
        **{'background-color': 'rgba(15,32,53,0.8)', 'color': '#c8d8f0'}),
        use_container_width=True)

    st.markdown("<div class='section-title'>📖 Data Dictionary</div>", unsafe_allow_html=True)
    dd = pd.DataFrame([
        ["age",      "int",   "Age of the primary beneficiary (18–64)"],
        ["sex",      "str",   "Gender of the insurance policyholder (female / male)"],
        ["bmi",      "float", "Body Mass Index in kg/m² — ideal range 18.5–24.9"],
        ["children", "int",   "Number of dependents covered under the insurance (0–5)"],
        ["smoker",   "str",   "Smoking status (yes / no) — largest premium driver"],
        ["region",   "str",   "Residential area in the US (northeast, northwest, southeast, southwest)"],
        ["charges",  "float", "TARGET — Individual medical costs billed by health insurance ($)"],
    ], columns=["Column", "Type", "Description"])
    st.dataframe(dd, use_container_width=True, hide_index=True)

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<hr>
<div style='text-align:center; padding:1rem 0; font-size:0.75rem; color:#4a5e74;'>
    MediCost AI · Built with Streamlit · Gradient Boosting (R² = 86.5%) · 
    <span style='color:#40c4ff;'>Model trained on 1,338 insurance records</span>
</div>
""", unsafe_allow_html=True)

import matplotlib.ticker
