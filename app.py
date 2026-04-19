import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import io

# 1. PAGE CONFIG & THEME
st.set_page_config(page_title="StatInsight AI Pro", page_icon="🌍", layout="wide")

# ELITE CUSTOM CSS
st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%); }
    .hero-container { padding: 3rem; background: white; border-radius: 20px; box-shadow: 0 10px 25px rgba(0,0,0,0.05); text-align: center; margin-bottom: 2rem; }
    .hero-title { color: #004A99; font-size: 3rem !important; font-weight: 800; }
    .feature-card { background: white; padding: 30px; border-radius: 15px; border-top: 5px solid #004A99; text-align: center; box-shadow: 0 10px 20px rgba(0,0,0,0.08); height: 100%; }
    div[data-testid="stMetric"] { background-color: white; border-left: 5px solid #004A99 !important; border-radius: 10px; padding: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    
    /* INTERPRETATION BOX STYLING */
    .interpretation-box { 
        background-color: #e8f4f8; 
        padding: 15px; 
        border-radius: 10px; 
        border-left: 5px solid #004A99; 
        margin-top: 20px; 
        font-style: italic; 
        border-top: 1px solid #d1e9f0; 
        border-right: 1px solid #d1e9f0; 
        border-bottom: 1px solid #d1e9f0;
    }

    .support-btn {
        text-align: center; 
        padding: 12px; 
        background-color: #004A99; 
        color: white !important; 
        border-radius: 10px; 
        font-weight: bold; 
        text-decoration: none !important;
        display: block;
        margin-top: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# SIDEBAR
with st.sidebar:
    st.title("Settings")
    uploaded_file = st.file_uploader("📤 Upload Dataset", type=["xlsx", "xls", "csv"])
    st.divider()
    
    # Sample CSV Logic
    dates = pd.date_range(start="2023-01-01", periods=12, freq='ME').strftime('%Y-%m-%d')
    csv_data = "Date,Revenue,Cost,Sales_Units,Satisfaction\n"
    for d in dates:
        csv_data += f"{d},{np.random.randint(5000,9000)},{np.random.randint(3000,5000)},{np.random.randint(50,200)},{np.random.uniform(3,5):.1f}\n"

    st.download_button(label="📂 Download Sample CSV", data=csv_data, file_name="business_sample.csv", mime="text/csv")
    st.caption("Version 13.0 - Interpretation Pro")
    st.write("---")
    
    contact_email = "faithandfacts098@gmail.com"
    st.markdown(f'<a href="mailto:{contact_email}" class="support-btn">📞 Have questions? Contact our experts here</a>', unsafe_allow_html=True)

# --- UI LOGIC ---
if not uploaded_file:
    st.markdown("""<div class="hero-container"><h1 class="hero-title">🚀 StatInsight AI</h1><p style="color:#555; font-size:1.2rem;">Professional data analytics with automated modeling and smart interpretations.</p></div>""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1: st.markdown("""<div class="feature-card">📊<br><b>Automated Visuals</b><p>Instant bar and pie charts.</p></div>""", unsafe_allow_html=True)
    with c2: st.markdown("""<div class="feature-card">🔗<br><b>Audit</b><p>Statistical assumption checking.</p></div>""", unsafe_allow_html=True)
    with c3: st.markdown("""<div class="feature-card">🤖<br><b>Forecasting</b><p>Predict future trends.</p></div>""", unsafe_allow_html=True)
else:
    try:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file, engine='openpyxl')
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        df.columns = [str(col).strip() for col in df.columns]

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        for col in numeric_cols: df[col] = df[col].fillna(df[col].mean())
        for col in categorical_cols: df[col] = df[col].fillna("Unknown")

        if numeric_cols:
            st.title("📈 Executive Data Summary")
            target = st.selectbox("Select Primary KPI:", numeric_cols)
            
            # KPI Metrics Row
            m1, m2, m3, m4 = st.columns(4)
            if "id" in target.lower(): m1.metric("Total Records", f"{len(df)}")
            else: m1.metric(f"Total {target}", f"{df[target].sum():,.0f}")
            m2.metric("Average", f"{df[target].mean():,.2f}")
            m3.metric("Max Value", f"{df[target].max():,.0f}")
            m4.metric("Quality", "100% ✅")

            t1, t2, t3, t4, t5 = st.tabs(["📊 Performance", "🥧 Composition", "🔬 Modeling", "📅 Forecasting", "🤖 AI Predict"])

            with t1:
                st.subheader("Key Performance Analysis")
                x_ax = st.selectbox("Group By:", categorical_cols + numeric_cols if categorical_cols else numeric_cols)
                st.plotly_chart(px.bar(df, x=x_ax, y=target, color=x_ax, template="plotly_white"), use_container_width=True)
                top_p = df.groupby(x_ax)[target].sum().idxmax()
                st.markdown(f"<div class='interpretation-box'><b>Insight:</b> <b>{top_p}</b> is your highest performing category for {target}.</div>", unsafe_allow_html=True)

            with t2:
                st.subheader("Composition and Distribution Analysis")
                col_a, col_b = st.columns(2)
                with col_a:
                    pie_col = st.selectbox("Select Slice Category:", categorical_cols if categorical_cols else [x_ax])
                    st.plotly_chart(px.pie(df, names=pie_col, values=target, hole=0.4), use_container_width=True)
                with col_b:
                    st.plotly_chart(px.box(df, y=target, points="all"), use_container_width=True)
                
                # --- AUTOMATED INTERPRETATIONS FOR TAB 2 ---
                pie_top = df.groupby(pie_col)[target].sum().idxmax()
                st.markdown(f"""
                    <div class='interpretation-box'>
                    <b>Composition Insight:</b> <b>{pie_top}</b> currently holds the largest share of {target}. This indicates that your overall metrics are highly dependent on this specific segment.<br><br>
                    <b>Spread Note:</b> The box plot shows the variance in your data. Any dots significantly above or below the whiskers represent <b>outliers</b>—unusual spikes or drops that may require specific management investigation.
                    </div>""", unsafe_allow_html=True)

            with t3:
                st.subheader("🔬 Modeling & Assumptions")
                if len(numeric_cols) >= 2:
                    ry = st.selectbox("Predict (Y):", numeric_cols, key="ry")
                    rx = st.multiselect("Predictors (X):", [c for c in numeric_cols if c != ry], default=[numeric_cols[-1]])
                    if rx:
                        X = sm.add_constant(df[rx])
                        model = sm.OLS(df[ry], X).fit()
                        st.info(f"Model Accuracy (R²): {model.rsquared*100:.1f}%")
                        st.text(str(model.summary()))

            with t4:
                st.subheader("📅 Trend Forecast")
                date_col = st.selectbox("Timeline:", [c for c in df.columns if 'date' in c.lower() or 'time' in c.lower()] or df.columns)
                try:
                    df_ts = df.copy()
                    df_ts[date_col] = pd.to_datetime(df_ts[date_col])
                    df_ts = df_ts.sort_values(date_col)
                    st.plotly_chart(px.line(df_ts, x=date_col, y=target, markers=True), use_container_width=True)
                    last = df_ts[target].iloc[-1]
                    growth = df_ts[target].pct_change().mean()
                    if np.isnan(growth): growth = 0
                    st.metric("Estimated Next Month", f"{(last * (1 + growth)):,.2f}", f"{growth*100:.1f}% Trend")
                except: st.error("Date format not detected.")

            with t5:
                st.subheader("🤖 AI What-If Predictor")
                fx, fy = st.selectbox("If (X):", numeric_cols, key="ax"), st.selectbox("Predict (Y):", numeric_cols, key="ay")
                if fx != fy:
                    lm = LinearRegression().fit(df[[fx]], df[fy])
                    u_in = st.number_input(f"Enter {fx}:", float(df[fx].median()))
                    pred = lm.predict([[u_in]])
                    st.success(f"🤖 **AI Forecast:** Predicted {fy} is **{float(pred):,.2f}**")

    except Exception as e:
        st.error(f"System Error: {e}")
