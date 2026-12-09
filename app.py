"""
Intelligent DNS-Based Threat Detection using Machine Learning and LLMs
Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from src.explainer import explain
from src.features import FEATURES, extract_features
from src.model import load_or_train, predict_batch, predict_one

st.set_page_config(page_title="DNS Threat Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Intelligent DNS-Based Threat Detection")
st.caption("Machine Learning detects threats, the LLM explains them in simple language.")


@st.cache_resource
def get_model():
    return load_or_train()


model, metrics = get_model()

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input(
        "Anthropic API key (optional)", type="password",
        help="Leave empty to use the rule-based explanation (or set it in .env).",
    )
    threshold = st.slider("Alert threshold", 0.1, 0.9, 0.5, 0.05)
    st.metric("Model accuracy", f"{metrics['accuracy']:.2%}")

tab1, tab2, tab3 = st.tabs(["🔍 Single Check", "📂 Batch (CSV)", "📊 Model Info"])

# ---------------- Tab 1: single domain ----------------
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        domain = st.text_input("Domain", "x8k2jd92hs7a1pqz.xyz")
        query_rate = st.number_input("Queries per minute", 0.0, 1000.0, 120.0)
        nx = st.slider("NXDOMAIN ratio", 0.0, 1.0, 0.6)
    with c2:
        ttl = st.number_input("Average TTL (seconds)", 0.0, 100000.0, 60.0)
        txt = st.slider("TXT query ratio", 0.0, 1.0, 0.4)

    if st.button("Analyze", type="primary"):
        prob, feats = predict_one(model, domain, query_rate, nx, ttl, txt)
        m1, m2 = st.columns(2)
        m1.metric("Result", "🚨 SUSPICIOUS" if prob >= threshold else "✅ NORMAL")
        m2.metric("Threat probability", f"{prob:.1%}")
        st.progress(min(prob, 1.0))
        st.markdown("### 🤖 Explanation")
        with st.spinner("Generating explanation..."):
            st.markdown(explain(domain, prob, feats, api_key))
        with st.expander("Extracted features"):
            st.json(feats)

# ---------------- Tab 2: batch CSV ----------------
with tab2:
    st.write("Upload a CSV with columns: `domain, query_rate, nxdomain_ratio, avg_ttl, txt_ratio`")
    sample = pd.DataFrame({
        "domain": ["google.com", "kq92ndh28s7aa1.top", "college.edu", "p0x9z8q7w6e5r4.xyz"],
        "query_rate": [5, 200, 8, 350],
        "nxdomain_ratio": [0.01, 0.7, 0.02, 0.85],
        "avg_ttl": [3600, 30, 7200, 10],
        "txt_ratio": [0.0, 0.5, 0.01, 0.6],
    })
    st.download_button("⬇️ Download sample CSV", sample.to_csv(index=False), "sample_dns.csv")
    up = st.file_uploader("Upload CSV", type="csv")
    if up:
        data = pd.read_csv(up)
        needed = {"domain", "query_rate", "nxdomain_ratio", "avg_ttl", "txt_ratio"}
        if not needed.issubset(data.columns):
            st.error(f"Missing columns: {needed - set(data.columns)}")
        else:
            data["threat_probability"] = predict_batch(model, data).round(3)
            data["status"] = np.where(data["threat_probability"] >= threshold,
                                      "Suspicious", "Normal")
            k1, k2, k3 = st.columns(3)
            k1.metric("Total records", len(data))
            k2.metric("Suspicious", int((data["status"] == "Suspicious").sum()))
            k3.metric("Normal", int((data["status"] == "Normal").sum()))
            st.dataframe(data, use_container_width=True)
            st.bar_chart(data["status"].value_counts())
            st.download_button("⬇️ Download results", data.to_csv(index=False), "results.csv")

            bad = data[data["status"] == "Suspicious"]
            if not bad.empty:
                pick = st.selectbox("Explain a suspicious domain", bad["domain"])
                if st.button("Explain selected"):
                    r = data[data["domain"] == pick].iloc[0]
                    f = extract_features(r.domain, r.query_rate, r.nxdomain_ratio,
                                         r.avg_ttl, r.txt_ratio)
                    st.markdown(explain(pick, r.threat_probability, f, api_key))

# ---------------- Tab 3: model info ----------------
with tab3:
    st.subheader("Classification report")
    st.code(metrics["report"])
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(metrics["cm"],
                              index=["Actual Normal", "Actual Suspicious"],
                              columns=["Pred Normal", "Pred Suspicious"]))
    st.subheader("Feature importance")
    st.bar_chart(pd.Series(model.feature_importances_, index=FEATURES).sort_values())
    st.info("Training data is synthetic by default. For real data, add data/real_dns.csv "
            "and re-run `python train.py` (see README).")