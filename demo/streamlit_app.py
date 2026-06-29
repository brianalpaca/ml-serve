"""
ml-serve demo — paste a job description, classify it, submit feedback.
Run: streamlit run demo/streamlit_app.py
"""
import os
import requests
import streamlit as st
import pandas as pd

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="ml-serve · JD Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0e1117; }
.label-badge {
    font-size: 1.8rem;
    font-weight: 800;
    padding: 0.35rem 1.1rem;
    border-radius: 0.5rem;
    display: inline-block;
    margin-bottom: 0.6rem;
    letter-spacing: 0.01em;
}
.score-label {
    font-size: 0.88rem;
    font-weight: 600;
    display: inline-block;
    width: 175px;
    color: #cdd6f4;
}
.score-pct {
    font-size: 0.88rem;
    color: #a6adc8;
    margin-left: 6px;
}
.stat-card {
    background: #1e1e2e;
    border-radius: 0.6rem;
    padding: 0.8rem 1rem;
    text-align: center;
    border: 1px solid #313244;
}
.stat-num { font-size: 1.6rem; font-weight: 800; color: #cba6f7; }
.stat-lbl { font-size: 0.75rem; color: #a6adc8; margin-top: 2px; }
.divider { border-top: 1px solid #313244; margin: 1rem 0; }
h1 { color: #cdd6f4 !important; }
</style>
""", unsafe_allow_html=True)

CLASS_COLORS = {
    "ml_engineer":       "#89b4fa",
    "software_engineer": "#a6e3a1",
    "devops_cloud":      "#fab387",
    "data_scientist":    "#cba6f7",
}
CLASS_LABELS = {
    "ml_engineer":       "ML Engineer",
    "software_engineer": "Software Engineer",
    "devops_cloud":      "DevOps / Cloud",
    "data_scientist":    "Data Scientist",
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def api_get(path, **kwargs):
    try:
        return requests.get(f"{API_URL}{path}", timeout=4, **kwargs)
    except Exception:
        return None


def api_post(path, **kwargs):
    try:
        return requests.post(f"{API_URL}{path}", timeout=10, **kwargs)
    except Exception:
        return None


# ── Sidebar: Live Analytics ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Live Analytics")

    analytics_r = api_get("/analytics")
    health_r = api_get("/health")

    if analytics_r and analytics_r.ok:
        a = analytics_r.json()

        c1, c2 = st.columns(2)
        c1.markdown(
            f'<div class="stat-card"><div class="stat-num">{a["total_predictions"]}</div>'
            f'<div class="stat-lbl">Predictions</div></div>', unsafe_allow_html=True
        )
        c2.markdown(
            f'<div class="stat-card"><div class="stat-num">{a["feedback_count"]}</div>'
            f'<div class="stat-lbl">Feedback</div></div>', unsafe_allow_html=True
        )

        if a["feedback_accuracy"] is not None:
            pct = round(a["feedback_accuracy"] * 100, 1)
            color = "#a6e3a1" if pct >= 80 else "#fab387" if pct >= 60 else "#f38ba8"
            st.markdown(
                f'<div class="stat-card" style="margin-top:0.5rem">'
                f'<div class="stat-num" style="color:{color}">{pct}%</div>'
                f'<div class="stat-lbl">Live Accuracy (from feedback)</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        if a["drift_detected"]:
            st.warning("⚠️ **Distribution drift** detected in last 100 predictions.")
        else:
            st.success("✅ No distribution drift detected.")

        if a["distribution"]:
            st.markdown("**Label distribution** (last 100 predictions)")
            dist = {CLASS_LABELS.get(k, k): v for k, v in a["distribution"].items()}
            df_dist = pd.DataFrame.from_dict(dist, orient="index", columns=["count"])
            st.bar_chart(df_dist, color="#cba6f7")

        if health_r and health_r.ok:
            h = health_r.json()
            st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
            st.markdown("**Model info**")
            st.markdown(f"`{h['model_version']}`")
            st.caption(f"Trained: {h.get('last_trained', 'N/A')}")
            st.caption(f"Uptime: {h['uptime_seconds']}s")
    else:
        st.error(f"API unreachable at `{API_URL}`")
        st.caption("Start the server: `make dev`")

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# 🤖 ml-serve")
st.caption(
    "Production job-description classifier · TF-IDF + Logistic Regression · "
    "FastAPI + SQLite + drift detection"
)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

col_in, col_out = st.columns([1, 1], gap="large")

with col_in:
    st.markdown("### Paste a Job Description")
    jd_text = st.text_area(
        label="jd",
        height=290,
        placeholder=(
            "We're looking for an ML Engineer to build production training pipelines "
            "using PyTorch. You'll own model serving, latency optimization, and GPU "
            "cluster management…"
        ),
        label_visibility="collapsed",
    )

    btn_col, retrain_col = st.columns([3, 1])
    classify = btn_col.button("🔍 Classify", type="primary", use_container_width=True)

    if retrain_col.button("↺ Retrain", use_container_width=True):
        with st.spinner("Training…"):
            r = api_post("/train")
            if r and r.ok:
                td = r.json()
                st.success(
                    f"Retrained on **{td['samples']}** samples · "
                    f"CV accuracy: **{td['cv_accuracy']*100:.1f}%**"
                )
            else:
                st.error("Training failed — is the API running?")

with col_out:
    st.markdown("### Classification Result")

    if classify:
        text = (jd_text or "").strip()
        if len(text) < 10:
            st.warning("Enter at least 10 characters of job description.")
        else:
            with st.spinner("Classifying…"):
                r = api_post("/predict", json={"text": text})

            if r is None:
                st.error(f"Cannot reach API at `{API_URL}`")
            elif not r.ok:
                st.error(f"API error {r.status_code}: {r.text}")
            else:
                pred = r.json()
                label = pred["label"]
                color = CLASS_COLORS.get(label, "#cdd6f4")
                display = CLASS_LABELS.get(label, label)

                st.markdown(
                    f'<div class="label-badge" style="background:{color}22; color:{color}; '
                    f'border: 2px solid {color}66;">{display}</div>',
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Confidence: **{pred['confidence']*100:.1f}%** · "
                    f"Latency: {pred['latency_ms']:.1f}ms · "
                    f"ID: `{pred['prediction_id']}` · "
                    f"Model: `{pred['model_version']}`"
                )

                st.markdown("**Probability by class**")
                for cls, score in sorted(pred["scores"].items(), key=lambda x: x[1], reverse=True):
                    c = CLASS_COLORS.get(cls, "#888")
                    lbl_display = CLASS_LABELS.get(cls, cls)
                    is_top = cls == label
                    weight = "800" if is_top else "400"
                    st.markdown(
                        f'<span class="score-label" style="color:{c};font-weight:{weight}">'
                        f'{lbl_display}</span>'
                        f'<span class="score-pct">{score*100:.1f}%</span>',
                        unsafe_allow_html=True,
                    )
                    st.progress(score)

                st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
                st.markdown("**Was this correct?** Submit feedback:")
                fb_cols = st.columns(4)
                for i, (cls, lbl_display) in enumerate(CLASS_LABELS.items()):
                    if fb_cols[i].button(
                        lbl_display,
                        key=f"fb_{cls}_{pred['prediction_id']}",
                        use_container_width=True,
                    ):
                        fb_r = api_post("/feedback", json={
                            "prediction_id": pred["prediction_id"],
                            "true_label": cls,
                        })
                        if fb_r and fb_r.ok:
                            fbd = fb_r.json()
                            acc_str = (
                                f" · Live accuracy: **{fbd['feedback_accuracy']*100:.1f}%**"
                                if fbd.get("feedback_accuracy") else ""
                            )
                            st.success(f"Feedback recorded{acc_str}")
                        else:
                            st.error("Feedback failed.")
    else:
        st.markdown(
            "<p style='color:#585b70;margin-top:2rem'>"
            "Paste a job description on the left and click Classify.</p>",
            unsafe_allow_html=True,
        )

# ── Recent Predictions ─────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("### 📋 Recent Predictions")

r = api_get("/analytics")
if r and r.ok:
    recent = r.json().get("recent_predictions", [])
    if recent:
        df = pd.DataFrame(recent)
        df["label"] = df["label"].map(lambda x: CLASS_LABELS.get(x, x))
        df["confidence"] = df["confidence"].map(lambda x: f"{x * 100:.1f}%")
        df["latency_ms"] = df["latency_ms"].map(lambda x: f"{x:.1f}ms")
        df = df.rename(columns={
            "id": "ID",
            "timestamp": "Time (UTC)",
            "snippet": "Text",
            "label": "Label",
            "confidence": "Conf",
            "latency_ms": "Latency",
        })
        st.dataframe(
            df[["ID", "Time (UTC)", "Label", "Conf", "Latency", "Text"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No predictions yet. Classify something above.")
