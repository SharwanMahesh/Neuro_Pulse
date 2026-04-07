# ============================================================
# NeuroPulse -- Streamlit Dashboard
# ============================================================
"""
Real-time monitoring dashboard for NeuroPulse.

Connects to the FastAPI backend to display:
  - Current cognitive state with color-coded indicator
  - Confidence gauge
  - Recommendation message
  - State distribution chart
  - Prediction history timeline
  - Session metrics

Usage:
    streamlit run dashboard/app.py
"""

import time
import requests
import streamlit as st

# ============================================================
# Page config
# ============================================================

st.set_page_config(
    page_title="NeuroPulse Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Sidebar
# ============================================================

st.sidebar.title("NeuroPulse")
st.sidebar.markdown("**Cognitive State Monitor**")
st.sidebar.markdown("---")

API_URL = st.sidebar.text_input("API URL", value="http://127.0.0.1:8000")
refresh_rate = st.sidebar.slider("Refresh rate (sec)", 0.5, 5.0, 1.0, 0.5)

st.sidebar.markdown("---")

# Pipeline controls
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("Start", use_container_width=True):
        try:
            r = requests.post(f"{API_URL}/start", timeout=5)
            st.sidebar.success(r.json().get("status", "ok"))
        except Exception as e:
            st.sidebar.error(f"Failed: {e}")

with col2:
    if st.button("Stop", use_container_width=True):
        try:
            r = requests.post(f"{API_URL}/stop", timeout=5)
            st.sidebar.success(r.json().get("status", "ok"))
        except Exception as e:
            st.sidebar.error(f"Failed: {e}")


# ============================================================
# Custom CSS
# ============================================================

st.markdown("""
<style>
    .state-card {
        padding: 24px;
        border-radius: 16px;
        text-align: center;
        color: #fff;
        font-size: 28px;
        font-weight: bold;
        margin-bottom: 16px;
    }
    .focused  { background: linear-gradient(135deg, #00c853, #00e676); }
    .normal   { background: linear-gradient(135deg, #00bcd4, #26c6da); }
    .overloaded { background: linear-gradient(135deg, #ff6d00, #ff9100); }
    .fatigued { background: linear-gradient(135deg, #d50000, #ff1744); }
    .unknown  { background: linear-gradient(135deg, #616161, #9e9e9e); }

    .metric-box {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        color: #e0e0e0;
    }
    .metric-box h3 { margin: 0; font-size: 14px; color: #aaa; }
    .metric-box p  { margin: 4px 0 0; font-size: 24px; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Helper functions
# ============================================================

STATE_COLORS = {
    "Focused": "#00c853",
    "Normal": "#00bcd4",
    "Overloaded": "#ff6d00",
    "Fatigued": "#d50000",
}

STATE_CSS = {
    "Focused": "focused",
    "Normal": "normal",
    "Overloaded": "overloaded",
    "Fatigued": "fatigued",
}


def fetch(endpoint: str, method: str = "GET"):
    """Fetch data from the API."""
    try:
        if method == "GET":
            r = requests.get(f"{API_URL}{endpoint}", timeout=3)
        else:
            r = requests.post(f"{API_URL}{endpoint}", timeout=3)
        return r.json()
    except Exception:
        return None


# ============================================================
# Main layout
# ============================================================

st.title("NeuroPulse Dashboard")

# Check API connection
health = fetch("/")
if health is None:
    st.error(
        "Cannot connect to the NeuroPulse API. "
        "Make sure the server is running:\n\n"
        "`python api/server.py`"
    )
    st.stop()

# Fetch data
status = fetch("/status")
metrics = fetch("/metrics")
history = fetch("/history?limit=100")

if status is None:
    st.warning("Could not fetch status.")
    st.stop()

# ============================================================
# Row 1: State indicator + recommendation
# ============================================================

pred = status.get("latest_prediction")
current_state = pred.get("state", "Unknown") if pred else "Unknown"
confidence = pred.get("confidence", 0) if pred else 0
sentiment = pred.get("sentiment", "") if pred else ""
recommendation = pred.get("recommendation", "-") if pred else "-"
css_class = STATE_CSS.get(current_state, "unknown")

col_state, col_rec = st.columns([1, 2])

with col_state:
    st.markdown(
        f'<div class="state-card {css_class}">'
        f'{current_state}<br>'
        f'<span style="font-size:16px">{sentiment}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

with col_rec:
    st.markdown("### Recommendation")
    st.info(f"**{recommendation}**")
    st.progress(confidence, text=f"Confidence: {confidence:.0%}")


# ============================================================
# Row 2: Metrics cards
# ============================================================

st.markdown("---")

if metrics:
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        running = status.get("pipeline_running", False)
        indicator = "Running" if running else "Stopped"
        color = "#00c853" if running else "#d50000"
        st.markdown(
            f'<div class="metric-box">'
            f'<h3>Pipeline Status</h3>'
            f'<p style="color:{color}">{indicator}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with m2:
        st.markdown(
            f'<div class="metric-box">'
            f'<h3>Total Frames</h3>'
            f'<p>{status.get("total_frames", 0):,}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with m3:
        st.markdown(
            f'<div class="metric-box">'
            f'<h3>Avg Confidence</h3>'
            f'<p>{metrics.get("avg_confidence", 0):.1%}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with m4:
        uptime = metrics.get("session_duration_seconds", 0)
        mins = int(uptime // 60)
        secs = int(uptime % 60)
        st.markdown(
            f'<div class="metric-box">'
            f'<h3>Session Duration</h3>'
            f'<p>{mins}m {secs}s</p>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# Row 3: State distribution chart
# ============================================================

st.markdown("---")

col_chart, col_history = st.columns([1, 1])

with col_chart:
    st.markdown("### State Distribution")
    if metrics and metrics.get("state_distribution"):
        dist = metrics["state_distribution"]
        import pandas as pd
        df = pd.DataFrame({
            "State": list(dist.keys()),
            "Percentage": list(dist.values()),
        })
        st.bar_chart(df.set_index("State"), color="#26c6da")
    else:
        st.info("No data yet. Start the pipeline to see state distribution.")

with col_history:
    st.markdown("### Recent Predictions")
    if history and history.get("entries"):
        entries = history["entries"][-20:]
        for entry in reversed(entries):
            state = entry.get("state", "?")
            conf = entry.get("confidence", 0)
            color = STATE_COLORS.get(state, "#999")
            ts = entry.get("timestamp", "")
            if ts and len(ts) > 19:
                ts = ts[11:19]  # Show HH:MM:SS
            st.markdown(
                f'<span style="color:{color};font-weight:bold">'
                f'{state}</span> '
                f'<span style="color:#888">{conf:.0%} | {ts}</span>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No predictions yet.")


# ============================================================
# Auto-refresh
# ============================================================

time.sleep(refresh_rate)
st.rerun()
