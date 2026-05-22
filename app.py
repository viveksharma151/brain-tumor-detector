import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import plotly.graph_objects as go
import numpy as np
import os

# page config
st.set_page_config(
    page_title="Brain Scan Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# dark-mode glassmorphic styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #09090e 0%, #11111d 50%, #07070a 100%);
    min-height: 100vh;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.hero-title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #6366f1, #3b82f6, #10b981);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    margin-bottom: 0.2rem;
}

.hero-sub {
    text-align: center;
    color: rgba(255, 255, 255, 0.45);
    font-size: 1.05rem;
    margin-bottom: 2rem;
}

.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
}

.badge {
    display: inline-block;
    padding: 0.4rem 1.2rem;
    border-radius: 50px;
    font-size: 1.2rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.metric-box {
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 14px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 0.6rem;
}
.metric-label { color: rgba(255, 255, 255, 0.45); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { color: white; font-size: 1.6rem; font-weight: 700; margin-top: 0.2rem; }

[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.02) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.06);
}

.stButton > button {
    background: linear-gradient(135deg, #4f46e5, #3b82f6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.5) !important;
}

label, .stMarkdown p { color: rgba(255,255,255,0.85) !important; }
hr { border-color: rgba(255,255,255,0.08) !important; }

/* Custom styled warning alert */
.info-alert {
    background: rgba(99, 102, 241, 0.1);
    border-left: 4px solid #6366f1;
    padding: 1rem;
    border-radius: 8px;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)

# target classes for brain tumor classification
CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
CLASS_DETAILS = {
    "Glioma": {"emoji": "⚠️", "color": "#ef4444", "label": "Glioma"},
    "Meningioma": {"emoji": "🩺", "color": "#f59e0b", "label": "Meningioma"},
    "No Tumor": {"emoji": "✅", "color": "#10b981", "label": "No Tumor"},
    "Pituitary": {"emoji": "🔍", "color": "#3b82f6", "label": "Pituitary Tumor"}
}

# standard resnet transforms
TRANSFORMS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@st.cache_resource(show_spinner=False)
def load_pytorch_model():
    """
    Loads our ResNet18 model.
    Checks for locally trained 'tumor_model.pth' first.
    Falls back to a pre-trained ResNet18 if not found so the app runs out-of-the-box.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, len(CLASSES))
    )
    
    weights_path = "tumor_model.pth"
    is_trained = os.path.exists(weights_path)
    
    if is_trained:
        try:
            model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        except Exception as e:
            st.sidebar.error(f"Error loading local weights: {e}")
            is_trained = False
            
    model.eval()
    return model, is_trained

# initialize model
with st.spinner("Initializing PyTorch models..."):
    model, is_trained = load_pytorch_model()

def make_gauge_chart(score, label):
    cfg = CLASS_DETAILS.get(label, CLASS_DETAILS["No Tumor"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title=dict(text=f"{cfg['emoji']}  {cfg['label']}", font=dict(size=18, color="white")),
        number=dict(suffix="%", font=dict(color="white", size=26)),
        gauge=dict(
            axis=dict(range=[0, 100], tickfont=dict(color="rgba(255,255,255,0.4)")),
            bar=dict(color=cfg["color"]),
            bgcolor="rgba(255,255,255,0.04)",
            borderwidth=0,
            steps=[
                dict(range=[0, 33],  color="rgba(255,255,255,0.03)"),
                dict(range=[33, 66], color="rgba(255,255,255,0.05)"),
                dict(range=[66, 100],color="rgba(255,255,255,0.08)"),
            ],
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", family="Inter"),
        height=210,
        margin=dict(l=20, r=20, t=35, b=5),
    )
    return fig

def make_probs_chart(probs):
    sorted_idx = np.argsort(probs)
    ys = [CLASS_DETAILS[CLASSES[i]]["label"] for i in sorted_idx]
    xs = [probs[i] for i in sorted_idx]
    clrs = [CLASS_DETAILS[CLASSES[i]]["color"] for i in sorted_idx]

    fig = go.Figure(go.Bar(
        x=xs, y=ys,
        orientation="h",
        marker=dict(color=clrs),
        text=[f"{v:.1f}%" for v in xs],
        textposition="outside",
        textfont=dict(color="white", size=12),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(color="white", family="Inter"),
        xaxis=dict(range=[0, 115], gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.4)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", color="rgba(255,255,255,0.7)"),
        height=220,
        margin=dict(l=5, r=20, t=5, b=5),
        showlegend=False,
    )
    return fig

def predict_scan(img):
    """
    Transforms the MRI scan and runs a PyTorch forward pass.
    """
    tensor = TRANSFORMS(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
    
    # converted to percentage floats
    prob_list = [float(p * 100) for p in probs]
    pred_idx = np.argmax(prob_list)
    return CLASSES[pred_idx], prob_list

# session state tracking
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0 0.5rem;'>
        <div style='font-size:2.5rem;'>🧠</div>
        <div style='color:white; font-weight:700; font-size:1.1rem;'>Brain Scan Analyzer</div>
        <div style='color:rgba(255,255,255,0.4); font-size:0.75rem;'>ResNet18 · PyTorch</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    # status indicators
    if is_trained:
        st.success("Trained weights active ✓")
    else:
        st.markdown("""
        <div class="info-alert">
            <span style="font-weight:600; color:#a5b4fc; font-size:0.85rem;">Fallback Mode Active</span><br>
            <span style="font-size:0.75rem; color:rgba(255,255,255,0.7);">
                Running on standard pre-trained base model. Train using <code>train.py</code> and drop <code>tumor_model.pth</code> here to replace.
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    
    # history stats
    history = st.session_state.scan_history
    total_scans = len(history)
    if total_scans > 0:
        tumor_count = sum(1 for e in history if e != "No Tumor")
        st.markdown(f"""
        <div class='metric-box'>
            <div class='metric-label'>Scans Analyzed</div>
            <div class='metric-value'>{total_scans}</div>
        </div>
        <div class='metric-box'>
            <div class='metric-label'>Abnormal Scans</div>
            <div class='metric-value'>{tumor_count}</div>
        </div>
        """, unsafe_allow_html=True)
        st.divider()
        if st.button("Reset Session History"):
            st.session_state.scan_history = []
            st.rerun()
    else:
        st.caption("No scans run in this session.")

    st.divider()
    st.markdown("""
    <div style='text-align:center; color:rgba(255,255,255,0.3); font-size:0.75rem;'>
        built for educational use · PyTorch 2.x
    </div>
    """, unsafe_allow_html=True)

# ── Main UI ──────────────────────────────────────────────────────────────────
st.markdown("<div class='hero-title'>🧠 Brain Scan Analyzer</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-sub'>Deep Learning platform for classified MRI Brain Tumor Detection</div>", unsafe_allow_html=True)

tab_analyze, tab_details, tab_history = st.tabs(["🔍 Analyze Scan", "📖 Tumor Information", "📈 Scan History"])

# 1. ANALYZE SCAN TAB
with tab_analyze:
    left, right = st.columns([1, 1.2], gap="large")

    with left:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 📁 Upload MRI Scan")
        uploaded = st.file_uploader(
            "Choose a clear T1/T2 MRI brain scan image",
            type=["png", "jpg", "jpeg"]
        )
        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Target MRI Scan", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded and st.button("Run Diagnostics", key="btn_run"):
            with st.spinner("Analyzing scan layers..."):
                label, probs = predict_scan(img)
            
            st.session_state["diag_result"] = (label, probs)
            st.session_state.scan_history.append(label)

    with right:
        if "diag_result" in st.session_state:
            label, probs = st.session_state["diag_result"]
            cfg = CLASS_DETAILS.get(label, CLASS_DETAILS["No Tumor"])
            top_prob = probs[CLASSES.index(label)]

            st.markdown(f"""
            <div class='glass-card' style='text-align:center; border-color:{cfg["color"]}33;'>
                <div style='font-size:3.5rem;'>{cfg["emoji"]}</div>
                <div class='badge' style='background:{cfg["color"]}18; color:{cfg["color"]}; border:1px solid {cfg["color"]}44;'>
                    {cfg["label"]}
                </div>
                <div style='color:rgba(255,255,255,0.4); font-size:0.82rem; margin-top:0.5rem;'>
                    Diagnostic Match Confidence · {top_prob:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.plotly_chart(make_gauge_chart(top_prob, label), use_container_width=True)
            st.markdown("**Diagnosis Probabilities**")
            st.plotly_chart(make_probs_chart(probs), use_container_width=True)
        else:
            st.markdown("""
            <div class='glass-card' style='text-align:center; padding:3.5rem 1rem;'>
                <div style='font-size:3.2rem;'>🔬</div>
                <div style='color:rgba(255,255,255,0.4); margin-top:0.6rem; font-size:0.9rem;'>
                    Upload a brain MRI scan image on the left and click <strong>Run Diagnostics</strong> to classify.
                </div>
            </div>
            """, unsafe_allow_html=True)

# 2. DETAILS TAB
with tab_details:
    st.markdown("### 📖 About the Classified Abnormalities")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class="glass-card">
            <h5 style="color:#ef4444; margin-bottom:0.5rem;">⚠️ Glioma</h5>
            <p style="font-size:0.85rem; color:rgba(255,255,255,0.7); line-height:1.4;">
                A tumor that starts in the glial cells of the brain or spine. They are the most common type of primary brain tumor and are classified by their growth rate and cell type.
            </p>
        </div>
        <div class="glass-card">
            <h5 style="color:#3b82f6; margin-bottom:0.5rem;">🔍 Pituitary Tumor</h5>
            <p style="font-size:0.85rem; color:rgba(255,255,255,0.7); line-height:1.4;">
                Abnormal growths that develop in your pituitary gland. Most pituitary tumors are noncancerous (benign) adenomas that remain in your pituitary gland or surrounding tissues.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="glass-card">
            <h5 style="color:#f59e0b; margin-bottom:0.5rem;">🩺 Meningioma</h5>
            <p style="font-size:0.85rem; color:rgba(255,255,255,0.7); line-height:1.4;">
                A tumor that arises from the meninges — the membranes that surround your brain and spinal cord. Most meningiomas grow very slowly and are often benign.
            </p>
        </div>
        <div class="glass-card">
            <h5 style="color:#10b981; margin-bottom:0.5rem;">✅ No Tumor</h5>
            <p style="font-size:0.85rem; color:rgba(255,255,255,0.7); line-height:1.4;">
                The diagnostic scan shows clean tissue architecture without detectable patterns indicative of gliomas, meningiomas, or pituitary macro/micro-adenomas.
            </p>
        </div>
        """, unsafe_allow_html=True)

# 3. HISTORY TAB
with tab_history:
    if not history:
        st.markdown("""
        <div class='glass-card' style='text-align:center; padding:2.5rem;'>
            <div style='font-size:2.5rem;'>📊</div>
            <div style='color:rgba(255,255,255,0.4); margin-top:0.6rem; font-size:0.9rem;'>
                No scan history in the current session.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        counts = {e: history.count(e) for e in set(history)}
        labels = [CLASS_DETAILS.get(k, {}).get("label", k) for k in counts]
        emojis = [CLASS_DETAILS.get(k, {}).get("emoji", "") for k in counts]
        colors = [CLASS_DETAILS.get(k, {}).get("color", "#7c3aed") for k in counts]
        values = list(counts.values())

        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown("**Session Diagnostics Breakdown**")
            fig_pie = go.Figure(go.Pie(
                labels=[f"{e} {l}" for e, l in zip(emojis, labels)],
                values=values,
                marker=dict(colors=colors, line=dict(color="#09090e", width=2)),
                hole=0.45,
                textfont=dict(size=12, color="white"),
            ))
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white", family="Inter"),
                showlegend=False,
                height=260,
                margin=dict(l=5, r=5, t=5, b=5),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c2:
            st.markdown("**Latest Diagnostic Records**")
            for i, e in enumerate(reversed(history[-10:]), 1):
                cfg = CLASS_DETAILS.get(e, CLASS_DETAILS["No Tumor"])
                st.markdown(f"""
                <div style='display:flex; align-items:center; gap:0.7rem;
                     background:rgba(255,255,255,0.03);
                     border-left:3px solid {cfg["color"]};
                     border-radius:8px; padding:0.45rem 0.8rem;
                     margin-bottom:0.35rem;'>
                    <span style='font-size:1.2rem;'>{cfg["emoji"]}</span>
                    <span style='color:white; font-weight:500;'>{cfg["label"]}</span>
                    <span style='margin-left:auto; color:rgba(255,255,255,0.3); font-size:0.78rem;'>#{len(history)-i+1}</span>
                </div>
                """, unsafe_allow_html=True)

# footer
st.markdown("""
<hr style='border-color:rgba(255,255,255,0.05); margin-top:2.5rem;'>
<div style='text-align:center; color:rgba(255,255,255,0.18); font-size:0.75rem; padding-bottom:1rem;'>
    🧠 Brain Scan Analyzer &nbsp;·&nbsp; PyTorch &amp; Streamlit diagnostic dashboard
</div>
""", unsafe_allow_html=True)
