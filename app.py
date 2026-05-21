import os
import urllib.request
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.preprocessing import image

# -------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & INTERACTIVE THEME SWITCHER LAYER
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Forensic Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar interface element for dynamic theme switching
with st.sidebar:
    st.image("https://img.icons8.com/color/96/cyber-security.png", width=80)
    st.title("Forensic Dashboard")
    st.markdown("---")
    st.subheader("Interface Customization")
    
    # Interactive Theme Selection Button/Radio
    ui_theme = st.radio(
        "Select View Display Mode:",
        options=["🌌 Cyber Night Mode", "☀️ Academic Light Mode"],
        index=1,
        help="Dynamically re-render the application's visual stylesheet configuration."
    )

# Injecting corresponding dual-state CSS Injection based on selected radio button
if "🌌 Cyber Night Mode" in ui_theme:
    st.markdown("""
        <style>
        :root {
            --background-color: #0e1117;
            --card-background: #161b22;
            --text-color: #c9d1d9;
            --border-color: #30363d;
        }
        .stApp { background-color: var(--background-color); color: var(--text-color); }
        [data-testid="stSidebar"] { background-color: #0d1117; border-right: 1px solid var(--border-color); }
        .metric-card-real {
            background-color: var(--card-background); padding: 20px; border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.2); border-left: 5px solid #238636; margin-bottom: 15px;
        }
        .metric-card-fake {
            background-color: var(--card-background); padding: 20px; border-radius: 8px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.2); border-left: 5px solid #f85149; margin-bottom: 15px;
        }
        .metric-card-real h2, .metric-card-fake h2 { margin-top: 0px; font-size: 1.5rem; }
        .stMarkdown p, h1, h2, h3, h4, h5, h6 { color: var(--text-color) !important; }
        </style>
    """, unsafe_allow_html=True) # Safe execution parameter
else:
    # Light Mode Alternative Style Overrides
    st.markdown("""
        <style>
        :root {
            --background-color: #ffffff;
            --card-background: #f6f8fa;
            --text-color: #24292f;
            --border-color: #d0d7de;
        }
        .stApp { background-color: var(--background-color); color: var(--text-color); }
        [data-testid="stSidebar"] { background-color: #f6f8fa; border-right: 1px solid var(--border-color); }
        .metric-card-real {
            background-color: var(--card-background); padding: 20px; border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05); border-left: 5px solid #1a7f37; margin-bottom: 15px;
        }
        .metric-card-fake {
            background-color: var(--card-background); padding: 20px; border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.05); border-left: 5px solid #cf222e; margin-bottom: 15px;
        }
        .metric-card-real h2, .metric-card-fake h2 { margin-top: 0px; font-size: 1.5rem; }
        .stMarkdown p, h1, h2, h3, h4, h5, h6 { color: var(--text-color) !important; }
        </style>
    """, unsafe_allow_html=True)

# -------------------------------------------------------------------------
# 2. RUNTIME CACHING LAYER & CONSTANTS
# -------------------------------------------------------------------------
MODEL_PATH = "deepfake_model_v1.h5"

@st.cache_resource
def load_deepfake_detector():
    """Compiles and caches the CNN pipeline model weights to avoid

    redundant I/O overhead on subsequent validation loops.
    """
    if not os.path.exists(MODEL_PATH):
        with st.spinner("🔄 Fetching Neural Weights from Secure Cloud Storage..."):
            url = "YOUR_DIRECT_DOWNLOAD_LINK_HERE"
            urllib.request.urlretrieve(url, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_deepfake_detector()
except Exception as e:
    st.error(f"System Critical: Failed to map model tensor arrays. Details: {str(e)}")

# -------------------------------------------------------------------------
# 3. SIDEBAR OPERATIONAL PARAMETERS
# -------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Model Configuration")
    classification_threshold = st.slider(
        "Decision Threshold (Tau)", 
        min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="Adjust the binary confidence boundary. Standard baseline is 0.5."
    )
    st.markdown("---")
    st.subheader("Dataset Context")
    st.info("""
        **Training Domain:** StyleGAN & FFHQ  
        **Target Dimensions:** 224 x 224 x 3  
        **Feature Backbone:** MobileNetV2  
    """)
    st.divider()
    st.caption("Candidate: Aditya Srivastava | M.Tech Thesis Validation")

# -------------------------------------------------------------------------
# 4. MAIN USER INTERFACE LAYOUT (TWO-COLUMN SETUP)
# -------------------------------------------------------------------------
st.title("🛡️ Deepfake Media Verification & Forensic Platform")
st.write("An automated deep-convolutional framework engineered to isolate macro/micro structural anomalies across digital facial matrices.")

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("Data Ingestion Subsystem")
    uploaded_file = st.file_uploader(
        "Drop file target here (Supports JPG, JPEG, PNG format extensions):", 
        type=["jpg", "jpeg", "png"]
    )
    
    if uploaded_file is not None:
        raw_img = Image.open(uploaded_file)
        tab_view, tab_meta = st.tabs(["👁️ Asset Viewer", "📊 Structural Metadata"])
        
        with tab_view:
            st.image(raw_img, caption="Uploaded Source Asset", use_container_width=True)
            
        with tab_meta:
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**Native Array Dimensions:** {raw_img.size[0]} x {raw_img.size[1]}")
            st.write(f"**Original Channels:** {raw_img.mode}")
            with st.expander("Show Raw Stream Object Details"):
                st.write(uploaded_file.__dict__)

with right_col:
    st.subheader("Inference & Analytical Engine")
    
    if uploaded_file is not None:
        # -----------------------------------------------------------------
        # 5. INPUT SANITIZATION PIPELINE (Resolves Shape/Channel Crashes)
        # -----------------------------------------------------------------
        sanitized_img = raw_img.convert("RGB")
        resized_img = sanitized_img.resize((224, 224))
        img_array = image.img_to_array(resized_img)
        normalized_array = img_array / 255.0
        input_tensor = np.expand_dims(normalized_array, axis=0)
        
        with st.spinner("⏳ Analyzing spatial feature maps and edge anomalies..."):
            prediction_score = model.predict(input_tensor)[0][0]
        
        st.success("Analysis Complete")
        
        # Color configuration variables matching active theme selection rules
        green_color = "#54b368" if "🌌 Cyber Night Mode" in ui_theme else "#1a7f37"
        red_color = "#f85149" if "🌌 Cyber Night Mode" in ui_theme else "#cf222e"

        # -----------------------------------------------------------------
        # 6. FIXED METRICS WITH CORRECTED INLINE HTML PARAMS
        # -----------------------------------------------------------------
        if prediction_score > classification_threshold:
            confidence = prediction_score * 100
            st.markdown(
                f"<div class='metric-card-real'><h2 style='color:{green_color};'>✅ AUTHENTIC REAL</h2>"
                f"Model identifies the structural layout as genuine biological tissue.</div>", 
                unsafe_allow_html=True # Explicit fix to eliminate Keyword TypeErrors
            )
            st.metric(
                label="Authenticity Match Probability", 
                value=f"{confidence:.2f}%", 
                delta=f"{(confidence - 50.0):.1f}% over static baseline"
            )
        else:
            confidence = (1.0 - prediction_score) * 100
            st.markdown(
                f"<div class='metric-card-fake'><h2 style='color:{red_color};'>🚨 SYNTHETIC FORGERY (DEEPFAKE)</h2>"
                f"Model identifies the structural layout as an algorithmically generated asset.</div>", 
                unsafe_allow_html=True # Explicit fix to eliminate Keyword TypeErrors
            )
            st.metric(
                label="Generative Forgery Confidence", 
                value=f"{confidence:.2f}%", 
                delta=f"-{prediction_score * 100:.1f}% deviation from authenticity",
                delta_color="inverse"
            )
            
        st.markdown("#### Probability Distribution Mapping")
        chart_data = {
            "Synthetic (Fake)": 1.0 - float(prediction_score),
            "Authentic (Real)": float(prediction_score)
        }
        st.bar_chart(chart_data, horizontal=True)
        
        # -----------------------------------------------------------------
        # 7. FORENSIC EXPLANATION & LOGS
        # -----------------------------------------------------------------
        with st.expander("📄 Open Digital Forensics Audit Log"):
            st.text(f"""
            [LOG INFO] Initializing matrix evaluations for {uploaded_file.name}...
            [LOG INFO] Input channel depth resolved successfully: -> RGB
            [LOG INFO] Input space scaled to operational dimensions: 224 x 224 x 3
            [LOG INFO] Forward activation evaluations complete.
            [LOG INFO] Final Raw Tensor Probability Output value: {prediction_score:.6f}
            [LOG INFO] Assigned Decision Boundary (Tau): {classification_threshold}
            """)
            
            diagnostic_string = f"File: {uploaded_file.name}\nScore: {prediction_score}\nBoundary: {classification_threshold}"
            st.download_button(
                label="📥 Export Forensic Audit Report (.txt)",
                data=diagnostic_string,
                file_name=f"forensic_report_{uploaded_file.name}.txt",
                mime="text/plain"
            )
    else:
        st.info("System Standby: Awaiting media ingestion from the left console panel.")