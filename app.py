import streamlit as st
import tempfile
import os
import cv2
from detectors.detect_video import predict_deepfake_face
from detectors.detect_ai_video import predict_ai_face
from detectors.detect_image import predict_image

# ===========================
# PAGE CONFIG
# ===========================
st.set_page_config(
    page_title="DeepGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ===========================
# HEADER
# ===========================
st.markdown("""
<h1 style="text-align:center;">🛡️ DeepGuard AI</h1>
<h4 style="text-align:center;">Real | Deepfake | AI Content Detection System</h4>
<hr>
""", unsafe_allow_html=True)

# ===========================
# SIDEBAR
# ===========================
st.sidebar.title("⚙️ Detection Settings")

mode = st.sidebar.selectbox(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🧠 Models Used")
st.sidebar.markdown("• AI Detection → CvT-13 (model_epoch_24.pth)")
st.sidebar.markdown("• Deepfake Detection → EfficientNet B0")

# ===========================
# MODEL PATHS
# ===========================
AI_MODEL_PATH = r"models/model_epoch_24.pth"
DEEPFAKE_MODEL_PATH = r"models/efficientnet_b0_ffpp_c23.pth"

# ===========================
# FILE UPLOADER
# ===========================
uploaded_file = st.file_uploader(
    "📤 Upload an Image or Video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov"]
)

# ===========================
# TEMP FILE HANDLER
# ===========================
def save_temp_file(uploaded_file):
    suffix = uploaded_file.name.split(".")[-1]
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}")
    temp_file.write(uploaded_file.read())
    temp_file.close()
    return temp_file.name

# ===========================
# CONFIDENCE-WEIGHTED FUSION
# ===========================
def fuse_results(ai_label, ai_conf, df_label, df_conf):
    ai_score = ai_conf / 100
    df_score = df_conf / 100

    AI_STRONG = 0.75
    DF_STRONG = 0.75

    if ai_label == "AI" and ai_score >= AI_STRONG and df_label == "REAL":
        return "🧠 AI GENERATED", round(ai_conf, 2)

    elif df_label == "FAKE" and df_score >= DF_STRONG and ai_label == "REAL":
        return "🎭 DEEPFAKE", round(df_conf, 2)

    elif ai_label == "AI" and df_label == "FAKE":
        if ai_score > df_score:
            return "🧠 AI GENERATED", round(ai_conf, 2)
        else:
            return "🎭 DEEPFAKE", round(df_conf, 2)

    else:
        # Confidence-based gate
        if ai_score > 0.75:
            return "🧠 AI GENERATED", round(ai_conf, 2)
        elif df_score > 0.85 and ai_score < 0.6:
            return "🎭 DEEPFAKE", round(df_conf, 2)
        elif df_score > 0.6 and ai_score > 0.6:
            return "🎭 DEEPFAKE", round(max(df_conf, ai_conf), 2)
        else:
            return "✅ REAL", round(max(df_conf, ai_conf), 2)

# ===========================
# FACE DETECTOR
# ===========================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def extract_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        return frame[y:y+h, x:x+w]
    else:
        return None

# ===========================
# MAIN LOGIC
# ===========================
if uploaded_file:
    temp_path = save_temp_file(uploaded_file)
    st.success("✅ File uploaded successfully!")

    col1, col2 = st.columns(2)

    # ===========================
    # IMAGE DETECTION
    # ===========================
    if mode == "Image Detection":
        col1.image(temp_path, caption="Uploaded Image", width=400)

        if st.button("🔍 Analyze Image"):
            with st.spinner("🧠 Analyzing image..."):
                try:
                    result = predict_image(temp_path)

                    if result is None:
                        raise RuntimeError("Image model returned no result")

                    label, confidence = result
                    col2.markdown("### 🧠 Prediction Result")
                    col2.success(f"**Result:** {label}")
                    col2.metric("Confidence", f"{confidence}%")
                    st.progress(int(confidence))

                except Exception as e:
                    col2.error(f"❌ Error: {str(e)}")

    # ===========================
    # VIDEO DETECTION
    # ===========================
    else:
        col1.video(temp_path)

        if st.button("🎥 Analyze Video"):
            with st.spinner("🧠 Scanning video frames..."):
                try:
                    import cv2

                    cap = cv2.VideoCapture(temp_path)
                    ai_confs, df_confs = [], []

                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        face_crop = extract_face(frame)
                        if face_crop is None:
                            continue

                        ai_label, ai_conf = predict_ai_face(face_crop)
                        df_label, df_conf = predict_deepfake_face(face_crop)

                        ai_confs.append(ai_conf)
                        df_confs.append(df_conf)

                    cap.release()

                    # Average confidence across frames
                    avg_ai_conf = sum(ai_confs)/len(ai_confs) if ai_confs else 0
                    avg_df_conf = sum(df_confs)/len(df_confs) if df_confs else 0

                    final_label, final_conf = fuse_results(
                        "AI" if avg_ai_conf > 50 else "REAL", avg_ai_conf,
                        "FAKE" if avg_df_conf > 50 else "REAL", avg_df_conf
                    )

                    # ===========================
                    # DISPLAY RESULTS
                    # ===========================
                    col2.markdown("### 🧠 Final Decision")
                    col2.success(f"**Result:** {final_label}")
                    col2.metric("Confidence", f"{final_conf}%")
                    st.progress(int(final_conf))

                    col2.markdown("### 🔍 Model Breakdown")
                    col2.write(f"**AI Model Average Confidence:** {avg_ai_conf:.2f}%")
                    col2.write(f"**Deepfake Model Average Confidence:** {avg_df_conf:.2f}%")

                except Exception as e:
                    col2.error(f"❌ Error: {str(e)}")

    # ===========================
    # CLEANUP
    # ===========================
    try:
        os.unlink(temp_path)
    except:
        pass
