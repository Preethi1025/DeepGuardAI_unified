import torch
import cv2
import torchvision.transforms as transforms
import torch.nn.functional as F
from .model import get_model
import argparse
import os
from tqdm import tqdm

# ======================
# DEVICE
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# MODEL CACHE
# ======================
model = None

# ======================
# DEFAULT MODEL PATH
# ======================
DEFAULT_MODEL_PATH = r"E:\DeepGuardUnified\models\model_epoch_24.pth"

# ======================
# FACE DETECTOR
# ======================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ======================
# LOAD MODEL
# ======================
def load_model(model_path):
    global model
    if model is None:
        print("[INFO] Loading AI Model...")

        model = get_model(device)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        clean_state = {k.replace("module.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(clean_state, strict=False)
        model.to(device)
        model.eval()
        print("[INFO] AI Model Loaded")

    return model

# ======================
# TRANSFORM
# ======================
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# VIDEO PREDICTION
# ======================
def predict_ai_video(video_path, model_path, frame_sample_rate=10,
                     ai_threshold=0.8, video_threshold=0.6):
    model = load_model(model_path)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    total_ai = 0
    total_real = 0
    processed = 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Total Frames: {total_frames}, Sampling every {frame_sample_rate}")

    with tqdm(total=total_frames, desc="Scanning Faces for AI") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            pbar.update(1)

            if pbar.n % frame_sample_rate != 0:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60,60))
            if len(faces) == 0:
                continue

            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                input_tensor = transform(rgb).unsqueeze(0).to(device)
                with torch.no_grad():
                    output = model(input_tensor)
                    if hasattr(output, "logits"):
                        logits = output.logits
                    else:
                        logits = output
                    probs = F.softmax(logits, dim=1)[0]
                    ai_prob = probs[1].item()
                processed += 1
                if ai_prob > ai_threshold:
                    total_ai += 1
                else:
                    total_real += 1

    cap.release()
    if processed == 0:
        return "ERROR (No faces detected)", 0
    ai_ratio = total_ai / processed
    label = "AI" if ai_ratio >= video_threshold else "REAL"
    confidence = ai_ratio if label=="AI" else 1-ai_ratio
    return label, round(confidence*100,2)

# ======================
# FACE-LEVEL PREDICTION
# ======================
def predict_ai_face(face_img):
    model = load_model(DEFAULT_MODEL_PATH)
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    input_tensor = transform(rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        if hasattr(output, "logits"):
            logits = output.logits
        else:
            logits = output
        probs = F.softmax(logits, dim=1)[0]
        ai_prob = probs[1].item()
        label = "AI" if ai_prob > 0.5 else "REAL"
        confidence = max(ai_prob, 1-ai_prob) * 100
    return label, round(confidence,2)

# ======================
# CLI
# ======================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to video")
    parser.add_argument("-m", "--model", default=DEFAULT_MODEL_PATH, help="AI Model path")
    parser.add_argument("-s", "--sample", type=int, default=10)
    parser.add_argument("-t", "--threshold", type=float, default=0.8)
    parser.add_argument("-v", "--video_threshold", type=float, default=0.6)
    args = parser.parse_args()

    label, confidence = predict_ai_video(
        args.input, args.model, args.sample, args.threshold, args.video_threshold
    )
    print(f"[RESULT] AI Video Prediction: {label} ({confidence}%)")
