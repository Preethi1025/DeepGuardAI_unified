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
# GLOBAL MODEL CACHE
# ======================
model = None

# ======================
# LOAD MODEL
# ======================
def load_model(model_path):
    global model
    if model is None:
        print("[INFO] Loading Deepfake Model...")

        model = get_model(device)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        checkpoint = torch.load(model_path, map_location=device)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Remove "module." prefix if trained with DataParallel
        clean_state = {}
        for k, v in state_dict.items():
            clean_state[k.replace("module.", "")] = v

        model.load_state_dict(clean_state, strict=False)
        model.to(device)
        model.eval()

        print("[INFO] Model Loaded Successfully")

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
# VIDEO PREDICT
# ======================
def predict_video(video_path, model_path, frame_sample_rate=5, debug=False):
    model = load_model(model_path)

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)

    total_fake = 0
    total_real = 0
    frames = 0
    processed = 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Total Frames: {total_frames}")
    print(f"[INFO] Sampling every {frame_sample_rate} frames")

    with tqdm(total=total_frames, desc="Analyzing Frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames += 1
            pbar.update(1)

            # Frame sampling
            if frames % frame_sample_rate != 0:
                continue

            processed += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = transform(rgb).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor)

                # HuggingFace / Torch compatibility
                if hasattr(output, "logits"):
                    logits = output.logits
                else:
                    logits = output

                probs = F.softmax(logits, dim=1)[0]

                fake_prob = probs[0].item()
                real_prob = probs[1].item()

                if debug and processed <= 10:
                    print(f"[DEBUG] Frame {processed} | REAL={real_prob:.4f} FAKE={fake_prob:.4f}")

                pred = 1 if real_prob > fake_prob else 0

            if pred == 0:
                total_fake += 1
            else:
                total_real += 1

    cap.release()

    if processed == 0:
        return "ERROR", 0

    fake_ratio = total_fake / processed
    real_ratio = total_real / processed

    label = "FAKE" if fake_ratio > real_ratio else "REAL"
    confidence = max(fake_ratio, real_ratio) * 100

    return label, round(confidence, 2)

# ======================
# FACE-LEVEL PREDICTION
# ======================
def predict_deepfake_face(face_img):
    """
    Input: face_img → BGR numpy array of cropped face
    Output: (label, confidence)
    """
    model = load_model(r"E:\DeepGuardUnified\models\efficientnet_b0_ffpp_c23.pth")
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    input_tensor = transform(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        if hasattr(output, "logits"):
            logits = output.logits
        else:
            logits = output
        probs = F.softmax(logits, dim=1)[0]
        fake_prob = probs[0].item()
        real_prob = probs[1].item()
        label = "FAKE" if fake_prob > real_prob else "REAL"
        confidence = max(fake_prob, real_prob) * 100
    return label, round(confidence, 2)

# ======================
# CLI
# ======================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True, help="Path to input video")
    parser.add_argument(
        "-m", "--model",
        default=r"E:\DeepGuardUnified\models\efficientnet_b0_ffpp_c23.pth",
        help="Path to trained model"
    )
    parser.add_argument("-s", "--sample", type=int, default=5, help="Frame sample rate")
    parser.add_argument("-d", "--debug", action="store_true", help="Print debug for frames")
    args = parser.parse_args()

    label, confidence = predict_video(args.input, args.model, args.sample, args.debug)
    print(f"[RESULT] Video Prediction: {label} ({confidence}%)")
