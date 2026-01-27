import torch
import argparse
from PIL import Image
import torchvision.transforms as transforms
from .model import get_model

# ======================
# PATH TO MODEL
# ======================
MODEL_PATH = r"E:\DeepGuardUnified\models\model_epoch_24.pth"

# ======================
# DEVICE
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# TRANSFORM (MUST MATCH TRAINING)
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# LOAD MODEL
# ======================
def load_model():
    print("[INFO] Loading AI Image Model...")

    model = get_model(device)

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    # Support multiple save formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    print("[INFO] AI Image Model Loaded Successfully")
    return model

# ======================
# PREDICT
# ======================
def predict_image(image_path):
    model = load_model()

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)

        # HuggingFace compatibility
        if hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs

        probs = torch.softmax(logits, dim=1)[0]

    real_prob = probs[0].item()
    ai_prob = probs[1].item()

    label = "AI" if ai_prob > real_prob else "REAL"
    confidence = round(max(real_prob, ai_prob) * 100, 2)

    # Terminal output (keep this)
    print(f"[RESULT] Image Prediction: {label} ({confidence}%)")

    # STREAMLIT NEEDS THIS
    return label, confidence


# ======================
# CLI
# ======================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", required=True)
    args = parser.parse_args()

    predict_image(args.image)
