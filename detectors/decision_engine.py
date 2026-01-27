from detectors.detect_image import predict_image
from detectors.detect_video import predict_video

# Absolute paths to your models
DEEPFAKE_MODEL_PATH = r"E:\DeepGuardUnified\models\efficientnet_b0_ffpp_c23.pth"
AI_IMAGE_MODEL_PATH = r"E:\DeepGuardUnified\models\model_epoch_24.pth"


def decide(input_path, input_type="image"):
    if input_type == "image":
        label, confidence = predict_image(input_path, AI_IMAGE_MODEL_PATH)
        return {
            "type": "image",
            "label": label,
            "confidence": confidence
        }

    elif input_type == "video":
        label, confidence = predict_video(
            input_path,
            DEEPFAKE_MODEL_PATH
        )
        return {
            "type": "video",
            "label": label,
            "confidence": confidence
        }

    else:
        return {"error": "Unknown input type"}
