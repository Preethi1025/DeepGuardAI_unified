import os
import subprocess
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ==========================
# PATHS
# ==========================
DATASET_DIR = "evaluation_videos"          # Folder containing 'real', 'fake', 'ai' subfolders
DEEPFAKE_SCRIPT = "detectors/detect_video.py"  # Deepfake detection script
AI_SCRIPT = "detectors/detect_ai_video.py"     # AI-generated video detection
PYTHON =  r"E:\DeepGuardUnified\.venv\Scripts\python.exe"                            # or "python3"

OUTPUT_DIR = "evaluation_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# DETECTOR FUNCTION
# ==========================
def run_detector(script, video_path):
    """Run a detection script on a video and return the predicted label."""
    cmd = [PYTHON, script, "-i", video_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Combine stdout and stderr, normalize lowercase
    output = (result.stdout + result.stderr).strip()
    print(f"Raw detector output for {os.path.basename(video_path)}:\n{output}\n")
    
    # Parse [RESULT] line
    for line in output.splitlines():
        if "[RESULT]" in line.upper():
            try:
                # Extract label after the colon
                label = line.split(":")[-1].strip().upper()
                if label in ["REAL", "FAKE", "AI"]:
                    return label
            except:
                pass

    # Fallback: check keywords anywhere in output
    low = output.lower()
    if "real" in low:
        return "REAL"
    elif "fake" in low:
        return "FAKE"
    elif "ai" in low:
        return "AI"
    else:
        return "UNCERTAIN"

# ==========================
# EVALUATION
# ==========================
video_extensions = [".mp4", ".avi", ".mov"]
y_true, y_pred = [], []
rows = []

for label in ["real", "fake", "ai"]:
    folder = os.path.join(DATASET_DIR, label)

    if not os.path.exists(folder):
        print(f"Warning: Folder not found -> {folder}")
        continue

    for file in os.listdir(folder):
        if not any(file.lower().endswith(ext) for ext in video_extensions):
            continue

        path = os.path.join(folder, file)
        print(f"Processing: {path}")

        # Choose detector
        if label == "ai":
            pred = run_detector(AI_SCRIPT, path)
        else:
            pred = run_detector(DEEPFAKE_SCRIPT, path)

        y_true.append(label.upper())
        y_pred.append(pred)

        rows.append({
            "video": file,
            "true_label": label.upper(),
            "predicted_label": pred
        })

# ==========================
# SAVE CSV REPORT
# ==========================
df = pd.DataFrame(rows)
csv_path = os.path.join(OUTPUT_DIR, "evaluation_report.csv")
df.to_csv(csv_path, index=False)
print(f"\n✅ Evaluation report saved: {csv_path}")

# ==========================
# CONFUSION MATRIX
# ==========================
labels = ["REAL", "FAKE", "AI", "UNCERTAIN"]
cm = confusion_matrix(y_true, y_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Video Classification Confusion Matrix")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.show()
print(f"✅ Confusion matrix saved to {OUTPUT_DIR}")

# ==========================
# PER-CLASS ACCURACY
# ==========================
acc = {}
for lbl in labels:
    total = sum(df.true_label == lbl)
    correct = sum((df.true_label == lbl) & (df.predicted_label == lbl))
    acc[lbl] = correct / total if total > 0 else 0
    print(f"{lbl}: {correct}/{total} correct -> {acc[lbl]*100:.2f}%")

plt.figure(figsize=(6, 4))
plt.bar(acc.keys(), acc.values(), color=['green', 'red', 'blue', 'gray'])
plt.ylim(0, 1)
plt.title("Per-Class Accuracy")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_bar.png"))
plt.show()
print(f"✅ Accuracy bar chart saved to {OUTPUT_DIR}")

# ==========================
# OVERALL ACCURACY
# ==========================
overall = sum(df.true_label == df.predicted_label) / len(df) if len(df) > 0 else 0
print("\n==========================")
print(f"OVERALL VIDEO-LEVEL ACCURACY: {overall*100:.2f}%")
print("==========================")
