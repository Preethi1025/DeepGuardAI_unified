# 🚀 DeepGuard AI - Unified System

DeepGuard AI is a real-time detection system designed to identify AI-generated and real media using advanced deep learning models.

---

## 📥 Model Setup (IMPORTANT)

The required model files are **not included in this repository** due to their large size.

👉 Download the models from Google Drive:  
📥 **Download Models Here:**  
https://drive.google.com/drive/folders/1VKIb_NgvUprG5SgfOT-fjYldYaS7msQv

---

## 📁 Folder Structure for Models

After downloading, place the `models` folder inside the `detectors` directory as shown below:
DeepGuardUnified/
│
├── detectors/
│ ├── models/ ← 📌 Place downloaded models here
│ ├── ai_image/
│ ├── deepfake/
│ └── ...
│
├── api/
├── main.py
└── ...


---

## ⚙️ Installation

Install all required dependencies before running the project.

```bash
pip install torch numpy opencv-python fastapi uvicorn
```

Run the Project

Use the following command to start the server:

python -m uvicorn api.server:app --reload
