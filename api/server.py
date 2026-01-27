from fastapi import FastAPI, UploadFile, File
import shutil
import os
from detectors.decision_engine import decide

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.post("/detect/")
async def detect(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    ext = file.filename.split(".")[-1].lower()

    input_type = "video" if ext in ["mp4", "avi", "mov"] else "image"

    result = decide(file_path, input_type)

    return result
