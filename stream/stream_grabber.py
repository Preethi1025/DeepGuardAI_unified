import streamlink
import cv2
import tempfile
from detectors.detect_video import predict_video

MODEL_PATH = r"E:\DeepGuardUnified\models\efficientnet_b0_ffpp_c23.pth"



def grab_stream(url):
    print("[INFO] Connecting to stream...")
    streams = streamlink.streams(url)
    stream_url = streams["best"].url

    cap = cv2.VideoCapture(stream_url)

    temp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = temp_video.name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, 20.0, (640, 480))

    frames = 0
    while frames < 200:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        frames += 1

    cap.release()
    out.release()

    return predict_video(out_path, MODEL_PATH)
