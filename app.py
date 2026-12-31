import os
import time
import tempfile
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Smart Road Health Monitor (YOLO26)", layout="wide")

MODEL_PATH = os.path.join("models", "best.pt")


@st.cache_resource
def load_model(path):
    return YOLO(path)


def shadow_invariant_normalize(bgr_img):
    """Module 1: YCbCr Illumination Division + CLAHE"""
    ycrcb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    illumination = np.clip(cv2.GaussianBlur(y, (0, 0), sigmaX=35), 1, 255)
    y_shadow_free = cv2.divide(y, illumination, scale=128)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    y_enhanced = clahe.apply(y_shadow_free)
    return cv2.cvtColor(cv2.merge((y_enhanced, cr, cb)), cv2.COLOR_YCrCb2BGR)


def segment_pothole_inside_box(norm_bgr, box):
    """Modules 2 & 3: Median Filter + Otsu + Morphological Closing inside YOLO box"""
    x1, y1, x2, y2 = map(int, box)
    h, w = norm_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    roi = norm_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 5)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    pixel_area = int(np.count_nonzero(closed))
    return (x1, y1, x2, y2, closed), pixel_area


def grade_severity(damage_pct):
    if damage_pct == 0:
        return "Healthy Road", (0, 200, 0)
    elif damage_pct < 2.0:
        return "Minor Distress", (0, 215, 255)
    elif damage_pct < 6.0:
        return "Moderate Distress", (0, 140, 255)
    return "Severe Distress", (0, 0, 255)


def process_frame(frame_bgr, model, conf_thresh, use_shadow_norm=True):
    t0 = time.time()
    proc_img = shadow_invariant_normalize(frame_bgr) if use_shadow_norm else frame_bgr.copy()
    annotated = frame_bgr.copy()

    results = model.predict(proc_img, conf=conf_thresh, verbose=False)[0]
    total_damaged_pixels = 0
    pothole_count = 0

    if results.boxes is not None:
        for box in results.boxes:
            coords = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            pothole_count += 1

            seg_data, px_area = segment_pothole_inside_box(proc_img, coords)
            total_damaged_pixels += px_area

            x1, y1, x2, y2 = map(int, coords)

            # Overlay semi-transparent red segmentation mask inside the box
            if seg_data is not None:
                rx1, ry1, rx2, ry2, mask = seg_data
                overlay = annotated[ry1:ry2, rx1:rx2].copy()
                overlay[mask > 0] = (0, 0, 255)
                annotated[ry1:ry2, rx1:rx2] = cv2.addWeighted(
                    annotated[ry1:ry2, rx1:rx2], 0.65, overlay, 0.35, 0
                )

            # Draw bounding box & confidence
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"Pothole {conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    fps = 1.0 / max(time.time() - t0, 1e-6)
    road_pixels = frame_bgr.shape[0] * frame_bgr.shape[1] * 0.65
    damage_pct = (total_damaged_pixels / max(road_pixels, 1)) * 100.0
    severity_label, sev_color = grade_severity(damage_pct)

    # HUD overlay
    cv2.putText(
        annotated,
        f"FPS: {fps:.1f} | Potholes: {pothole_count} | {severity_label} ({damage_pct:.2f}%)",
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        sev_color,
        2,
    )

    return proc_img, annotated, pothole_count, damage_pct, severity_label, fps


# --- UI Layout ---
st.title("🛣️ Shadow-Invariant YOLO26 Pavement Distress Monitor")
st.caption("Real-Time Indian Road Health Inspection: YCbCr + CLAHE Normalization → YOLO26 Detection → Morphological Segmentation → Severity Grading")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at `{MODEL_PATH}`. Place your trained `best.pt` inside the `models/` folder.")
    st.stop()

model = load_model(MODEL_PATH)

st.sidebar.header("Settings")
mode = st.sidebar.radio("Input Source", ["Upload Road Image", "Upload Dashcam Video", "Live Webcam"])
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
use_norm = st.sidebar.checkbox("Enable Shadow-Invariant Normalization", value=True)

if mode == "Upload Road Image":
    uploaded = st.file_uploader("Upload an Indian road photo (.jpg, .png)", type=["jpg", "jpeg", "png"])
    if uploaded:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        norm_bgr, out_bgr, count, dmg_pct, severity, fps = process_frame(
            img_bgr, model, conf_thresh, use_norm
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Potholes Detected", count)
        c2.metric("Distress Area", f"{dmg_pct:.2f}%")
        c3.metric("Road Condition", severity)
        c4.metric("Inference Speed", f"{fps:.1f} FPS")

        col1, col2, col3 = st.columns(3)
        col1.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="1. Original Road Image", use_container_width=True)
        col2.image(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB), caption="2. Shadow-Invariant Normalized", use_container_width=True)
        col3.image(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), caption="3. YOLO26 + Morphological Segmentation", use_container_width=True)

elif mode == "Upload Dashcam Video":
    vid_file = st.file_uploader("Upload a road/dashcam video (.mp4, .avi)", type=["mp4", "avi", "mov"])
    if vid_file:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(vid_file.read())
        cap = cv2.VideoCapture(tfile.name)

        frame_slot = st.empty()
        stop_btn = st.button("Stop Video")

        while cap.isOpened() and not stop_btn:
            ret, frame = cap.read()
            if not ret:
                break
            _, out_bgr, _, _, _, _ = process_frame(frame, model, conf_thresh, use_norm)
            frame_slot.image(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        cap.release()

elif mode == "Live Webcam":
    run_cam = st.checkbox("Start Live Camera")
    frame_slot = st.empty()
    if run_cam:
        cap = cv2.VideoCapture(0)
        while run_cam and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                st.warning("Could not read from webcam.")
                break
            _, out_bgr, _, _, _, _ = process_frame(frame, model, conf_thresh, use_norm)
            frame_slot.image(cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        cap.release()