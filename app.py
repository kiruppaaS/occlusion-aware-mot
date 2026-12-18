import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Occlusion-Aware Multi-Object Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Occlusion-Aware Multi-Object Tracking")
st.caption("Multi-object detection, tracking IDs and an experimental expected-detection-probability estimate")

st.info(
    "Research note: this application uses YOLO + ByteTrack as its tracking baseline "
    "and a Monte Carlo bounding-box visibility approximation for the displayed PoD. "
    "It is not the exact MBM-PRO / reduced-Palm implementation from the research paper."
)

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)

def box_area(box):
    return max(1.0, box[2] - box[0]) * max(1.0, box[3] - box[1])

def expected_pod_mc(box, other_boxes, samples=20, base_pd=0.90, seed=7):
    """
    Experimental visibility approximation:
    jitter the target box, estimate the fraction covered by other boxes,
    and average base_pd * visible_fraction.

    This is NOT the paper's reduced-Palm expectation. It is a practical
    visualization proxy for a student website prototype.
    """
    rng = np.random.default_rng(seed)
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(2.0, x2 - x1)
    h = max(2.0, y2 - y1)
    values = []

    for _ in range(samples):
        dx = rng.normal(0, 0.025 * w)
        dy = rng.normal(0, 0.025 * h)
        scale = max(0.85, min(1.15, rng.normal(1.0, 0.025)))
        cx = (x1 + x2) / 2 + dx
        cy = (y1 + y2) / 2 + dy
        sw, sh = w * scale, h * scale
        jittered = [cx - sw/2, cy - sh/2, cx + sw/2, cy + sh/2]

        covered = 0.0
        for other in other_boxes:
            covered += intersection_area(jittered, other)

        # Clamp because overlapping occluders can otherwise be double-counted.
        occlusion = min(1.0, covered / box_area(jittered))
        visible_fraction = 1.0 - occlusion
        values.append(base_pd * visible_fraction)

    return float(np.mean(values))

def extract_detections(result):
    boxes = []
    if result.boxes is None or len(result.boxes) == 0:
        return boxes

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    ids = result.boxes.id
    ids = ids.cpu().numpy().astype(int) if ids is not None else [-1] * len(xyxy)

    for box, conf, cls_id, track_id in zip(xyxy, confs, classes, ids):
        boxes.append({
            "box": box.astype(float),
            "confidence": float(conf),
            "class_id": int(cls_id),
            "track_id": int(track_id)
        })
    return boxes

uploaded = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"],
    help="Choose a short video containing people, vehicles or other moving objects."
)

with st.sidebar:
    st.header("Tracking settings")
    model_name = st.selectbox("YOLO model", ["yolo11n.pt", "yolov8n.pt"], index=0)
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    base_pd = st.slider("Base detection probability", 0.10, 1.00, 0.90, 0.05)
    mc_samples = st.slider("Monte Carlo samples", 5, 60, 20, 5)
    max_frames = st.number_input("Maximum frames (0 = entire video)", min_value=0, value=0, step=100)

if uploaded is not None:
    st.video(uploaded)

    if st.button("▶ Run object detection and tracking", type="primary"):
        progress = st.progress(0)
        status = st.empty()

        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded.getbuffer())
            input_path = tmp_in.name

        output_path = str(Path(tempfile.gettempdir()) / "occlusion_aware_tracking_output.mp4")
        csv_path = str(Path(tempfile.gettempdir()) / "tracking_results.csv")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            st.error("Could not open this video. Try another MP4 or AVI file.")
            os.unlink(input_path)
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames > 0:
            total_to_process = min(total_frames, int(max_frames))
        else:
            total_to_process = total_frames

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        try:
            model = load_model(model_name)
            rows = []
            frame_index = 0
            unique_ids = set()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames > 0 and frame_index >= int(max_frames):
                    break

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=confidence,
                    verbose=False
                )[0]

                detections = extract_detections(result)
                all_boxes = [d["box"] for d in detections]
                annotated = frame.copy()

                for det in detections:
                    box = det["box"]
                    # Other detections form the approximate occluding set.
                    others = [b for b in all_boxes if not np.array_equal(b, box)]
                    pod = expected_pod_mc(
                        box, others, samples=mc_samples, base_pd=base_pd,
                        seed=frame_index + det["track_id"] + 100
                    )
                    occlusion_est = 1.0 - (pod / max(base_pd, 1e-6))
                    x1, y1, x2, y2 = [int(v) for v in box]
                    track_id = det["track_id"]
                    class_name = model.names.get(det["class_id"], str(det["class_id"]))
                    unique_ids.add(track_id) if track_id >= 0 else None

                    color = (40, 190, 80) if pod >= 0.55 * base_pd else (0, 165, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"ID {track_id} | {class_name} | EPoD {pod:.2f}"
                    cv2.putText(
                        annotated, label, (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2
                    )

                    rows.append({
                        "frame": frame_index,
                        "track_id": track_id,
                        "class": class_name,
                        "detector_confidence": round(det["confidence"], 4),
                        "estimated_expected_PoD": round(pod, 4),
                        "estimated_occlusion_ratio": round(occlusion_est, 4)
                    })

                writer.write(annotated)
                frame_index += 1

                if total_to_process > 0:
                    progress.progress(min(frame_index / total_to_process, 1.0))
                status.write(f"Processed frame {frame_index}")

            cap.release()
            writer.release()

            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)

            st.success("Video processing completed!")
            c1, c2, c3 = st.columns(3)
            c1.metric("Frames processed", frame_index)
            c2.metric("Unique tracked IDs", len([i for i in unique_ids if i >= 0]))
            c3.metric("Detection records", len(df))

            st.subheader("Processed video")
            st.video(output_path)

            with open(output_path, "rb") as f:
                st.download_button(
                    "⬇ Download tracked video",
                    data=f,
                    file_name="occlusion_aware_tracking.mp4",
                    mime="video/mp4"
                )

            with open(csv_path, "rb") as f:
                st.download_button(
                    "⬇ Download tracking CSV",
                    data=f,
                    file_name="tracking_results.csv",
                    mime="text/csv"
                )

            if not df.empty:
                st.subheader("Tracking analytics")
                left, right = st.columns(2)
                with left:
                    per_id = df[df.track_id >= 0].groupby("track_id").size().reset_index(name="detections")
                    if not per_id.empty:
                        st.plotly_chart(
                            px.bar(per_id, x="track_id", y="detections",
                                   title="Detections per tracking ID"),
                            use_container_width=True
                        )
                with right:
                    st.plotly_chart(
                        px.histogram(df, x="estimated_expected_PoD",
                                     title="Estimated expected PoD distribution"),
                        use_container_width=True
                    )
                st.dataframe(df.head(100), use_container_width=True)
            else:
                st.warning("No objects were detected. Try a clearer video or lower the confidence threshold.")

        except Exception as e:
            cap.release()
            writer.release()
            st.error(f"Processing failed: {e}")
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)

else:
    st.markdown("### How to use")
    st.markdown(
        "1. Upload a short video.\\n"
        "2. Adjust the tracking settings in the sidebar.\\n"
        "3. Click **Run object detection and tracking**.\\n"
        "4. View the annotated video and download the CSV results."
    )
