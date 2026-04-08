# ============================================================
# src/app.py
# Spikeball coaching tool — bird's eye view
# Usage: streamlit run src/app.py
# ============================================================

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()

# ── Roboflow config ───────────────────────────────────────
API_KEY  = os.getenv("ROBOFLOW_API_KEY")
MODEL_ID = "roundnet-vision/5"

client = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key=API_KEY
)

# ── Page config ───────────────────────────────────────────
st.set_page_config(page_title="Spikeball Vision", layout="wide")
st.title("🏐 Spikeball Coaching Tool")
st.markdown("Upload a video to see a bird's eye view of player positions.")

# ── Session state init ────────────────────────────────────
for k, v in {
    "frame_idx": 0,
    "paused": True,
    "locked_net": None,
    "locked_net_area": 0,
    "tmp_path": None,
    "total_frames": 0,
    "last_players": [],  # tracks last known player states (feet_x, feet_y, area)
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── File upload ───────────────────────────────────────────
uploaded_file = st.file_uploader("Upload a spikeball video", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    if st.session_state.tmp_path is None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            st.session_state.tmp_path = tmp.name
        cap = cv2.VideoCapture(st.session_state.tmp_path)
        st.session_state.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

    total_frames = st.session_state.total_frames
    SAMPLE_EVERY = st.slider("Sample every N frames", 1, 30, 10)
    step = st.number_input("Jump N frames", min_value=1, max_value=500, value=SAMPLE_EVERY)

    # ── Court constants ───────────────────────────────────
    COURT_W, COURT_H = 400, 400
    MARGIN = 60
    CANVAS_W = COURT_W + MARGIN * 2
    CANVAS_H = COURT_H + MARGIN * 2
    CENTER = (CANVAS_W // 2, CANVAS_H // 2)
    MAX_DIST = 0.15

    # ── Process current frame ─────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Video")
        original_placeholder = st.empty()
    with col2:
        st.subheader("Bird's Eye View")
        bev_placeholder = st.empty()

    def process_frame(frame_number):
        cap = cv2.VideoCapture(st.session_state.tmp_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = client.infer(frame_rgb, model_id=MODEL_ID)
        predictions = results.get("predictions", [])

        annotated = frame_rgb.copy()
        h, w = annotated.shape[:2]
        player_centers = []

        for pred in predictions:
            if pred["confidence"] < 0.3:
                continue
            x, y, bw, bh = pred["x"], pred["y"], pred["width"], pred["height"]
            cls, conf = pred["class"], pred["confidence"]

            x1, y1 = int(x - bw / 2), int(y - bh / 2)
            x2, y2 = int(x + bw / 2), int(y + bh / 2)
            color = (0, 255, 0) if cls == "player" else (255, 165, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"{cls} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if cls == "player":
                if bh < h * 0.08:  # very low threshold
                    continue
                feet_x = x / w
                feet_y = (y + bh / 2) / h
                area = bw * bh
                player_centers.append((feet_x, feet_y, area))
            elif cls == "net":
                area = bw * bh
                if st.session_state.locked_net is None or area > st.session_state.locked_net_area:
                    st.session_state.locked_net = (x / w, (y + bh / 2) / h)  # bottom-center
                    st.session_state.locked_net_area = area

        # Top 4 by bounding box area (largest = closest)
        player_centers = sorted(player_centers, key=lambda p: p[2], reverse=True)[:4]

        # Always keep top 4 by bounding box area (largest = closest)
        # This ensures closer players always replace distant ones
        st.session_state.last_players = player_centers
        stable_players = player_centers

        original_placeholder.image(annotated, use_container_width=True)

        court = np.ones((CANVAS_H, CANVAS_W, 3), dtype=np.uint8) * 34
        cv2.circle(court, CENTER, COURT_W // 2 - 10, (255, 255, 255), 2)
        cv2.circle(court, CENTER, 14, (255, 165, 0), -1)
        cv2.putText(court, "net", (CENTER[0] - 12, CENTER[1] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)

        net_nx = st.session_state.locked_net[0] if st.session_state.locked_net else 0.5
        net_ny = st.session_state.locked_net[1] if st.session_state.locked_net else 0.5

        for i, (px, py, _) in enumerate(player_centers):
            bx = int(CENTER[0] + (px - net_nx) * COURT_W)
            by = int(CENTER[1] + (py - net_ny) * COURT_H)
            bx = max(MARGIN, min(CANVAS_W - MARGIN, bx))
            by = max(MARGIN, min(CANVAS_H - MARGIN, by))
            cv2.circle(court, (bx, by), 10, (0, 200, 255), -1)
            cv2.putText(court, f"P{i+1}", (bx - 8, by - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)

        bev_placeholder.image(court, use_container_width=True)

    process_frame(st.session_state.frame_idx)

    # ── Frame scrubber ────────────────────────────────────
    st.slider("Frame", 0, total_frames - 1, st.session_state.frame_idx, key="scrubber")

    # ── Controls ──────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if st.button("⏮ Restart"):
            st.session_state.frame_idx = 0
            st.session_state.locked_net = None
            st.session_state.locked_net_area = 0
            st.session_state.paused = True
            st.rerun()
    with c2:
        if st.button("← Prev"):
            st.session_state.frame_idx = max(st.session_state.frame_idx - int(step), 0)
            st.session_state.paused = True
            st.rerun()
    with c3:
        if st.button("⏸ Pause" if not st.session_state.paused else "▶ Resume"):
            st.session_state.paused = not st.session_state.paused
            st.rerun()
    with c4:
        if st.button("Next →"):
            st.session_state.frame_idx = min(st.session_state.frame_idx + int(step), total_frames - 1)
            st.session_state.paused = True
            st.rerun()
    with c5:
        if st.button("⏭ End"):
            st.session_state.frame_idx = total_frames - 1
            st.session_state.paused = True
            st.rerun()

    # ── Net not found warning ─────────────────────────────
    if st.session_state.frame_idx >= total_frames - 1 and st.session_state.locked_net is None:
        st.error("⚠️ No net was detected in this video. Try a clip where the net is clearly visible, or adjust the camera angle.")

    # ── Auto advance when playing ─────────────────────────
    if not st.session_state.paused:
        next_frame = st.session_state.frame_idx + SAMPLE_EVERY
        if next_frame < total_frames:
            st.session_state.frame_idx = next_frame
            st.rerun()
        else:
            st.session_state.paused = True