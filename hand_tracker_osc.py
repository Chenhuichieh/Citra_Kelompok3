"""Real-time 5-fingertip hand tracking & gesture OSC sender for TouchDesigner.

Uses MediaPipe Tasks HandLandmarker (compatible with mediapipe 1.x),
tracks (x, y, z) coordinates of all 5 fingertips, applies Exponential Moving
Average (EMA) smoothing, computes scale-invariant hand openness (fist vs. open palm),
and streams data via OSC to TouchDesigner.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from pythonosc.udp_client import SimpleUDPClient

from filters.image_filters import FilterChain
from filters.one_euro_filter import OneEuroFilter3D

# OSC configuration (matches TouchDesigner OSC In CHOP default setup)
OSC_IP = "127.0.0.1"
OSC_PORT = 7000

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# MediaPipe landmark indices
WRIST_IDX = 0
PALM_CENTER_IDX = 9  # Middle finger MCP (stable palm reference)
FINGERTIP_INDICES: Dict[str, int] = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

# Standard 21-landmark hand skeleton connections for OpenCV debug rendering
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky + palm
]

# EMA smoothing factor: lower = smoother but more lag, higher = more responsive
EMA_ALPHA_POS = 0.35
EMA_ALPHA_OPENNESS = 0.25

# One Euro Filter parameters (adaptive smoothing alternative for position)
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.05

# Scale-invariant ratio bounds for openness normalization (tip-to-wrist / palm_size)
OPEN_RATIO_MIN = 1.05   # Closed fist threshold
OPEN_RATIO_MAX = 1.85   # Wide open 5 fingers threshold


@dataclass
class FingerState:
    x: float = 0.5
    y: float = 0.5
    z: float = 0.0


def apply_clahe_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Enhance low-light contrast using CLAHE on the L-channel in LAB space."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def ema(prev: float, curr: float, alpha: float) -> float:
    return alpha * curr + (1.0 - alpha) * prev


def reset_position_filters(
    smoothed_fingers: Dict[str, FingerState],
    euro_filters: Dict[str, OneEuroFilter3D],
) -> None:
    """Reset EMA dan One Euro state agar tidak ada lompatan nilai."""
    for name in FINGERTIP_INDICES:
        smoothed_fingers[name] = FingerState()
    for filt in euro_filters.values():
        filt.reset()


def compute_hand_openness(landmarks) -> float:
    """Return normalized hand openness in [0.0, 1.0] (0=fist, 1=wide open).

    Uses average fingertip-to-palm-center distance divided by palm size
    (wrist-to-middle-MCP) so the metric is invariant to camera distance.
    """
    wrist = np.array([landmarks[WRIST_IDX].x, landmarks[WRIST_IDX].y, landmarks[WRIST_IDX].z])
    palm = np.array([
        landmarks[PALM_CENTER_IDX].x,
        landmarks[PALM_CENTER_IDX].y,
        landmarks[PALM_CENTER_IDX].z,
    ])
    palm_size = float(np.linalg.norm(palm - wrist))
    if palm_size < 1e-5:
        return 0.5

    distances = []
    for idx in FINGERTIP_INDICES.values():
        tip = np.array([landmarks[idx].x, landmarks[idx].y, landmarks[idx].z])
        distances.append(float(np.linalg.norm(tip - wrist)))

    avg_ratio = float(np.mean(distances)) / palm_size
    normalized = (avg_ratio - OPEN_RATIO_MIN) / (OPEN_RATIO_MAX - OPEN_RATIO_MIN)
    return float(np.clip(normalized, 0.0, 1.0))


def classify_state(openness: float) -> Tuple[int, str]:
    if openness >= 0.65:
        return 2, "OPEN PALM (Expand + Audio)"
    if openness <= 0.30:
        return -1, "FIST (Dim Visual)"
    return 1, "NEUTRAL (Paint)"


def draw_hand_skeleton(frame: np.ndarray, landmarks) -> None:
    h, w, _ = frame.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (130, 180, 210), 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (220, 240, 255), -1)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model hand_landmarker.task tidak ditemukan di: {MODEL_PATH}"
        )

    client = SimpleUDPClient(OSC_IP, OSC_PORT)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError("Webcam tidak ditemukan atau sedang dipakai aplikasi lain.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.60,
        min_tracking_confidence=0.60,
    )

    smoothed_fingers: Dict[str, FingerState] = {name: FingerState() for name in FINGERTIP_INDICES}
    euro_filters: Dict[str, OneEuroFilter3D] = {
        name: OneEuroFilter3D(min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA)
        for name in FINGERTIP_INDICES
    }
    smoothed_openness = 0.5
    use_clahe = False
    use_one_euro = False
    chain = FilterChain()
    prev_time = time.perf_counter()
    start_ms = int(time.monotonic() * 1000)
    last_ts_ms = -1

    print(f"OSC streaming aktif -> {OSC_IP}:{OSC_PORT}")
    print(
        "Tombol: 'c' CLAHE | 'o' EMA/One Euro | 'g' Gamma | 'b' Denoise | "
        "'s' Sharpen | 'q'/'ESC' keluar."
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Mirror image so movement feels natural on screen
            frame = cv2.flip(frame, 1)
            frame = chain.apply(frame)
            proc_frame = apply_clahe_bgr(frame) if use_clahe else frame
            rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = int(time.monotonic() * 1000) - start_ms
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms
            t_sec = ts_ms / 1000.0

            results = landmarker.detect_for_video(mp_image, ts_ms)

            detected = 0
            state_code = 0
            state_label = "NO HAND"

            if results.hand_landmarks:
                detected = 1
                lms = results.hand_landmarks[0]

                raw_openness = compute_hand_openness(lms)
                smoothed_openness = ema(smoothed_openness, raw_openness, EMA_ALPHA_OPENNESS)
                state_code, state_label = classify_state(smoothed_openness)

                h, w, _ = frame.shape
                draw_hand_skeleton(frame, lms)

                for name, idx in FINGERTIP_INDICES.items():
                    lm = lms[idx]
                    # Invert Y so 0.0 is bottom and 1.0 is top (matches TouchDesigner UV)
                    target_x = float(np.clip(lm.x, 0.0, 1.0))
                    target_y = float(np.clip(1.0 - lm.y, 0.0, 1.0))
                    target_z = float(lm.z)

                    st = smoothed_fingers[name]
                    if use_one_euro:
                        st.x, st.y, st.z = euro_filters[name](
                            [target_x, target_y, target_z], t_sec
                        )
                    else:
                        st.x = ema(st.x, target_x, EMA_ALPHA_POS)
                        st.y = ema(st.y, target_y, EMA_ALPHA_POS)
                        st.z = ema(st.z, target_z, EMA_ALPHA_POS)

                    client.send_message(f"/finger/{name}", [st.x, st.y, st.z])

                    # Draw fingertip marker on debug preview
                    px, py = int(st.x * w), int((1.0 - st.y) * h)
                    cv2.circle(frame, (px, py), 10, (180, 230, 160), -1)
                    cv2.putText(
                        frame,
                        name,
                        (px + 12, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
            else:
                for filt in euro_filters.values():
                    filt.reset()

            client.send_message("/hand/detected", detected)
            client.send_message("/hand/openness", float(smoothed_openness))
            client.send_message("/hand/state", state_code)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # HUD overlay
            smoothing_label = "One Euro" if use_one_euro else "EMA"
            cv2.rectangle(frame, (12, 12), (520, 178), (20, 24, 30), -1)
            cv2.putText(frame, f"FPS: {fps:.1f} | CLAHE: {'ON' if use_clahe else 'OFF'}", (24, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"State: {state_label}", (24, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 240, 190), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Openness: {smoothed_openness:.2f}", (24, 98),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 225, 170), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Smoothing: {smoothing_label}", (24, 128),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 230, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, chain.status(), (24, 158),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 230), 1, cv2.LINE_AA)

            cv2.imshow("Sensory AirBrush - Hand Tracker (OSC)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                use_clahe = not use_clahe
            elif key == ord("o"):
                use_one_euro = not use_one_euro
                reset_position_filters(smoothed_fingers, euro_filters)
            else:
                chain.handle_key(key)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
