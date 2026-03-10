"""
Hand Palm Detection → Auto Video Player
========================================
Detects an open hand palm using MediaPipe for a constant 2 seconds,
then automatically plays the specified video file using OpenCV.

Controls:
  - Press 'q' to quit at any time
  - Press 'r' to restart detection after video ends
"""

import cv2
import mediapipe as mp
import time
import sys
import os
import numpy as np
import math
import subprocess

VIDEO_PATH = "" # Put the video path here
DETECTION_HOLD_SECONDS = 2.0  # How long palm must be held to trigger video
CAMERA_INDEX = 1             # Change to 0 or 2 if needed
WINDOW_NAME = "Hand Palm Scanner"

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


def is_open_palm(hand_landmarks):
    """
    Check if the detected hand is an open palm by verifying that
    all fingers are extended (finger tip is above finger PIP joint).
    """
    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP,
    ]
    pips = [
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP,
    ]

    landmarks = hand_landmarks.landmark

    # Check 4 fingers (index to pinky): tip should be above PIP (lower y = higher on screen)
    fingers_extended = 0
    for tip_id, pip_id in zip(tips, pips):
        if landmarks[tip_id].y < landmarks[pip_id].y:
            fingers_extended += 1

    # Check thumb: tip should be farther from palm center than thumb IP
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    thumb_ip = landmarks[mp_hands.HandLandmark.THUMB_IP]
    wrist = landmarks[mp_hands.HandLandmark.WRIST]

    thumb_tip_dist = math.sqrt((thumb_tip.x - wrist.x) ** 2 + (thumb_tip.y - wrist.y) ** 2)
    thumb_ip_dist = math.sqrt((thumb_ip.x - wrist.x) ** 2 + (thumb_ip.y - wrist.y) ** 2)

    if thumb_tip_dist > thumb_ip_dist:
        fingers_extended += 1

    # All 5 fingers must be extended for an open palm
    return fingers_extended >= 4


def draw_scanning_overlay(frame, progress, palm_detected):
    """
    Draw a futuristic scanning overlay on the frame.
    - progress: float from 0.0 to 1.0 (detection progress)
    - palm_detected: bool
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    if palm_detected:
        pulse = int(20 + 15 * math.sin(time.time() * 5))
        green_overlay = np.zeros_like(frame)
        green_overlay[:, :, 1] = pulse
        cv2.addWeighted(green_overlay, 0.3, overlay, 1.0, 0, overlay)

        bar_height = 8
        bar_y = h - 40
        bar_x_start = int(w * 0.15)
        bar_x_end = int(w * 0.85)
        bar_width = bar_x_end - bar_x_start

        cv2.rectangle(overlay, (bar_x_start, bar_y),
                      (bar_x_end, bar_y + bar_height), (50, 50, 50), -1)

        fill_end = bar_x_start + int(bar_width * progress)
        color_r = int(0)
        color_g = int(255 * (1 - progress * 0.3))
        color_b = int(255 * progress)
        cv2.rectangle(overlay, (bar_x_start, bar_y),
                      (fill_end, bar_y + bar_height), (color_b, color_g, color_r), -1)

        cv2.rectangle(overlay, (bar_x_start, bar_y),
                      (bar_x_end, bar_y + bar_height), (0, 255, 200), 1)

        center_x, center_y = w // 2, h // 2
        radius = int(min(w, h) * 0.25)
        angle = int(time.time() * 200) % 360

        cv2.ellipse(overlay, (center_x, center_y), (radius, radius),
                    angle, 0, 60, (0, 255, 200), 2)
        cv2.ellipse(overlay, (center_x, center_y), (radius, radius),
                    angle + 180, 0, 60, (0, 255, 200), 2)

        inner_radius = int(radius * 0.85)
        cv2.ellipse(overlay, (center_x, center_y), (inner_radius, inner_radius),
                    -angle, 0, 90, (0, 200, 150), 1)

        bracket_len = 30
        bracket_color = (0, 255, 200)
        corners = [
            (center_x - radius, center_y - radius),
            (center_x + radius, center_y - radius),
            (center_x - radius, center_y + radius),
            (center_x + radius, center_y + radius),
        ]
        for i, (cx, cy) in enumerate(corners):
            dx = 1 if i % 2 == 0 else -1
            dy = 1 if i < 2 else -1
            cv2.line(overlay, (cx, cy), (cx + dx * bracket_len, cy), bracket_color, 2)
            cv2.line(overlay, (cx, cy), (cx, cy + dy * bracket_len), bracket_color, 2)

        percent = int(progress * 100)
        status_text = f"SCANNING... {percent}%"
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = bar_y - 15

        cv2.putText(overlay, status_text, (text_x + 1, text_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(overlay, status_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)

    else:
        instruction = "SHOW YOUR OPEN PALM TO START"
        text_size = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 30

        if int(time.time() * 2) % 2 == 0:
            cv2.putText(overlay, instruction, (text_x + 1, text_y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(overlay, instruction, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.putText(overlay, "PALM SCANNER v1.0", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 180), 1)

    status = "PALM DETECTED" if palm_detected else "SEARCHING..."
    status_color = (0, 255, 100) if palm_detected else (0, 150, 255)
    cv2.putText(overlay, status, (w - 200, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

    return overlay


def get_screen_size():
    """Get the screen resolution on macOS."""
    try:
        output = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"], text=True
        )
        for line in output.split("\n"):
            if "Resolution" in line:
                # e.g. "Resolution: 2560 x 1600 Retina"
                parts = line.split(":")
                if len(parts) >= 2:
                    res = parts[1].strip().split(" ")
                    w = int(res[0])
                    h = int(res[2])
                    return w, h
    except Exception:
        pass
    return 1440, 900  # Fallback


def set_fullscreen():
    """Set the window to fullscreen mode."""
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def play_video(video_path):
    """
    Play the video file in fullscreen using OpenCV.
    Returns True if user wants to restart, False to quit.
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] Video file not found: {video_path}")
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return False

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = int(1000 / fps)
    screen_w, screen_h = get_screen_size()

    set_fullscreen()

    print("\n[VIDEO] Playing video in fullscreen... Press 'q' to quit, 'r' to restart detection.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (screen_w, screen_h))
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(delay) & 0xFF

        if key == ord('q'):
            cap.release()
            return False
        elif key == ord('r'):
            cap.release()
            return True

    cap.release()

    end_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    text1 = "VIDEO COMPLETE"
    text2 = "Press 'r' to restart  |  Press 'q' to quit"
    t1_size = cv2.getTextSize(text1, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3)[0]
    t2_size = cv2.getTextSize(text2, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
    cv2.putText(end_frame, text1, ((screen_w - t1_size[0]) // 2, screen_h // 2 - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 200), 3)
    cv2.putText(end_frame, text2, ((screen_w - t2_size[0]) // 2, screen_h // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    cv2.imshow(WINDOW_NAME, end_frame)

    while True:
        key = cv2.waitKey(100) & 0xFF
        if key == ord('q'):
            return False
        elif key == ord('r'):
            return True


def run_palm_detection():
    """
    Main detection loop. Detects open palm for DETECTION_HOLD_SECONDS,
    then plays the video.
    Returns True to restart, False to quit.
    """
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera (index {CAMERA_INDEX})")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detection_start_time = None

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        print("\n" + "=" * 50)
        print("  PALM SCANNER - Show your open palm!")
        print("  Hold for 2 seconds to launch video.")
        print("  Press 'q' to quit.")
        print("=" * 50 + "\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read from camera.")
                break

            frame = cv2.flip(frame, 1)

            # Convert BGR → RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            palm_detected = False

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    if is_open_palm(hand_landmarks):
                        palm_detected = True
                        break

            if palm_detected:
                if detection_start_time is None:
                    detection_start_time = time.time()
                    print("[DETECT] Palm detected! Hold steady...")

                elapsed = time.time() - detection_start_time
                progress = min(elapsed / DETECTION_HOLD_SECONDS, 1.0)

                if elapsed >= DETECTION_HOLD_SECONDS:
                    print("[SUCCESS] Palm held for 2 seconds! Launching video...")
                    cap.release()

                    screen_w, screen_h = get_screen_size()
                    set_fullscreen()
                    auth_frame = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
                    t1 = "PALM AUTHENTICATED"
                    t2 = "Launching Video..."
                    t1s = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 3)[0]
                    t2s = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
                    cv2.putText(auth_frame, t1, ((screen_w - t1s[0]) // 2, screen_h // 2 - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 100), 3)
                    cv2.putText(auth_frame, t2, ((screen_w - t2s[0]) // 2, screen_h // 2 + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 180), 2)
                    cv2.imshow(WINDOW_NAME, auth_frame)
                    cv2.waitKey(1500)

                    return play_video(VIDEO_PATH)
            else:
                if detection_start_time is not None:
                    print("[LOST] Palm lost. Resetting timer.")
                detection_start_time = None
                progress = 0.0

            display = draw_scanning_overlay(frame, progress, palm_detected)
            cv2.imshow(WINDOW_NAME, display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                cap.release()
                return False

    cap.release()
    return False


def main():
    """Entry point."""
    if not os.path.exists(VIDEO_PATH):
        print(f"[WARNING] Video file not found at:\n  {VIDEO_PATH}")
        print("The video will fail to play. Please check the path.")

    restart = True
    while restart:
        restart = run_palm_detection()

    cv2.destroyAllWindows()
    print("\n[EXIT] Palm Scanner closed. Goodbye!")


if __name__ == "__main__":
    main()
