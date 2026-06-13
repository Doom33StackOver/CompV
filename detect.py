"""
Real-time hand and face detection using webcam.
Press 'q' to quit.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections

MODEL_DIR = Path(__file__).parent / "models"
FACE_MODEL = MODEL_DIR / "face_detector.tflite"
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"


def parse_args():
    parser = argparse.ArgumentParser(description="Detect hands and faces from webcam or video.")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index (e.g. 0) or path to a video file.",
    )
    parser.add_argument(
        "--no-hands",
        action="store_true",
        help="Disable hand detection.",
    )
    parser.add_argument(
        "--no-face",
        action="store_true",
        help="Disable face detection.",
    )
    return parser.parse_args()


def open_capture(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.", file=sys.stderr)
        sys.exit(1)
    return cap


def ensure_models():
    missing = [path for path in (FACE_MODEL, HAND_MODEL) if not path.exists()]
    if missing:
        print("Error: Missing model files:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        print(
            "Download models into the models/ folder. See README.md for details.",
            file=sys.stderr,
        )
        sys.exit(1)


def create_face_detector():
    options = vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        min_detection_confidence=0.5,
    )
    return vision.FaceDetector.create_from_options(options)


def create_hand_landmarker():
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def draw_faces(frame, face_result):
    if not face_result.detections:
        return 0

    for detection in face_result.detections:
        drawing_utils.draw_detection(frame, detection)
    return len(face_result.detections)


def draw_hands(frame, hand_result):
    if not hand_result.hand_landmarks:
        return 0

    for hand_landmarks in hand_result.hand_landmarks:
        drawing_utils.draw_landmarks(
            frame,
            hand_landmarks,
            HandLandmarksConnections.HAND_CONNECTIONS,
            drawing_styles.get_default_hand_landmarks_style(),
            drawing_styles.get_default_hand_connections_style(),
        )
    return len(hand_result.hand_landmarks)


def main():
    args = parse_args()
    detect_hands = not args.no_hands
    detect_face = not args.no_face

    if not detect_hands and not detect_face:
        print("Error: At least one of hand or face detection must be enabled.", file=sys.stderr)
        sys.exit(1)

    ensure_models()
    cap = open_capture(args.source)

    face_detector = create_face_detector() if detect_face else None
    hand_landmarker = create_hand_landmarker() if detect_hands else None

    window_name = "Detection"
    print("Starting detection. Press 'q' to quit.")

    frame_index = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Warning: Failed to read frame. Exiting.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)

            face_count = 0
            hand_count = 0

            if face_detector is not None:
                face_result = face_detector.detect_for_video(mp_image, timestamp_ms)
                face_count = draw_faces(frame, face_result)

            if hand_landmarker is not None:
                hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_count = draw_hands(frame, hand_result)

            cv2.putText(
                frame,
                f"Faces: {face_count}  |  Hands: {hand_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "Press 'q' to quit",
                (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1,
            )

            cv2.imshow(window_name, frame)
            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if face_detector is not None:
            face_detector.close()
        if hand_landmarker is not None:
            hand_landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
