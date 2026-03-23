# ============================================================
# NeuroPulse -- Face & Feature Detector (Phase 1)
# ============================================================
"""
Real-time face detection and facial feature extraction using:
  - YOLOv8n for person detection (confidence gate)
  - MediaPipe FaceLandmarker (Tasks API) for 478 facial landmarks
  - Landmark-based EAR, MAR, and head pose computation

Produces a Detection object per frame with:
  face_detected, face_bbox, face_confidence,
  left_eye_open, right_eye_open, ear,
  yawn_detected, head_pitch, head_yaw
"""

import os
import numpy as np
import cv2
import mediapipe

# Access the Tasks API via attribute (not from-import)
mp_vision = mediapipe.tasks.vision
mp_base = mediapipe.tasks.BaseOptions

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[FaceDetector] WARNING: ultralytics not installed. "
          "YOLO person gate disabled.")

from src.landmarks import (
    LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_IDX,
    compute_ear, compute_mar,
    estimate_head_pose, ear_to_open_prob, mar_to_yawn_prob,
)
from src.config import get_project_root


class Detection:
    """
    Container for a single frame's detection results.

    Attributes:
        face_detected (bool): Whether a face was found.
        face_bbox (tuple): (x1, y1, x2, y2) face bounding box or None.
        face_confidence (float): Detection confidence [0, 1].
        left_eye_open (float): Probability left eye is open [0, 1].
        right_eye_open (float): Probability right eye is open [0, 1].
        ear (float): Average Eye Aspect Ratio [0, 0.5].
        yawn_detected (float): Probability of yawn [0, 1].
        head_pitch (float): Head pitch angle in degrees.
        head_yaw (float): Head yaw angle in degrees.
        raw_landmarks: List of (x, y) tuples for all landmarks.
        left_ear (float): Left eye EAR.
        right_ear (float): Right eye EAR.
        mar (float): Raw Mouth Aspect Ratio.
    """

    def __init__(self):
        self.face_detected = False
        self.face_bbox = None
        self.face_confidence = 0.0
        self.left_eye_open = 1.0
        self.right_eye_open = 1.0
        self.ear = 0.3
        self.yawn_detected = 0.0
        self.head_pitch = 0.0
        self.head_yaw = 0.0

        # Extra details
        self.raw_landmarks = None  # list of (x, y) pixel coords
        self.left_ear = 0.3
        self.right_ear = 0.3
        self.mar = 0.2

    def to_dict(self) -> dict:
        """Convert detection to a dictionary."""
        return {
            "face_detected": self.face_detected,
            "face_bbox": self.face_bbox,
            "face_confidence": self.face_confidence,
            "left_eye_open": self.left_eye_open,
            "right_eye_open": self.right_eye_open,
            "ear": self.ear,
            "yawn_detected": self.yawn_detected,
            "head_pitch": self.head_pitch,
            "head_yaw": self.head_yaw,
            "left_ear": self.left_ear,
            "right_ear": self.right_ear,
            "mar": self.mar,
        }

    def __repr__(self):
        return (f"Detection(face={self.face_detected}, "
                f"L_eye={self.left_eye_open:.2f}, "
                f"R_eye={self.right_eye_open:.2f}, "
                f"EAR={self.ear:.3f}, "
                f"MAR={self.mar:.3f}, "
                f"yawn={self.yawn_detected:.2f}, "
                f"pitch={self.head_pitch:.1f}, "
                f"yaw={self.head_yaw:.1f})")


class FaceDetector:
    """
    Face and feature detector using YOLO + MediaPipe FaceLandmarker.

    Pipeline per frame:
        1. (Optional) YOLO person detection as confidence gate
        2. MediaPipe FaceLandmarker for 478 landmarks
        3. Compute EAR (left + right eyes)
        4. Compute MAR (mouth)
        5. Estimate head pose (pitch, yaw, roll)
        6. Convert EAR/MAR to probabilities
    """

    def __init__(self, config: dict):
        """
        Initialize detector with YOLO and MediaPipe.

        Args:
            config: Detector section from config.yaml.
        """
        self.confidence_threshold = config.get("confidence_threshold", 0.5)
        self.device = config.get("device", "cpu")
        self.use_yolo_gate = config.get("use_yolo_gate", True)

        # EAR/MAR thresholds
        self.ear_open = config.get("ear_threshold_open", 0.25)
        self.ear_closed = config.get("ear_threshold_closed", 0.18)
        self.mar_normal = config.get("mar_threshold_normal", 0.35)
        self.mar_yawn = config.get("mar_threshold_yawn", 0.65)

        # --- Initialize YOLO (person detection gate) ---
        self._yolo_model = None
        if YOLO_AVAILABLE and self.use_yolo_gate:
            try:
                model_path = config.get("face_model", "yolov8n.pt")
                self._yolo_model = YOLO(model_path)
                print(f"[FaceDetector] YOLO loaded: {model_path}")
            except Exception as e:
                print(f"[FaceDetector] WARNING: YOLO load failed: {e}")
                print(f"[FaceDetector] Continuing without YOLO gate.")

        # --- Initialize MediaPipe FaceLandmarker (Tasks API) ---
        landmarker_model = config.get(
            "landmarker_model",
            os.path.join(str(get_project_root()), "models", "face_landmarker.task")
        )

        if not os.path.exists(landmarker_model):
            print(f"[FaceDetector] WARNING: Landmarker model not found: "
                  f"{landmarker_model}")
            print(f"[FaceDetector] Download it from: "
                  f"https://storage.googleapis.com/mediapipe-models/"
                  f"face_landmarker/face_landmarker/float16/1/"
                  f"face_landmarker.task")
            self._landmarker = None
        else:
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_base(model_asset_path=landmarker_model),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(
                options)
            print(f"[FaceDetector] FaceLandmarker loaded: {landmarker_model}")

        print(f"[FaceDetector] Initialized (PRODUCTION mode)")
        print(f"  YOLO gate: {'enabled' if self._yolo_model else 'disabled'}")
        print(f"  Landmarker: {'loaded' if self._landmarker else 'NOT LOADED'}")
        print(f"  EAR thresholds: closed<{self.ear_closed}, open>{self.ear_open}")
        print(f"  MAR thresholds: normal<{self.mar_normal}, yawn>{self.mar_yawn}")

    def _check_person_present(self, frame: np.ndarray) -> bool:
        """
        Use YOLO to check if a person is present in the frame.

        Args:
            frame: BGR numpy array.

        Returns:
            True if a person (class 0 in COCO) is detected.
        """
        if self._yolo_model is None:
            return True  # Skip gate if YOLO not available

        results = self._yolo_model(frame, verbose=False, conf=0.3)

        for r in results:
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:  # "person" class in COCO
                        return True
        return False

    def _landmarks_to_pixels(self, landmarks, w: int, h: int,
                              indices: list) -> np.ndarray:
        """Convert FaceLandmarker landmark list to pixel coords."""
        coords = []
        for idx in indices:
            lm = landmarks[idx]
            x = int(lm.x * w)
            y = int(lm.y * h)
            coords.append((x, y))
        return np.array(coords, dtype=np.float64)

    def detect(self, frame: np.ndarray) -> Detection:
        """
        Run full detection pipeline on a single frame.

        Args:
            frame: BGR numpy array of shape (H, W, 3).

        Returns:
            Detection object with all computed features.
        """
        det = Detection()
        h, w = frame.shape[:2]

        # --- Step 1: YOLO person gate (optional) ---
        if self.use_yolo_gate and not self._check_person_present(frame):
            return det  # No person detected, return empty

        # --- Step 2: MediaPipe FaceLandmarker ---
        if self._landmarker is None:
            return det  # No landmarker model available

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mediapipe.Image(
            image_format=mediapipe.ImageFormat.SRGB,
            data=rgb_frame
        )
        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return det  # No face detected

        # Use the first detected face
        face_lm = results.face_landmarks[0]
        det.face_detected = True

        # Store raw landmarks as pixel coords for visualization
        det.raw_landmarks = [
            (int(lm.x * w), int(lm.y * h)) for lm in face_lm
        ]

        # --- Step 3: Compute face bounding box from landmarks ---
        xs = [lm.x * w for lm in face_lm]
        ys = [lm.y * h for lm in face_lm]
        x1 = max(0, int(min(xs)) - 10)
        y1 = max(0, int(min(ys)) - 10)
        x2 = min(w, int(max(xs)) + 10)
        y2 = min(h, int(max(ys)) + 10)
        det.face_bbox = (x1, y1, x2, y2)
        det.face_confidence = 0.95  # MediaPipe doesn't expose per-frame conf

        # --- Step 4: Compute EAR (both eyes) ---
        left_eye_pts = self._landmarks_to_pixels(face_lm, w, h, LEFT_EYE_IDX)
        right_eye_pts = self._landmarks_to_pixels(face_lm, w, h, RIGHT_EYE_IDX)

        det.left_ear = compute_ear(left_eye_pts)
        det.right_ear = compute_ear(right_eye_pts)
        det.ear = (det.left_ear + det.right_ear) / 2.0

        # Convert EAR to open probability
        det.left_eye_open = ear_to_open_prob(
            det.left_ear, self.ear_open, self.ear_closed)
        det.right_eye_open = ear_to_open_prob(
            det.right_ear, self.ear_open, self.ear_closed)

        # --- Step 5: Compute MAR (mouth) ---
        mouth_pts = self._landmarks_to_pixels(face_lm, w, h, MOUTH_IDX)
        det.mar = compute_mar(mouth_pts)
        det.yawn_detected = mar_to_yawn_prob(
            det.mar, self.mar_normal, self.mar_yawn)

        # --- Step 6: Estimate head pose ---
        try:
            pitch, yaw, roll = estimate_head_pose(face_lm, w, h)
            det.head_pitch = pitch
            det.head_yaw = yaw
        except Exception:
            # Pose estimation can fail in edge cases
            det.head_pitch = 0.0
            det.head_yaw = 0.0

        return det

    def release(self):
        """Release resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


# ---- Quick self-test ----
if __name__ == "__main__":
    print("=== FaceDetector Self-Test ===\n")

    detector = FaceDetector({
        "confidence_threshold": 0.5,
        "device": "cpu",
        "use_yolo_gate": False,  # skip YOLO for quick test
    })

    # Test with a blank frame (should detect no face)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    det = detector.detect(blank)
    print(f"Blank frame: {det}")
    print(f"  face_detected={det.face_detected} (expected: False)")

    detector.release()
    print("\n[OK] FaceDetector self-test complete.")
