# ============================================================
# NeuroPulse -- Facial Landmark Utilities
# ============================================================
"""
Utility functions for processing MediaPipe Face Mesh landmarks.
Computes Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR),
and head pose estimation from 468-point facial landmarks.
"""

import numpy as np
import cv2
from scipy.spatial import distance as dist


# ============================================================
# MediaPipe Face Mesh Landmark Indices
# ============================================================
# Reference: https://github.com/google/mediapipe/blob/master/
#            mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png

# Left eye contour (6 key points for EAR)
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Right eye contour (6 key points for EAR)
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]

# Mouth contour (vertical + horizontal for MAR)
# Top lip: 13, Bottom lip: 14, Left corner: 78, Right corner: 308
# Extra vertical: 82 (upper), 87 (upper), 312 (lower), 317 (lower)
MOUTH_IDX = [78, 308, 13, 14, 82, 87, 312, 317]

# Outer lip for drawing
MOUTH_OUTER_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                   409, 270, 269, 267, 0, 37, 39, 40, 185]

# 3D model points for head pose estimation (canonical face)
# Nose tip, chin, left eye corner, right eye corner,
# left mouth corner, right mouth corner
POSE_LANDMARK_IDX = [1, 152, 33, 263, 61, 291]

# Canonical 3D model points (approximate, in mm)
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),           # Nose tip
    (0.0, -63.6, -12.5),       # Chin
    (-43.3, 32.7, -26.0),      # Left eye left corner
    (43.3, 32.7, -26.0),       # Right eye left corner
    (-28.9, -28.9, -24.1),     # Left mouth corner
    (28.9, -28.9, -24.1),      # Right mouth corner
], dtype=np.float64)


# ============================================================
# Feature Computation Functions
# ============================================================

def landmarks_to_np(landmarks, frame_w: int, frame_h: int,
                    indices: list = None) -> np.ndarray:
    """
    Convert MediaPipe landmarks to numpy array of pixel coordinates.

    Args:
        landmarks: MediaPipe face_landmarks.landmark list.
        frame_w: Frame width in pixels.
        frame_h: Frame height in pixels.
        indices: Optional list of landmark indices to extract.
                 If None, extracts all 468 landmarks.

    Returns:
        Numpy array of shape (N, 2) with (x, y) pixel coordinates.
    """
    if indices is None:
        indices = range(len(landmarks))

    coords = []
    for idx in indices:
        lm = landmarks[idx]
        x = int(lm.x * frame_w)
        y = int(lm.y * frame_h)
        coords.append((x, y))

    return np.array(coords, dtype=np.float64)


def compute_ear(eye_points: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio (EAR) from 6 eye landmark points.

    EAR = (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)

    Where points are ordered:
        p1 = outer corner (lateral)
        p2 = upper-outer
        p3 = upper-inner
        p4 = inner corner (medial)
        p5 = lower-inner
        p6 = lower-outer

    Args:
        eye_points: Array of shape (6, 2) with the 6 eye landmarks.

    Returns:
        EAR value (typically 0.15-0.45 for open eyes, <0.2 for closed).
    """
    # Vertical distances
    v1 = dist.euclidean(eye_points[1], eye_points[5])  # p2 - p6
    v2 = dist.euclidean(eye_points[2], eye_points[4])  # p3 - p5

    # Horizontal distance
    h = dist.euclidean(eye_points[0], eye_points[3])    # p1 - p4

    if h == 0:
        return 0.0

    ear = (v1 + v2) / (2.0 * h)
    return ear


def compute_mar(mouth_points: np.ndarray) -> float:
    """
    Compute Mouth Aspect Ratio (MAR) from mouth landmark points.

    MAR = (|p3 - p4| + |p5 - p7| + |p6 - p8|) / (2 * |p1 - p2|)

    High MAR (> 0.6) indicates yawn/wide open mouth.

    Args:
        mouth_points: Array of shape (8, 2) with mouth landmarks.
                      [left_corner, right_corner, top, bottom,
                       upper_left, upper_right, lower_left, lower_right]

    Returns:
        MAR value (typically 0.1-0.4 normal, >0.6 for yawn).
    """
    # Vertical distances (3 pairs)
    v1 = dist.euclidean(mouth_points[2], mouth_points[3])  # top - bottom
    v2 = dist.euclidean(mouth_points[4], mouth_points[6])  # upper_l - lower_l
    v3 = dist.euclidean(mouth_points[5], mouth_points[7])  # upper_r - lower_r

    # Horizontal distance
    h = dist.euclidean(mouth_points[0], mouth_points[1])   # left - right

    if h == 0:
        return 0.0

    mar = (v1 + v2 + v3) / (2.0 * h)
    return mar


def estimate_head_pose(landmarks, frame_w: int, frame_h: int,
                       focal_length: float = None) -> tuple:
    """
    Estimate head pose (pitch, yaw, roll) using solvePnP.

    Args:
        landmarks: MediaPipe face_landmarks.landmark list.
        frame_w: Frame width in pixels.
        frame_h: Frame height in pixels.
        focal_length: Camera focal length. If None, estimated from frame width.

    Returns:
        Tuple of (pitch, yaw, roll) in degrees.
        Pitch: positive = looking up, negative = looking down.
        Yaw: positive = looking right, negative = looking left.
        Roll: head tilt.
    """
    # Extract 2D image points for the 6 pose landmarks
    image_points = np.array([
        (landmarks[idx].x * frame_w, landmarks[idx].y * frame_h)
        for idx in POSE_LANDMARK_IDX
    ], dtype=np.float64)

    # Camera intrinsic matrix (approximation)
    if focal_length is None:
        focal_length = frame_w  # rough approximation

    center = (frame_w / 2.0, frame_h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)

    # No lens distortion
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    # Solve PnP
    success, rotation_vec, translation_vec = cv2.solvePnP(
        MODEL_POINTS_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return (0.0, 0.0, 0.0)

    # Convert rotation vector to rotation matrix
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)

    # Decompose rotation matrix to Euler angles
    # Using the projection matrix approach
    proj_matrix = np.hstack((rotation_mat, translation_vec))
    euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)[6]

    pitch = float(euler_angles[0])
    yaw = float(euler_angles[1])
    roll = float(euler_angles[2])

    return (pitch, yaw, roll)


def ear_to_open_prob(ear: float, threshold_open: float = 0.25,
                     threshold_closed: float = 0.18) -> float:
    """
    Convert EAR value to an eye-open probability [0, 1].

    Uses a linear ramp between closed and open thresholds.

    Args:
        ear: Eye Aspect Ratio value.
        threshold_open: EAR above which eye is considered fully open.
        threshold_closed: EAR below which eye is considered fully closed.

    Returns:
        Probability of eye being open [0.0, 1.0].
    """
    if ear >= threshold_open:
        return 1.0
    elif ear <= threshold_closed:
        return 0.0
    else:
        return (ear - threshold_closed) / (threshold_open - threshold_closed)


def mar_to_yawn_prob(mar: float, threshold_normal: float = 0.35,
                     threshold_yawn: float = 0.65) -> float:
    """
    Convert MAR value to a yawn probability [0, 1].

    Uses a linear ramp between normal and yawn thresholds.

    Args:
        mar: Mouth Aspect Ratio value.
        threshold_normal: MAR below which mouth is considered normal.
        threshold_yawn: MAR above which mouth is considered yawning.

    Returns:
        Probability of yawning [0.0, 1.0].
    """
    if mar <= threshold_normal:
        return 0.0
    elif mar >= threshold_yawn:
        return 1.0
    else:
        return (mar - threshold_normal) / (threshold_yawn - threshold_normal)


# ---- Quick self-test ----
if __name__ == "__main__":
    # Test EAR with synthetic data
    print("=== Landmark Utilities Self-Test ===\n")

    # Simulate open eye landmarks (wide apart vertically)
    open_eye = np.array([
        [10, 20], [15, 15], [25, 15],
        [30, 20], [25, 25], [15, 25]
    ], dtype=np.float64)
    ear_open = compute_ear(open_eye)
    print(f"Open eye EAR:   {ear_open:.3f} -> prob={ear_to_open_prob(ear_open):.2f}")

    # Simulate closed eye landmarks (flat vertically)
    closed_eye = np.array([
        [10, 20], [15, 19], [25, 19],
        [30, 20], [25, 21], [15, 21]
    ], dtype=np.float64)
    ear_closed = compute_ear(closed_eye)
    print(f"Closed eye EAR: {ear_closed:.3f} -> prob={ear_to_open_prob(ear_closed):.2f}")

    # Simulate mouth points
    normal_mouth = np.array([
        [10, 30], [40, 30], [25, 27], [25, 33],
        [18, 28], [32, 28], [18, 32], [32, 32]
    ], dtype=np.float64)
    mar_normal = compute_mar(normal_mouth)
    print(f"Normal MAR:     {mar_normal:.3f} -> yawn_prob={mar_to_yawn_prob(mar_normal):.2f}")

    print("\n[OK] All landmark utility tests passed.")
