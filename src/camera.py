# ============================================================
# NeuroPulse — Camera Stream Module
# ============================================================
"""
Wraps OpenCV VideoCapture for the webcam input module.
Provides frame reading, FPS tracking, and clean resource management.
"""

import time
import cv2
import numpy as np


class CameraStream:
    """
    Manages a webcam video stream with FPS tracking.

    Usage:
        with CameraStream(index=0, width=640, height=480) as cam:
            while True:
                frame = cam.read_frame()
                if frame is None:
                    break
                fps = cam.get_fps()
    """

    def __init__(self, index: int = 0, width: int = 640,
                 height: int = 480, target_fps: int = 30):
        """
        Initialize camera stream.

        Args:
            index: Webcam device index (0 = default camera).
            width: Capture frame width in pixels.
            height: Capture frame height in pixels.
            target_fps: Target frames per second.
        """
        self.index = index
        self.width = width
        self.height = height
        self.target_fps = target_fps

        self._cap = None
        self._frame_count = 0
        self._start_time = None
        self._last_frame_time = None

    def open(self) -> bool:
        """
        Open the camera device.

        Returns:
            True if camera opened successfully, False otherwise.
        """
        self._cap = cv2.VideoCapture(self.index)

        if not self._cap.isOpened():
            print(f"[CameraStream] ERROR: Cannot open camera {self.index}")
            return False

        # Set capture properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        # Read actual properties (camera may not support requested values)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

        print(f"[CameraStream] Opened camera {self.index}: "
              f"{actual_w}x{actual_h} @ {actual_fps:.0f} FPS")

        self._start_time = time.time()
        self._last_frame_time = self._start_time
        self._frame_count = 0

        return True

    def read_frame(self) -> np.ndarray:
        """
        Read a single frame from the camera.

        Returns:
            BGR numpy array of shape (H, W, 3), or None if read fails.
        """
        if self._cap is None or not self._cap.isOpened():
            return None

        ret, frame = self._cap.read()
        if not ret:
            return None

        self._frame_count += 1
        self._last_frame_time = time.time()

        return frame

    def get_fps(self) -> float:
        """
        Calculate the current running FPS.

        Returns:
            Frames per second as a float.
        """
        if self._start_time is None or self._frame_count == 0:
            return 0.0

        elapsed = self._last_frame_time - self._start_time
        if elapsed <= 0:
            return 0.0

        return self._frame_count / elapsed

    def get_frame_count(self) -> int:
        """Return total frames read so far."""
        return self._frame_count

    def release(self):
        """Release the camera device."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            print("[CameraStream] Camera released.")

    def __enter__(self):
        """Context manager entry — opens the camera."""
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit — releases the camera."""
        self.release()
        return False


# ---- Quick self-test ----
if __name__ == "__main__":
    print("Testing CameraStream...")
    with CameraStream() as cam:
        for i in range(30):
            frame = cam.read_frame()
            if frame is None:
                print("Failed to read frame")
                break
            print(f"  Frame {i+1}: shape={frame.shape}, FPS={cam.get_fps():.1f}")
    print("Camera test complete.")
