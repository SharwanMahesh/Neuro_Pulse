# ============================================================
# NeuroPulse -- Pipeline Orchestrator
# ============================================================
"""
Orchestrates the full NeuroPulse pipeline:
    Camera -> Detector -> Preprocessor -> Classifier -> Output

This is the central module that ties all components together.
Each component is initialized from config and runs per-frame.
"""

import cv2
import numpy as np

from src.camera import CameraStream
from src.detector import FaceDetector
from src.preprocessor import FeaturePreprocessor
from src.classifier import CognitiveClassifier
from src.output import OutputManager
from src.landmarks import LEFT_EYE_IDX, RIGHT_EYE_IDX, MOUTH_OUTER_IDX


class NeuroPulsePipeline:
    """
    Main pipeline that processes webcam frames in real time and
    displays cognitive state predictions with recommendations.
    """

    def __init__(self, config: dict):
        """
        Initialize all pipeline components.

        Args:
            config: Full configuration dictionary from config.yaml.
        """
        print("=" * 60)
        print("  NeuroPulse -- Cognitive State Detection System")
        print("=" * 60)
        print()

        # --- Initialize components ---
        cam_cfg = config.get("camera", {})
        self.camera = CameraStream(
            index=cam_cfg.get("index", 0),
            width=cam_cfg.get("width", 640),
            height=cam_cfg.get("height", 480),
            target_fps=cam_cfg.get("fps", 30),
        )

        self.detector = FaceDetector(config.get("detector", {}))
        self.preprocessor = FeaturePreprocessor(config.get("preprocessing", {}))
        self.classifier = CognitiveClassifier(config.get("classifier", {}))
        self.output = OutputManager(config)

        # Display settings
        self.window_name = "NeuroPulse - Cognitive State Monitor"
        self._running = False
        self._show_landmarks = True  # Toggle with 'l' key

        print()
        print("[Pipeline] All components initialized successfully.")
        print()

    def _draw_face_landmarks(self, frame: np.ndarray,
                              detection) -> np.ndarray:
        """
        Draw face bounding box, eye contours, and mouth contour
        using raw_landmarks (list of (x,y) pixel coords).
        """
        if not detection.face_detected or detection.raw_landmarks is None:
            return frame

        lm = detection.raw_landmarks  # list of (x, y) tuples

        # --- Face bounding box ---
        if detection.face_bbox:
            x1, y1, x2, y2 = detection.face_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # --- Eye contours ---
        for eye_idx, color in [(LEFT_EYE_IDX, (255, 200, 0)),
                                (RIGHT_EYE_IDX, (0, 200, 255))]:
            pts = [lm[idx] for idx in eye_idx]
            for pt in pts:
                cv2.circle(frame, pt, 2, color, -1)
            for i in range(len(pts)):
                cv2.line(frame, pts[i], pts[(i + 1) % len(pts)],
                         color, 1, cv2.LINE_AA)

        # --- Mouth contour ---
        mouth_pts = [lm[idx] for idx in MOUTH_OUTER_IDX]
        for i in range(len(mouth_pts)):
            cv2.line(frame, mouth_pts[i],
                     mouth_pts[(i + 1) % len(mouth_pts)],
                     (0, 255, 200), 1, cv2.LINE_AA)

        return frame

    def _draw_metrics_panel(self, frame: np.ndarray,
                             detection, fps: float) -> np.ndarray:
        """
        Draw a metrics panel at the bottom of the frame showing
        EAR, MAR, head pose, and detection details.
        """
        h, w = frame.shape[:2]
        panel_h = 60

        # --- Semi-transparent panel at bottom ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        y_base = h - panel_h + 18
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_s = 0.45
        col = (180, 180, 180)

        if detection.face_detected:
            # Row 1: Eye metrics
            l_color = (0, 200, 0) if detection.left_eye_open > 0.5 else (0, 0, 200)
            r_color = (0, 200, 0) if detection.right_eye_open > 0.5 else (0, 0, 200)

            cv2.putText(frame, f"L_EAR:{detection.left_ear:.2f}", (10, y_base),
                        font, font_s, l_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"R_EAR:{detection.right_ear:.2f}", (130, y_base),
                        font, font_s, r_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"AVG_EAR:{detection.ear:.3f}", (250, y_base),
                        font, font_s, col, 1, cv2.LINE_AA)

            yawn_color = (0, 0, 200) if detection.yawn_detected > 0.5 else (0, 200, 0)
            cv2.putText(frame, f"MAR:{detection.mar:.2f}", (400, y_base),
                        font, font_s, yawn_color, 1, cv2.LINE_AA)

            yawn_txt = "YAWN" if detection.yawn_detected > 0.5 else "OK"
            cv2.putText(frame, yawn_txt, (510, y_base),
                        font, font_s, yawn_color, 1, cv2.LINE_AA)

            # Row 2: Head pose + FPS
            y2 = y_base + 22
            cv2.putText(frame, f"Pitch:{detection.head_pitch:.1f}",
                        (10, y2), font, font_s, col, 1, cv2.LINE_AA)
            cv2.putText(frame, f"Yaw:{detection.head_yaw:.1f}",
                        (150, y2), font, font_s, col, 1, cv2.LINE_AA)

            eye_status = "OPEN" if (detection.left_eye_open + detection.right_eye_open) / 2 > 0.5 else "CLOSED"
            e_col = (0, 200, 0) if eye_status == "OPEN" else (0, 0, 200)
            cv2.putText(frame, f"Eyes: {eye_status}", (300, y2),
                        font, font_s, e_col, 1, cv2.LINE_AA)

            cv2.putText(frame, f"FPS:{fps:.0f}", (w - 80, y2),
                        font, font_s, (200, 200, 200), 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "No face detected", (10, y_base),
                        font, 0.6, (0, 0, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"FPS:{fps:.0f}", (w - 80, y_base),
                        font, font_s, col, 1, cv2.LINE_AA)

        return frame

    def draw_overlay(self, frame: np.ndarray, result: dict,
                     detection, fps: float,
                     frame_num: int) -> np.ndarray:
        """
        Draw complete overlay: state bar + landmarks + metrics.
        """
        h, w = frame.shape[:2]

        # --- Draw face landmarks and contours ---
        if self._show_landmarks:
            frame = self._draw_face_landmarks(frame, detection)

        # --- Semi-transparent overlay bar at top ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # --- FPS counter (top-left) ---
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (200, 200, 200), 1, cv2.LINE_AA)

        # --- Frame counter ---
        cv2.putText(frame, f"Frame: {frame_num}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (150, 150, 150), 1, cv2.LINE_AA)

        if result:
            state = result["state"]
            sentiment = result["sentiment"]
            recommendation = result["recommendation"]
            confidence = result["confidence"]
            color = result["color"]

            # --- State label (top-center) ---
            state_text = f"{state} ({sentiment})"
            text_size = cv2.getTextSize(state_text, cv2.FONT_HERSHEY_SIMPLEX,
                                         0.8, 2)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(frame, state_text,
                        (text_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        color, 2, cv2.LINE_AA)

            # --- Confidence bar ---
            bar_w = 200
            bar_h = 8
            bar_x = (w - bar_w) // 2
            bar_y = 42
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h),
                          (80, 80, 80), -1)
            fill_w = int(bar_w * confidence)
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + fill_w, bar_y + bar_h),
                          color, -1)

            # --- Recommendation ---
            rec_size = cv2.getTextSize(recommendation,
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, 1)[0]
            rec_x = (w - rec_size[0]) // 2
            cv2.putText(frame, recommendation,
                        (rec_x, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (220, 220, 220), 1, cv2.LINE_AA)

            # --- State indicator dot (top-right) ---
            cv2.circle(frame, (w - 30, 25), 12, color, -1)
            cv2.circle(frame, (w - 30, 25), 12, (255, 255, 255), 1)

        # --- Draw metrics panel at bottom ---
        frame = self._draw_metrics_panel(frame, detection, fps)

        return frame

    def run(self):
        """
        Run the real-time pipeline loop.
        Press 'q' to quit, 'l' to toggle landmarks.
        """
        print(f"[Pipeline] Starting real-time pipeline...")
        print(f"[Pipeline] Press 'q' to quit, 'l' to toggle landmarks.\n")

        if not self.camera.open():
            print("[Pipeline] ERROR: Failed to open camera. Exiting.")
            return

        self._running = True

        try:
            while self._running:
                # 1. Read frame
                frame = self.camera.read_frame()
                if frame is None:
                    print("[Pipeline] WARNING: Failed to read frame.")
                    break

                frame_num = self.camera.get_frame_count()

                # 2. Detect facial features (REAL detection in Phase 1)
                detection = self.detector.detect(frame)

                # 3. Preprocess features
                smoothed = self.preprocessor.process(detection)

                # 4. Classify cognitive state
                window = self.preprocessor.get_window()
                prediction = self.classifier.predict(window)

                # 5. Process output
                result = self.output.process_prediction(
                    prediction, frame_num
                )

                # 6. Draw overlay and display
                fps = self.camera.get_fps()
                annotated = self.draw_overlay(
                    frame, result, detection, fps, frame_num)
                cv2.imshow(self.window_name, annotated)

                # 7. Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    print("\n[Pipeline] Quit signal received.")
                    self._running = False
                elif key == ord('l') or key == ord('L'):
                    self._show_landmarks = not self._show_landmarks
                    status = "ON" if self._show_landmarks else "OFF"
                    print(f"[Pipeline] Landmarks: {status}")

        except KeyboardInterrupt:
            print("\n[Pipeline] Interrupted by user.")

        finally:
            self._running = False
            self.camera.release()
            self.detector.release()
            cv2.destroyAllWindows()
            self.output.save_history()

            print()
            print("=" * 60)
            total_frames = self.camera.get_frame_count()
            print(f"  Session complete: {total_frames} frames processed")
            print(f"  Predictions saved to: {self.output.storage_path}")
            print("=" * 60)

    def stop(self):
        """Signal the pipeline to stop."""
        self._running = False


# ---- Quick self-test ----
if __name__ == "__main__":
    from src.config import load_config

    config = load_config()
    pipeline = NeuroPulsePipeline(config)
    pipeline.run()
