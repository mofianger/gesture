import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pyqtgraph.opengl as gl
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PyQt5 import QtWidgets


MODEL_PATH = Path("hand_landmarker.task")
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
NUM_HANDS = 2

MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)
FPS_TEXT_COLOR = (0, 255, 255)
FPS_WINDOW_SIZE = 30

VIEW_DISTANCE = 0.35
VIEW_ELEVATION = 18
VIEW_AZIMUTH = -90
POINT_SIZE = 12
LINE_WIDTH = 3

CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH.resolve()}")

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles


def create_detector(num_hands: int = 2):
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=num_hands,
    )
    return HandLandmarker.create_from_options(options)


def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        handedness = handedness_list[idx]

        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )

        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        cv2.putText(
            annotated_image,
            f"{handedness[0].category_name}",
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return annotated_image


def draw_fps_on_image(image, fps: float):
    cv2.putText(
        image,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        FPS_TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    return image


class Hand3DViewer:
    def __init__(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.view = gl.GLViewWidget()
        self.view.setWindowTitle("Hand Skeleton (3D)")
        self.view.resize(900, 700)
        self.view.opts["distance"] = VIEW_DISTANCE
        self.view.opts["elevation"] = VIEW_ELEVATION
        self.view.opts["azimuth"] = VIEW_AZIMUTH
        self.view.setBackgroundColor((15, 18, 24))

        grid = gl.GLGridItem()
        grid.scale(0.05, 0.05, 0.05)
        grid.translate(0.0, 0.0, -0.12)
        self.view.addItem(grid)

        axis = gl.GLAxisItem()
        axis.setSize(0.1, 0.1, 0.1)
        self.view.addItem(axis)

        self.points = gl.GLScatterPlotItem(
            pos=np.zeros((21, 3), dtype=np.float32),
            color=(0.2, 0.9, 1.0, 1.0),
            size=POINT_SIZE,
            pxMode=True,
        )
        self.view.addItem(self.points)

        self.lines = []
        for _ in CONNECTIONS:
            line = gl.GLLinePlotItem(
                pos=np.zeros((2, 3), dtype=np.float32),
                color=(1.0, 0.55, 0.2, 1.0),
                width=LINE_WIDTH,
                antialias=True,
                mode="lines",
            )
            self.lines.append(line)
            self.view.addItem(line)

        self.view.show()
        self.no_hand_title = "Hand Skeleton (3D) - no hand"
        self.hand_title = "Hand Skeleton (3D)"

    def is_visible(self) -> bool:
        return self.view.isVisible()

    def _empty_positions(self, count: int):
        return np.full((count, 3), np.nan, dtype=np.float32)

    def update(self, detection_result, hand_index: int = 0):
        world_landmarks = detection_result.hand_world_landmarks
        if not world_landmarks:
            self.points.setData(pos=self._empty_positions(21))
            for line in self.lines:
                line.setData(pos=self._empty_positions(2))
            self.view.setWindowTitle(self.no_hand_title)
            self.app.processEvents()
            return

        if hand_index >= len(world_landmarks):
            hand_index = 0

        landmarks = world_landmarks[hand_index]
        points = np.array(
            [[p.x, -p.y, -p.z] for p in landmarks],
            dtype=np.float32,
        )

        self.points.setData(pos=points)
        for line, (start_idx, end_idx) in zip(self.lines, CONNECTIONS):
            segment = points[[start_idx, end_idx]]
            line.setData(pos=segment)

        self.view.setWindowTitle(self.hand_title)
        self.app.processEvents()

    def close(self):
        self.view.close()
        self.app.processEvents()


def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera: camera_id={CAMERA_ID}")

    detector = create_detector(num_hands=NUM_HANDS)
    viewer = Hand3DViewer()
    frame_times = deque(maxlen=FPS_WINDOW_SIZE)

    try:
        while True:
            frame_start = time.perf_counter()
            success, frame = cap.read()
            if not success:
                print("Failed to read camera frame, stopping.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            detection_result = detector.detect(mp_image)

            annotated_rgb = draw_landmarks_on_image(rgb_frame, detection_result)
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            frame_times.append(time.perf_counter() - frame_start)
            avg_frame_time = sum(frame_times) / len(frame_times)
            fps = 1.0 / avg_frame_time if avg_frame_time > 0 else 0.0
            draw_fps_on_image(annotated_bgr, fps)
            cv2.imshow("MediaPipe Hand Landmarks", annotated_bgr)

            viewer.update(detection_result, hand_index=0)
            if not viewer.is_visible():
                break

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        viewer.close()


if __name__ == "__main__":
    main()
