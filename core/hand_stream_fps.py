import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

mp = None
mp_drawing = None
mp_drawing_styles = None
mp_hands = None

MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)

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


def init_mediapipe():
    global mp, mp_drawing, mp_drawing_styles, mp_hands

    if mp is not None:
        return

    import mediapipe as mp_module

    mp = mp_module
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    mp_hands = mp.solutions.hands


def parse_args():
    parser = argparse.ArgumentParser(
        description="Process webcam video with MediaPipe Hands and export landmarks."
    )
    parser.add_argument(
        "--output-json",
        default="hand_video_landmarks.jsonl",
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional path to save the annotated output video.",
    )
    parser.add_argument(
        "--max-num-hands",
        type=int,
        default=2,
        help="Maximum number of hands to detect.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.5,
        help="Minimum detection confidence.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum tracking confidence.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display the annotated video while processing.",
    )
    parser.add_argument(
        "--use-opengl",
        action="store_true",
        help="Display a 3D OpenGL viewer for the first detected hand if dependencies are installed.",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Flip each frame horizontally, matching the webcam selfie view in hand.py.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Target FPS for camera capture and processing loop. Default: 15",
    )
    return parser.parse_args()


def draw_handedness_label(image, hand_landmarks, handedness_label):
    image_height, image_width, _ = image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks.landmark]
    y_coordinates = [landmark.y for landmark in hand_landmarks.landmark]
    text_x = int(min(x_coordinates) * image_width)
    text_y = int(min(y_coordinates) * image_height) - MARGIN

    cv2.putText(
        image,
        handedness_label,
        (text_x, max(text_y, 20)),
        cv2.FONT_HERSHEY_DUPLEX,
        FONT_SIZE,
        HANDEDNESS_TEXT_COLOR,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def draw_landmarks_on_image(image, hand_landmarks, handedness_label):
    mp_drawing.draw_landmarks(
        image,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style(),
    )
    draw_handedness_label(image, hand_landmarks, handedness_label)


def handedness_to_label(handedness):
    if not handedness or not handedness.classification:
        return "Unknown"
    return handedness.classification[0].label


def landmarks_to_dict_list(landmarks):
    return [
        {
            "id": idx,
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z,
        }
        for idx, landmark in enumerate(landmarks.landmark)
    ]


def world_landmarks_to_dict_list(world_landmarks):
    return [
        {
            "id": idx,
            "x": landmark.x,
            "y": landmark.y,
            "z": landmark.z,
        }
        for idx, landmark in enumerate(world_landmarks.landmark)
    ]


def build_frame_record(frame_index, timestamp_ms, frame_shape, results, processing_time_ms):
    frame_height, frame_width = frame_shape[:2]
    hands = []

    handedness_list = results.multi_handedness or []
    landmarks_list = results.multi_hand_landmarks or []
    world_landmarks_list = results.multi_hand_world_landmarks or []

    for hand_index, hand_landmarks in enumerate(landmarks_list):
        handedness = handedness_list[hand_index] if hand_index < len(handedness_list) else None
        world_landmarks = (
            world_landmarks_list[hand_index] if hand_index < len(world_landmarks_list) else None
        )

        hand_record = {
            "hand_index": hand_index,
            "handedness": handedness_to_label(handedness),
            "score": (
                handedness.classification[0].score
                if handedness and handedness.classification
                else None
            ),
            "landmarks": landmarks_to_dict_list(hand_landmarks),
            "pixel_landmarks": [
                {
                    "id": idx,
                    "x": landmark.x * frame_width,
                    "y": landmark.y * frame_height,
                    "z": landmark.z,
                }
                for idx, landmark in enumerate(hand_landmarks.landmark)
            ],
            "world_landmarks": (
                world_landmarks_to_dict_list(world_landmarks) if world_landmarks else []
            ),
        }
        hands.append(hand_record)

    return {
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "processing_time_ms": processing_time_ms,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "num_hands": len(hands),
        "hands": hands,
    }


class OptionalHand3DViewer:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.available = False
        self.app = None
        self.view = None
        self.points = None
        self.lines = []

        if not enabled:
            return

        try:
            from PyQt5 import QtWidgets
            import pyqtgraph.opengl as gl
        except ImportError as exc:
            print(
                "OpenGL viewer is disabled because PyQt5/pyqtgraph/PyOpenGL is not installed:",
                exc,
            )
            return

        self.QtWidgets = QtWidgets
        self.gl = gl
        self.available = True
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.view = gl.GLViewWidget()
        self.view.setWindowTitle("Hand Skeleton (3D)")
        self.view.resize(900, 700)
        self.view.opts["distance"] = 0.35
        self.view.opts["elevation"] = 18
        self.view.opts["azimuth"] = -90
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
            size=12,
            pxMode=True,
        )
        self.view.addItem(self.points)

        for _ in CONNECTIONS:
            line = gl.GLLinePlotItem(
                pos=np.zeros((2, 3), dtype=np.float32),
                color=(1.0, 0.55, 0.2, 1.0),
                width=3,
                antialias=True,
                mode="lines",
            )
            self.lines.append(line)
            self.view.addItem(line)

        self.view.show()

    def is_visible(self):
        if not self.available or self.view is None:
            return True
        return self.view.isVisible()

    def _empty_positions(self, count):
        return np.full((count, 3), np.nan, dtype=np.float32)

    def update(self, results, hand_index=0):
        if not self.available:
            return

        world_landmarks_list = results.multi_hand_world_landmarks or []
        if not world_landmarks_list:
            self.points.setData(pos=self._empty_positions(21))
            for line in self.lines:
                line.setData(pos=self._empty_positions(2))
            self.view.setWindowTitle("Hand Skeleton (3D) - no hand")
            self.app.processEvents()
            return

        if hand_index >= len(world_landmarks_list):
            hand_index = 0

        world_landmarks = world_landmarks_list[hand_index]
        points = np.array(
            [[point.x, -point.y, -point.z] for point in world_landmarks.landmark],
            dtype=np.float32,
        )

        self.points.setData(pos=points)
        for line, (start_idx, end_idx) in zip(self.lines, CONNECTIONS):
            line.setData(pos=points[[start_idx, end_idx]])

        self.view.setWindowTitle("Hand Skeleton (3D)")
        self.app.processEvents()

    def close(self):
        if not self.available:
            return
        self.view.close()
        self.app.processEvents()


def create_video_writer(output_path, fps, frame_size):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)


def process_video(args):
    init_mediapipe()

    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

    if args.fps <= 0:
        raise ValueError("--fps must be > 0")

    # 尝试让摄像头按目标 FPS 输出
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam.")

    camera_fps = cap.get(cv2.CAP_PROP_FPS)
    print("camera fps reported by driver:", camera_fps)

    target_fps = float(args.fps)
    frame_interval = 1.0 / target_fps
    print("target fps:", target_fps)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_writer = None
    if args.output_video:
        output_video_path = Path(args.output_video)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = create_video_writer(
            output_video_path, target_fps, (frame_width, frame_height)
        )

    viewer = OptionalHand3DViewer(enabled=args.use_opengl)

    frame_index = 0
    processing_times_ms = []
    hands_processing_times_ms = []
    last_time_ms = 0
    last_process_ms = 0
    cnt = 5

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            model_complexity=0,
            max_num_hands=args.max_num_hands,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as hands, output_json_path.open("w", encoding="utf-8") as f:

            while cap.isOpened():
                loop_start_time = time.perf_counter()

                success, frame = cap.read()
                if not success:
                    break

                frame_start_time = time.perf_counter()

                if args.flip:
                    frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False

                frame_process_start_time = time.perf_counter()
                results = hands.process(rgb_frame)
                frame_process_ms = (time.perf_counter() - frame_process_start_time) * 1000.0
                hands_processing_times_ms.append(frame_process_ms)

                rgb_frame.flags.writeable = True

                annotated_frame = frame.copy()
                if results.multi_hand_landmarks:
                    for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = (
                            results.multi_handedness[hand_idx]
                            if results.multi_handedness and hand_idx < len(results.multi_handedness)
                            else None
                        )
                        draw_landmarks_on_image(
                            annotated_frame,
                            hand_landmarks,
                            handedness_to_label(handedness),
                        )

                timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                processing_time_ms = (time.perf_counter() - frame_start_time) * 1000.0

                last_time_ms += processing_time_ms
                last_process_ms += frame_process_ms
                if len(processing_times_ms) % cnt == cnt - 1:
                    print(
                        "overall fps:",
                        1000 * cnt / last_time_ms,
                        "hands fps:",
                        1000 * cnt / last_process_ms,
                    )
                    last_time_ms = 0
                    last_process_ms = 0

                processing_times_ms.append(processing_time_ms)

                frame_record = build_frame_record(
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    frame_shape=frame.shape,
                    results=results,
                    processing_time_ms=round(processing_time_ms, 3),
                )
                f.write(json.dumps(frame_record, ensure_ascii=False) + "\n")

                if video_writer is not None:
                    video_writer.write(annotated_frame)

                if args.display:
                    cv2.imshow("MediaPipe Hands Video", annotated_frame)

                viewer.update(results, hand_index=0)
                if not viewer.is_visible():
                    break

                # 节流到目标 FPS
                elapsed = time.perf_counter() - loop_start_time
                remaining = frame_interval - elapsed

                if args.display:
                    wait_ms = max(1, int(remaining * 1000)) if remaining > 0 else 1
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key == 27 or key == ord("q"):
                        break
                else:
                    if remaining > 0:
                        time.sleep(remaining)

                frame_index += 1

    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        viewer.close()

    print(f"Landmark data saved to: {output_json_path}")
    if args.output_video:
        print(f"Annotated video saved to: {Path(args.output_video)}")

    if processing_times_ms:
        processing_times_array = np.array(processing_times_ms, dtype=np.float64)
        avg_time_ms = float(np.mean(processing_times_array))
        min_time_ms = float(np.min(processing_times_array))
        max_time_ms = float(np.max(processing_times_array))
        p95_time_ms = float(np.percentile(processing_times_array, 95))
        effective_fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0.0

        print(f"Frames processed: {len(processing_times_ms)}")
        print(f"Average processing time: {avg_time_ms:.3f} ms/frame")
        print(f"Min processing time: {min_time_ms:.3f} ms/frame")
        print(f"Max processing time: {max_time_ms:.3f} ms/frame")
        print(f"P95 processing time: {p95_time_ms:.3f} ms/frame")
        print(f"Estimated processing FPS (without throttle): {effective_fps:.2f}")

    if hands_processing_times_ms:
        hands_processing_times_array = np.array(hands_processing_times_ms, dtype=np.float64)
        avg_time_ms = float(np.mean(hands_processing_times_array))
        min_time_ms = float(np.min(hands_processing_times_array))
        max_time_ms = float(np.max(hands_processing_times_array))
        p95_time_ms = float(np.percentile(hands_processing_times_array, 95))
        effective_fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0.0

        print(f"Hands frames processed: {len(hands_processing_times_ms)}")
        print(f"Hands average processing time: {avg_time_ms:.3f} ms/frame")
        print(f"Hands min processing time: {min_time_ms:.3f} ms/frame")
        print(f"Hands max processing time: {max_time_ms:.3f} ms/frame")
        print(f"Hands P95 processing time: {p95_time_ms:.3f} ms/frame")
        print(f"Hands estimated processing FPS (without throttle): {effective_fps:.2f}")


def main():
    args = parse_args()
    process_video(args)


if __name__ == "__main__":
    main()