import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================
# 配置
# =========================
MODEL_PATH = Path("hand_landmarker.task")
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
NUM_HANDS = 2

MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)

# MediaPipe hand skeleton connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"未找到模型文件: {MODEL_PATH.resolve()}")

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles


# =========================
# MediaPipe 部分
# =========================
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

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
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


# =========================
# Matplotlib 3D 绘图部分
# =========================
def set_axes_equal(ax):
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    x_middle = sum(x_limits) / 2
    y_middle = sum(y_limits) / 2
    z_middle = sum(z_limits) / 2

    plot_radius = 0.5 * max(x_range, y_range, z_range)

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def init_3d_figure():
    plt.ion()  # 打开交互模式
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Hand Skeleton (3D)")
    return fig, ax


def update_3d_plot(ax, detection_result, hand_index=0):
    ax.cla()

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title("Hand Skeleton (3D)")

    if len(detection_result.hand_world_landmarks) == 0:
        ax.text2D(0.05, 0.95, "No hand detected", transform=ax.transAxes)
        plt.draw()
        return

    if hand_index >= len(detection_result.hand_world_landmarks):
        hand_index = 0

    landmarks = detection_result.hand_world_landmarks[hand_index]
    xs = np.array([p.x for p in landmarks], dtype=float)
    ys = np.array([p.y for p in landmarks], dtype=float)
    zs = np.array([p.z for p in landmarks], dtype=float)

    # 画点
    ax.scatter(xs, ys, zs)

    # 画骨架连线
    for i, j in CONNECTIONS:
        ax.plot(
            [xs[i], xs[j]],
            [ys[i], ys[j]],
            [zs[i], zs[j]],
        )

    # 标注索引
    for i, (x, y, z) in enumerate(zip(xs, ys, zs)):
        ax.text(x, y, z, str(i), fontsize=8)

    # 为了看起来更符合直觉，可按需要反转某个轴
    # ax.invert_yaxis()

    ax.set_box_aspect([1, 1, 1])

    # 先给出基于数据的初始范围
    pad = 0.03
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_zlim(zs.min() - pad, zs.max() + pad)

    # 再强制三轴等比例
    set_axes_equal(ax)

    plt.draw()


# =========================
# 主程序
# =========================
def main():
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开摄像头 camera_id={CAMERA_ID}")

    detector = create_detector(num_hands=NUM_HANDS)
    fig, ax = init_3d_figure()

    last_plot_time = 0.0
    plot_interval = 0.03  # 控制 matplotlib 刷新频率，约 30 FPS 上限

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("读取摄像头画面失败，停止检测。")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            detection_result = detector.detect(mp_image)

            # OpenCV 显示 2D 检测结果
            annotated_rgb = draw_landmarks_on_image(rgb_frame, detection_result)
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
            cv2.imshow("MediaPipe Hand Landmarks", annotated_bgr)

            # Matplotlib 实时刷新 3D 图
            now = time.time()
            if now - last_plot_time >= plot_interval:
                update_3d_plot(ax, detection_result, hand_index=0)
                plt.pause(0.001)
                last_plot_time = now

            # 如果 matplotlib 窗口被关掉，也退出
            if not plt.fignum_exists(fig.number):
                break

            # 按 q 退出
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()
        plt.ioff()
        plt.close("all")


if __name__ == "__main__":
    main()