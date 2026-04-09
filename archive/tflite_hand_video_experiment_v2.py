import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter

STOP = object()
INPUT_SIZE = 224
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark hand_landmarks_detector.tflite without MediaPipe. "
            "This experiment uses a fixed ROI or center crop, so it measures "
            "landmark-model throughput only."
        )
    )
    parser.add_argument("input", help="Path to input video, or camera index like 0")
    parser.add_argument("--model", default="models/hand_landmark_lite.tflite")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-video", default=None)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--queue-size", type=int, default=8)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--roi", type=str, default=None,
                        help="Fixed ROI as x,y,w,h in normalized coords, e.g. 0.25,0.15,0.5,0.7")
    parser.add_argument("--roi-scale", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--landmark-output-index",
        type=int,
        default=0,
        help="Which output tensor index (among output_details) contains 63 landmark floats. Usually 0.",
    )
    parser.add_argument(
        "--coord-mode",
        choices=["auto", "pixels", "normalized"],
        default="auto",
        help="Interpret landmark x/y as crop pixels, or normalized crop coordinates. auto tries to infer.",
    )
    parser.add_argument(
        "--draw-connections",
        action="store_true",
        help="Draw hand skeleton lines in addition to points.",
    )
    return parser.parse_args()


def open_capture(input_arg: str):
    if input_arg.isdigit():
        cap = cv2.VideoCapture(int(input_arg))
    else:
        cap = cv2.VideoCapture(input_arg)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input: {input_arg}")
    return cap


def parse_roi(roi_text):
    if not roi_text:
        return None
    vals = [float(v.strip()) for v in roi_text.split(",")]
    if len(vals) != 4:
        raise ValueError("--roi must be x,y,w,h in normalized coordinates")
    x, y, w, h = vals
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError("--roi values must be normalized and valid")
    return x, y, w, h


def square_roi_from_fixed(frame_w, frame_h, roi_norm, roi_scale=1.0):
    if roi_norm is None:
        side = min(frame_w, frame_h)
        x0 = (frame_w - side) // 2
        y0 = (frame_h - side) // 2
        return x0, y0, side, side

    x, y, w, h = roi_norm
    cx = (x + w / 2.0) * frame_w
    cy = (y + h / 2.0) * frame_h
    side = max(w * frame_w, h * frame_h) * roi_scale
    side = max(8.0, min(side, float(max(frame_w, frame_h))))

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    side_i = int(round(side))

    x0 = max(0, min(x0, frame_w - 1))
    y0 = max(0, min(y0, frame_h - 1))
    x1 = min(frame_w, x0 + side_i)
    y1 = min(frame_h, y0 + side_i)
    side_i = min(x1 - x0, y1 - y0)
    return x0, y0, side_i, side_i


def extract_roi(frame_bgr, roi_norm, roi_scale, input_size=INPUT_SIZE):
    h, w = frame_bgr.shape[:2]
    x0, y0, side, side2 = square_roi_from_fixed(w, h, roi_norm, roi_scale)
    crop = frame_bgr[y0:y0 + side2, x0:x0 + side]
    if crop.size == 0:
        raise ValueError("ROI crop is empty")
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    x = resized.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    return x, (x0, y0, side, side2)


def infer_coord_mode(pts_xy, input_size=INPUT_SIZE):
    finite = np.isfinite(pts_xy).all(axis=1)
    vals = pts_xy[finite]
    if vals.size == 0:
        return "pixels"

    x = vals[:, 0]
    y = vals[:, 1]
    frac_norm = np.mean((x >= -0.5) & (x <= 1.5) & (y >= -0.5) & (y <= 1.5))
    frac_pix = np.mean((x >= -32.0) & (x <= input_size + 32.0) & (y >= -32.0) & (y <= input_size + 32.0))

    if frac_norm >= 0.8:
        return "normalized"
    if frac_pix >= 0.8:
        return "pixels"
    return "pixels"



def decode_landmarks(output_flat, roi_px, coord_mode="auto", input_size=INPUT_SIZE):
    x0, y0, roi_w, roi_h = roi_px
    pts = np.asarray(output_flat, dtype=np.float32).reshape(21, 3)

    mode = coord_mode
    if mode == "auto":
        mode = infer_coord_mode(pts[:, :2], input_size=input_size)

    out = []
    for idx, (x, y, z) in enumerate(pts):
        if mode == "normalized":
            px = float(x0 + x * roi_w)
            py = float(y0 + y * roi_h)
        else:
            px = float(x0 + (x / input_size) * roi_w)
            py = float(y0 + (y / input_size) * roi_h)

        out.append({
            "id": idx,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "pixel_x": px,
            "pixel_y": py,
        })
    return out, mode



def draw_landmarks(frame, landmarks, draw_connections=False):
    points = []
    for p in landmarks:
        x = int(round(p["pixel_x"]))
        y = int(round(p["pixel_y"]))
        points.append((x, y))
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

    if draw_connections and len(points) == 21:
        for a, b in CONNECTIONS:
            x1, y1 = points[a]
            x2, y2 = points[b]
            if 0 <= x1 < frame.shape[1] and 0 <= y1 < frame.shape[0] and 0 <= x2 < frame.shape[1] and 0 <= y2 < frame.shape[0]:
                cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 255), 1, cv2.LINE_AA)



def worker_loop(worker_id, model_path, num_threads, landmark_output_index, coord_mode, in_q, out_q, stop_event):
    interpreter = Interpreter(model_path=model_path, num_threads=num_threads)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = tuple(int(v) for v in input_details[0]["shape"])
    if input_shape != (1, INPUT_SIZE, INPUT_SIZE, 3):
        raise RuntimeError(f"Unexpected model input shape: {input_shape}")
    if not (0 <= landmark_output_index < len(output_details)):
        raise RuntimeError(f"landmark_output_index out of range: {landmark_output_index}")

    while not stop_event.is_set():
        item = in_q.get()
        if item is STOP:
            in_q.task_done()
            break
        frame_index, timestamp_ms, frame_bgr, roi_norm, roi_scale = item
        try:
            model_input, roi_px = extract_roi(frame_bgr, roi_norm, roi_scale, input_size=INPUT_SIZE)
            t0 = time.perf_counter()
            interpreter.set_tensor(input_details[0]["index"], model_input)
            interpreter.invoke()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            lm_tensor = interpreter.get_tensor(output_details[landmark_output_index]["index"])
            landmarks, used_mode = decode_landmarks(
                lm_tensor[0], roi_px, coord_mode=coord_mode, input_size=INPUT_SIZE
            )
            aux_outputs = []
            for i, od in enumerate(output_details):
                tensor = interpreter.get_tensor(od["index"])
                aux_outputs.append({
                    "index": i,
                    "shape": list(tensor.shape),
                    "preview": np.ravel(tensor)[:8].astype(float).tolist(),
                })

            out_q.put({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "infer_ms": infer_ms,
                "roi_px": roi_px,
                "landmarks": landmarks,
                "coord_mode": used_mode,
                "frame": frame_bgr,
                "worker_id": worker_id,
                "aux_outputs": aux_outputs,
            })
        finally:
            in_q.task_done()


def create_video_writer(output_path, fps, frame_size):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)


def process_video(args):
    input_path = args.input
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path.resolve()}")

    roi_norm = parse_roi(args.roi)

    cap = open_capture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_json_f = None
    if args.output_json:
        output_json_path = Path(args.output_json)
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_f = output_json_path.open("w", encoding="utf-8")

    video_writer = None
    if args.output_video:
        output_video_path = Path(args.output_video)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = create_video_writer(output_video_path, fps, (frame_width, frame_height))

    in_q = queue.Queue(maxsize=max(1, args.queue_size))
    out_q = queue.Queue()
    stop_event = threading.Event()

    workers = []
    for worker_id in range(args.workers):
        t = threading.Thread(
            target=worker_loop,
            args=(
                worker_id,
                str(model_path),
                args.num_threads,
                args.landmark_output_index,
                args.coord_mode,
                in_q,
                out_q,
                stop_event,
            ),
            daemon=True,
        )
        t.start()
        workers.append(t)

    infer_times = []
    submitted = 0
    completed = 0
    start_wall = time.perf_counter()

    try:
        frame_index = 0
        pending_start = {}
        while True:
            if args.max_frames and frame_index >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if args.flip:
                frame = cv2.flip(frame, 1)
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            pending_start[frame_index] = time.perf_counter()
            in_q.put((frame_index, timestamp_ms, frame, roi_norm, args.roi_scale))
            submitted += 1
            frame_index += 1

        for _ in workers:
            in_q.put(STOP)

        while completed < submitted:
            result = out_q.get()
            completed += 1
            infer_times.append(result["infer_ms"])
            total_ms = (time.perf_counter() - pending_start.pop(result["frame_index"])) * 1000.0

            if output_json_f is not None:
                record = {
                    "frame_index": result["frame_index"],
                    "timestamp_ms": result["timestamp_ms"],
                    "worker_id": result["worker_id"],
                    "infer_ms": round(result["infer_ms"], 3),
                    "pipeline_ms": round(total_ms, 3),
                    "roi_px": result["roi_px"],
                    "coord_mode": result["coord_mode"],
                    "landmarks": result["landmarks"],
                    "aux_outputs": result["aux_outputs"],
                }
                output_json_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            frame = result["frame"]
            x0, y0, w, h = result["roi_px"]
            cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (255, 0, 0), 1)
            draw_landmarks(frame, result["landmarks"], draw_connections=args.draw_connections)
            cv2.putText(
                frame,
                f"infer={result['infer_ms']:.1f}ms worker={result['worker_id']} mode={result['coord_mode']}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if video_writer is not None:
                video_writer.write(frame)
            if args.display:
                cv2.imshow("TFLite Hand Landmark Experiment v2", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    stop_event.set()
                    break
    finally:
        stop_event.set()
        cap.release()
        if output_json_f is not None:
            output_json_f.close()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        for t in workers:
            t.join(timeout=1.0)

    wall_s = time.perf_counter() - start_wall
    if infer_times:
        infer_arr = np.array(infer_times, dtype=np.float64)
        avg_infer = float(np.mean(infer_arr))
        p95_infer = float(np.percentile(infer_arr, 95))
        infer_fps = 1000.0 / avg_infer if avg_infer > 0 else 0.0
        throughput_fps = completed / wall_s if wall_s > 0 else 0.0
        print(f"Frames completed: {completed}")
        print(f"Average invoke time: {avg_infer:.3f} ms/frame")
        print(f"P95 invoke time: {p95_infer:.3f} ms/frame")
        print(f"Per-frame infer FPS: {infer_fps:.2f}")
        print(f"End-to-end throughput FPS: {throughput_fps:.2f}")
        print(f"Workers: {args.workers}, num_threads: {args.num_threads}")


if __name__ == "__main__":
    process_video(parse_args())
