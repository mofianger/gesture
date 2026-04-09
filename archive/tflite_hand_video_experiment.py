import argparse
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    # Preferred newer package
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    # Fallback older package on Raspberry Pi
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter


STOP = object()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark hand_landmarks_detector.tflite without MediaPipe. "
            "This experiment uses a fixed ROI or center crop, so it measures "
            "landmark-model throughput only."
        )
    )
    parser.add_argument("input", help="Path to input video, or camera index like 0")
    parser.add_argument(
        "--model",
        default="hand_landmarks_detector.tflite",
        help="Path to hand_landmarks_detector.tflite",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional JSONL output path for per-frame landmarks",
    )
    parser.add_argument(
        "--output-video",
        default=None,
        help="Optional annotated output video path",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display annotated frames",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="TFLite CPU threads for a single interpreter",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel interpreter workers. Start with 1; try 2 for throughput tests.",
    )
    parser.add_argument(
        "--queue-size",
        type=int,
        default=8,
        help="Queue size between reader and workers",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Flip frame horizontally before processing",
    )
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Fixed ROI as x,y,w,h in normalized coords, e.g. 0.25,0.15,0.5,0.7",
    )
    parser.add_argument(
        "--roi-scale",
        type=float,
        default=1.0,
        help="Extra scale applied around the fixed ROI center",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames, 0 means all frames",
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


def extract_roi(frame_bgr, roi_norm, roi_scale, input_size=224):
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


def decode_landmarks(output_flat, roi_px):
    x0, y0, roi_w, roi_h = roi_px
    pts = output_flat.reshape(21, 3)
    out = []
    for idx, (x, y, z) in enumerate(pts):
        # Experimental assumption: x/y are normalized in ROI coordinates.
        px = float(x0 + x * roi_w)
        py = float(y0 + y * roi_h)
        out.append({
            "id": idx,
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "pixel_x": px,
            "pixel_y": py,
        })
    return out


def draw_landmarks(frame, landmarks):
    for p in landmarks:
        x = int(round(p["pixel_x"]))
        y = int(round(p["pixel_y"]))
        if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)


def worker_loop(worker_id, model_path, num_threads, in_q, out_q, stop_event):
    interpreter = Interpreter(model_path=model_path, num_threads=num_threads)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = tuple(int(v) for v in input_details[0]["shape"])
    if input_shape != (1, 224, 224, 3):
        raise RuntimeError(f"Unexpected model input shape: {input_shape}")

    while not stop_event.is_set():
        item = in_q.get()
        if item is STOP:
            in_q.task_done()
            break
        frame_index, timestamp_ms, frame_bgr, roi_norm, roi_scale = item
        try:
            model_input, roi_px = extract_roi(frame_bgr, roi_norm, roi_scale, input_size=224)
            t0 = time.perf_counter()
            interpreter.set_tensor(input_details[0]["index"], model_input)
            interpreter.invoke()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            out0 = interpreter.get_tensor(output_details[0]["index"])
            landmarks = decode_landmarks(out0[0], roi_px)
            scores = []
            for od in output_details[1:]:
                tensor = interpreter.get_tensor(od["index"])
                scores.append(float(np.ravel(tensor)[0]))

            out_q.put({
                "frame_index": frame_index,
                "timestamp_ms": timestamp_ms,
                "infer_ms": infer_ms,
                "roi_px": roi_px,
                "landmarks": landmarks,
                "scores": scores,
                "frame": frame_bgr,
                "worker_id": worker_id,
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
            args=(worker_id, str(model_path), args.num_threads, in_q, out_q, stop_event),
            daemon=True,
        )
        t.start()
        workers.append(t)

    infer_times = []
    pipeline_times = []
    submitted = 0
    completed = 0
    start_wall = time.perf_counter()

    try:
        frame_index = 0
        while True:
            if args.max_frames and frame_index >= args.max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if args.flip:
                frame = cv2.flip(frame, 1)
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            t0 = time.perf_counter()
            in_q.put((frame_index, timestamp_ms, frame, roi_norm, args.roi_scale))
            pipeline_times.append((frame_index, t0))
            submitted += 1
            frame_index += 1

        for _ in workers:
            in_q.put(STOP)

        pending_start = {idx: t0 for idx, t0 in pipeline_times}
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
                    "scores": result["scores"],
                    "landmarks": result["landmarks"],
                }
                output_json_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            frame = result["frame"]
            x0, y0, w, h = result["roi_px"]
            cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (255, 0, 0), 1)
            draw_landmarks(frame, result["landmarks"])
            cv2.putText(
                frame,
                f"infer={result['infer_ms']:.1f}ms worker={result['worker_id']}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if video_writer is not None:
                video_writer.write(frame)
            if args.display:
                cv2.imshow("TFLite Hand Landmark Experiment", frame)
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


def main():
    args = parse_args()
    process_video(args)


if __name__ == "__main__":
    main()
