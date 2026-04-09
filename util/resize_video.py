import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resize a video to a target resolution."
    )
    parser.add_argument("input", help="Path to the input video.")
    parser.add_argument("output", help="Path to the output video.")
    parser.add_argument("--width", type=int, required=True, help="Target width.")
    parser.add_argument("--height", type=int, required=True, help="Target height.")
    parser.add_argument(
        "--mode",
        choices=["stretch", "fit", "fill"],
        default="fit",
        help="Resize mode: stretch directly, fit with padding, or fill with crop.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional output FPS. Defaults to source FPS.",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec, for example mp4v or XVID.",
    )
    parser.add_argument(
        "--pad-color",
        default="0,0,0",
        help="Padding color for fit mode, format: B,G,R",
    )
    return parser.parse_args()


def parse_pad_color(color_text):
    parts = [part.strip() for part in color_text.split(",")]
    if len(parts) != 3:
        raise ValueError("pad-color must be in B,G,R format, for example 0,0,0")
    return tuple(int(part) for part in parts)


def resize_frame(frame, target_width, target_height, mode, pad_color):
    src_height, src_width = frame.shape[:2]

    if mode == "stretch":
        return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

    src_ratio = src_width / src_height
    target_ratio = target_width / target_height

    if mode == "fit":
        if src_ratio > target_ratio:
            new_width = target_width
            new_height = int(round(target_width / src_ratio))
        else:
            new_height = target_height
            new_width = int(round(target_height * src_ratio))

        resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        canvas = np.full((target_height, target_width, 3), pad_color, dtype=np.uint8)
        x_offset = (target_width - new_width) // 2
        y_offset = (target_height - new_height) // 2
        canvas[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
        return canvas

    if src_ratio > target_ratio:
        new_height = target_height
        new_width = int(round(target_height * src_ratio))
    else:
        new_width = target_width
        new_height = int(round(target_width / src_ratio))

    resized = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    x_offset = max((new_width - target_width) // 2, 0)
    y_offset = max((new_height - target_height) // 2, 0)
    return resized[y_offset:y_offset + target_height, x_offset:x_offset + target_width]


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path.resolve()}")

    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive integers")

    pad_color = parse_pad_color(args.pad_color)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path.resolve()}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    output_fps = args.fps if args.fps and args.fps > 0 else source_fps
    if not output_fps or output_fps <= 0:
        output_fps = 30.0

    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        output_fps,
        (args.width, args.height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_path.resolve()}")

    processed_frames = 0
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            resized_frame = resize_frame(
                frame=frame,
                target_width=args.width,
                target_height=args.height,
                mode=args.mode,
                pad_color=pad_color,
            )
            writer.write(resized_frame)
            processed_frames += 1
    finally:
        cap.release()
        writer.release()

    print(f"Input video: {input_path}")
    print(f"Source resolution: {source_width}x{source_height}")
    print(f"Output video: {output_path}")
    print(f"Target resolution: {args.width}x{args.height}")
    print(f"Resize mode: {args.mode}")
    print(f"Output FPS: {output_fps}")
    print(f"Frames written: {processed_frames}/{frame_count if frame_count > 0 else processed_frames}")
    print("Note: this OpenCV-based script does not preserve the original audio track.")


if __name__ == "__main__":
    main()
