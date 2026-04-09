import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import argparse
import json
import socket
import struct
import threading
import time
import multiprocessing as mproc
from pathlib import Path
from queue import Empty, Full

import cv2
import numpy as np
import mediapipe as mp


MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)

SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
RX_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

CHUNK_HEADER_FMT = "<IBB"   # frame_id:uint32, chunk_idx:uint8, chunk_total:uint8
CHUNK_HEADER_SIZE = struct.calcsize(CHUNK_HEADER_FMT)
CHUNK_PAYLOAD = 60


def parse_args():
    parser = argparse.ArgumentParser(
        description="Receive UDP JPEG stream, run MediaPipe Hands, display in main process, and send 3D landmarks over BLE in a child process."
    )
    parser.add_argument("--listen-ip", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--flip", action="store_true", help="Horizontally flip before inference/display")
    parser.add_argument("--output-json", default="hand_stream_landmarks.jsonl")
    parser.add_argument("--no-json", action="store_true", help="Disable JSONL output")
    parser.add_argument("--max-num-hands", type=int, default=1)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--ble-name", default="Pi-Hand-Controller")
    return parser.parse_args()


def handedness_to_label(handedness):
    if not handedness or not handedness.classification:
        return "Unknown"
    return handedness.classification[0].label


def handedness_code(handedness):
    label = handedness_to_label(handedness)
    if label == "Left":
        return 1
    if label == "Right":
        return 2
    return 0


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
    mp.solutions.drawing_utils.draw_landmarks(
        image,
        hand_landmarks,
        mp.solutions.hands.HAND_CONNECTIONS,
        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
        mp.solutions.drawing_styles.get_default_hand_connections_style(),
    )
    draw_handedness_label(image, hand_landmarks, handedness_label)


def landmarks_to_dict_list(landmarks):
    return [
        {"id": idx, "x": lm.x, "y": lm.y, "z": lm.z}
        for idx, lm in enumerate(landmarks.landmark)
    ]


def world_landmarks_to_dict_list(world_landmarks):
    return [
        {"id": idx, "x": lm.x, "y": lm.y, "z": lm.z}
        for idx, lm in enumerate(world_landmarks.landmark)
    ]


def build_frame_record(frame_index, recv_timestamp_ms, frame_shape, results, processing_time_ms):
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
                    "x": lm.x * frame_width,
                    "y": lm.y * frame_height,
                    "z": lm.z,
                }
                for idx, lm in enumerate(hand_landmarks.landmark)
            ],
            "world_landmarks": (
                world_landmarks_to_dict_list(world_landmarks) if world_landmarks else []
            ),
        }
        hands.append(hand_record)

    return {
        "frame_index": frame_index,
        "recv_timestamp_ms": recv_timestamp_ms,
        "processing_time_ms": round(processing_time_ms, 3),
        "frame_width": frame_width,
        "frame_height": frame_height,
        "num_hands": len(hands),
        "hands": hands,
    }


def pack_world_landmarks_payload(results):
    """
    BLE payload:
    [0] hand_present: uint8
    [1] handedness : uint8 (0 unknown, 1 left, 2 right)
    [2:] 21*3 个 int16, 每个值 = world_landmark * 1000
    无手时长度 2 bytes
    有手时长度 128 bytes
    """
    world_list = results.multi_hand_world_landmarks or []
    handedness_list = results.multi_handedness or []

    if not world_list:
        return bytes([0, 0])

    world_landmarks = world_list[0]
    handedness = handedness_list[0] if len(handedness_list) > 0 else None
    hcode = handedness_code(handedness)

    values = []
    for lm in world_landmarks.landmark:
        values.extend([
            int(np.clip(round(lm.x * 1000), -32768, 32767)),
            int(np.clip(round(lm.y * 1000), -32768, 32767)),
            int(np.clip(round(lm.z * 1000), -32768, 32767)),
        ])

    return struct.pack("<BB63h", 1, hcode, *values)


def put_latest_ble_payload(ble_queue, frame_id, payload):
    if ble_queue is None:
        return

    try:
        while True:
            ble_queue.get_nowait()
    except Empty:
        pass

    try:
        ble_queue.put_nowait((frame_id, payload))
    except Full:
        pass


class LatestFrameBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.recv_timestamp_ms = 0
        self.addr = None
        self.payload_size = 0

        self.rx_count = 0
        self.rx_fps = 0.0
        self._rx_count_window = 0
        self._rx_t0 = time.time()

    def put(self, frame, addr, payload_size):
        now = time.time()
        with self.lock:
            self.frame = frame
            self.frame_id += 1
            self.recv_timestamp_ms = int(now * 1000)
            self.addr = addr
            self.payload_size = payload_size

            self.rx_count += 1
            self._rx_count_window += 1
            dt = now - self._rx_t0
            if dt >= 1.0:
                self.rx_fps = self._rx_count_window / dt
                self._rx_count_window = 0
                self._rx_t0 = now

    def get_if_new(self, last_frame_id):
        with self.lock:
            if self.frame is None or self.frame_id == last_frame_id:
                return None

            return {
                "frame": self.frame.copy(),
                "frame_id": self.frame_id,
                "recv_timestamp_ms": self.recv_timestamp_ms,
                "addr": self.addr,
                "payload_size": self.payload_size,
                "rx_fps": self.rx_fps,
            }


class LatestDisplayBuffer:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = -1

    def put(self, frame, frame_id):
        with self.lock:
            self.frame = frame
            self.frame_id = frame_id

    def get_if_new(self, last_frame_id):
        with self.lock:
            if self.frame is None or self.frame_id == last_frame_id:
                return None
            return self.frame.copy(), self.frame_id


def receiver_worker(shared, stop_event, listen_ip, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((listen_ip, port))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    sock.settimeout(0.5)

    print(f"[Receiver] Listening on {listen_ip}:{port}")

    try:
        while not stop_event.is_set():
            try:
                data, addr = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            arr = np.frombuffer(data, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            shared.put(frame, addr, len(data))
    finally:
        sock.close()
        print("[Receiver] Stopped")


def mediapipe_worker(shared, display_buf, ble_queue, stop_event, args):
    output_json_path = Path(args.output_json)
    if not args.no_json:
        output_json_path.parent.mkdir(parents=True, exist_ok=True)

    last_frame_id = -1
    infer_count_window = 0
    infer_fps = 0.0
    infer_t0 = time.time()
    frame_index = 0
    processing_times_ms = []

    json_file = None
    if not args.no_json:
        json_file = output_json_path.open("w", encoding="utf-8")

    try:
        with mp.solutions.hands.Hands(
            static_image_mode=False,
            model_complexity=0,
            max_num_hands=args.max_num_hands,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as hands:
            print("[MediaPipe] Started")

            while not stop_event.is_set():
                packet = shared.get_if_new(last_frame_id)
                if packet is None:
                    time.sleep(0.001)
                    continue

                last_frame_id = packet["frame_id"]
                frame = packet["frame"]

                if args.flip:
                    frame = cv2.flip(frame, 1)

                t_start = time.perf_counter()

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = hands.process(rgb_frame)
                rgb_frame.flags.writeable = True

                payload = pack_world_landmarks_payload(results)
                put_latest_ble_payload(ble_queue, frame_index, payload)

                processing_time_ms = (time.perf_counter() - t_start) * 1000.0
                processing_times_ms.append(processing_time_ms)

                infer_count_window += 1
                now = time.time()
                dt = now - infer_t0
                if dt >= 1.0:
                    infer_fps = infer_count_window / dt
                    infer_count_window = 0
                    infer_t0 = now

                if args.display:
                    annotated = frame.copy()

                    if results.multi_hand_landmarks:
                        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                            handedness = (
                                results.multi_handedness[hand_idx]
                                if results.multi_handedness and hand_idx < len(results.multi_handedness)
                                else None
                            )
                            draw_landmarks_on_image(
                                annotated,
                                hand_landmarks,
                                handedness_to_label(handedness),
                            )

                    delay_ms = int(time.time() * 1000) - packet["recv_timestamp_ms"]

                    cv2.putText(
                        annotated,
                        f"RX FPS: {packet['rx_fps']:.1f}  Infer FPS: {infer_fps:.1f}",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )
                    cv2.putText(
                        annotated,
                        f"Proc: {processing_time_ms:.1f} ms  Delay: {delay_ms} ms",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )

                    display_buf.put(annotated, frame_index)

                if json_file is not None:
                    frame_record = build_frame_record(
                        frame_index=frame_index,
                        recv_timestamp_ms=packet["recv_timestamp_ms"],
                        frame_shape=frame.shape,
                        results=results,
                        processing_time_ms=processing_time_ms,
                    )
                    json_file.write(json.dumps(frame_record, ensure_ascii=False) + "\n")

                frame_index += 1

    finally:
        if json_file is not None:
            json_file.close()
        print("[MediaPipe] Stopped")

    if processing_times_ms:
        arr = np.array(processing_times_ms, dtype=np.float64)
        avg_time_ms = float(np.mean(arr))
        min_time_ms = float(np.min(arr))
        max_time_ms = float(np.max(arr))
        p95_time_ms = float(np.percentile(arr, 95))
        effective_fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0.0

        print(f"Frames processed: {len(arr)}")
        print(f"Average processing time: {avg_time_ms:.3f} ms/frame")
        print(f"Min processing time: {min_time_ms:.3f} ms/frame")
        print(f"Max processing time: {max_time_ms:.3f} ms/frame")
        print(f"P95 processing time: {p95_time_ms:.3f} ms/frame")
        print(f"Estimated processing FPS: {effective_fps:.2f}")


def ble_process_main(ble_queue, ble_name):
    from gi.repository import GLib
    from bluezero import adapter, peripheral, device

    state = {
        "tx_char": None,
        "latest_frame_id": -1,
        "latest_payload": None,
        "last_sent_frame_id": -1,
    }

    def on_connect(dev: device.Device):
        print("[BLE] Connected:", dev.address, flush=True)

    def on_disconnect(adapter_addr, dev_addr):
        print("[BLE] Disconnected:", dev_addr, flush=True)
        state["tx_char"] = None

    def on_notify_enabled(notifying, characteristic):
        print("[BLE] Notify enabled:", notifying, flush=True)
        state["tx_char"] = characteristic if notifying else None

    def on_rx_write(value, options):
        try:
            print("[BLE] PC -> Pi:", bytes(value).decode("utf-8", errors="ignore"), flush=True)
        except Exception:
            print("[BLE] PC -> Pi raw:", value, flush=True)

    def send_packet(packet: bytes):
        tx_char = state["tx_char"]
        if tx_char is None:
            return

        data_list = list(packet)

        try:
            tx_char.set_value(data_list)
        except Exception:
            pass

        try:
            tx_char.notify_value(data_list)
        except Exception:
            pass

    def tick():
        while True:
            try:
                frame_id, payload = ble_queue.get_nowait()
                state["latest_frame_id"] = frame_id
                state["latest_payload"] = payload
            except Empty:
                break

        tx_char = state["tx_char"]
        frame_id = state["latest_frame_id"]
        payload = state["latest_payload"]

        if tx_char is None or frame_id < 0 or payload is None:
            return True

        if frame_id == state["last_sent_frame_id"]:
            return True

        chunks = [
            payload[i:i + CHUNK_PAYLOAD]
            for i in range(0, len(payload), CHUNK_PAYLOAD)
        ]
        total = len(chunks)

        for idx, chunk in enumerate(chunks):
            packet = struct.pack(CHUNK_HEADER_FMT, frame_id, idx, total) + chunk
            send_packet(packet)

        state["last_sent_frame_id"] = frame_id
        return True

    adapters = list(adapter.Adapter.available())
    if not adapters:
        print("[BLE] No BLE adapter found", flush=True)
        return

    first_adapter = adapters[0]
    adapter_addr = first_adapter.address if hasattr(first_adapter, "address") else first_adapter

    ble = peripheral.Peripheral(adapter_addr, local_name=ble_name)

    ble.add_service(srv_id=1, uuid=SERVICE_UUID, primary=True)

    ble.add_characteristic(
        srv_id=1,
        chr_id=1,
        uuid=RX_UUID,
        value=[],
        notifying=False,
        flags=["write", "write-without-response"],
        write_callback=on_rx_write,
        read_callback=None,
        notify_callback=None,
    )

    ble.add_characteristic(
        srv_id=1,
        chr_id=2,
        uuid=TX_UUID,
        value=[],
        notifying=False,
        flags=["notify"],
        write_callback=None,
        read_callback=None,
        notify_callback=on_notify_enabled,
    )

    ble.on_connect = on_connect
    ble.on_disconnect = on_disconnect

    GLib.timeout_add(30, tick)

    print(f"[BLE] Advertising as {ble_name}", flush=True)
    ble.publish()


def display_loop(display_buf, stop_event):
    last_frame_id = -1
    window_name = "Raspberry Pi MediaPipe Hands"

    while not stop_event.is_set():
        item = display_buf.get_if_new(last_frame_id)
        if item is None:
            time.sleep(0.005)
            continue

        frame, frame_id = item
        last_frame_id = frame_id

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            stop_event.set()
            break

    cv2.destroyAllWindows()


def main():
    args = parse_args()

    shared = LatestFrameBuffer()
    display_buf = LatestDisplayBuffer()
    stop_event = threading.Event()
    ble_queue = mproc.Queue(maxsize=1)

    t_recv = threading.Thread(
        target=receiver_worker,
        args=(shared, stop_event, args.listen_ip, args.port),
        daemon=True,
    )
    t_mp = threading.Thread(
        target=mediapipe_worker,
        args=(shared, display_buf, ble_queue, stop_event, args),
        daemon=True,
    )

    ble_proc = mproc.Process(
        target=ble_process_main,
        args=(ble_queue, args.ble_name),
        daemon=True,
    )

    ble_proc.start()
    t_recv.start()
    t_mp.start()

    try:
        if args.display:
            display_loop(display_buf, stop_event)
        else:
            while not stop_event.is_set():
                time.sleep(0.2)
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        stop_event.set()
        t_recv.join(timeout=1.0)
        t_mp.join(timeout=1.0)

        if ble_proc.is_alive():
            ble_proc.terminate()
            ble_proc.join(timeout=1.0)

        print("Exit.")


if __name__ == "__main__":
    mproc.set_start_method("spawn", force=True)
    main()