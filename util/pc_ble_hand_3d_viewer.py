import asyncio
import struct
import threading
import numpy as np
from bleak import BleakScanner, BleakClient

from PyQt5 import QtCore, QtWidgets
import pyqtgraph.opengl as gl

# ===== 你的设备配置 =====
DEVICE_NAME = "Pi-Hand-Controller"
DEVICE_ADDRESS = "D8:3A:DD:50:77:1C"   # 先用你日志里已经扫到的地址
SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
TX_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

CHUNK_HEADER_FMT = "<IBB"
CHUNK_HEADER_SIZE = struct.calcsize(CHUNK_HEADER_FMT)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

assembled_lock = threading.Lock()
latest_points = np.full((21, 3), np.nan, dtype=np.float32)
latest_handedness = 0
frame_buffers = {}

stop_flag = threading.Event()


def decode_payload(payload: bytes):
    global latest_points, latest_handedness

    if len(payload) < 2:
        return

    hand_present = payload[0]
    handedness = payload[1]

    if hand_present == 0:
        with assembled_lock:
            latest_points = np.full((21, 3), np.nan, dtype=np.float32)
            latest_handedness = 0
        return

    expected = 2 + 21 * 3 * 2
    if len(payload) != expected:
        return

    coords = np.frombuffer(payload[2:], dtype="<i2").astype(np.float32).reshape(21, 3) / 1000.0
    coords[:, 1] *= -1
    coords[:, 2] *= -1

    with assembled_lock:
        latest_points = coords
        latest_handedness = handedness


def handle_notify(_, data: bytearray):
    raw = bytes(data)
    if len(raw) < CHUNK_HEADER_SIZE:
        return

    frame_id, chunk_idx, chunk_total = struct.unpack(CHUNK_HEADER_FMT, raw[:CHUNK_HEADER_SIZE])
    chunk = raw[CHUNK_HEADER_SIZE:]

    entry = frame_buffers.setdefault(frame_id, {"total": chunk_total, "parts": {}})
    entry["parts"][chunk_idx] = chunk

    if len(entry["parts"]) == entry["total"]:
        payload = b"".join(entry["parts"][i] for i in range(entry["total"]))
        decode_payload(payload)

        old_keys = [k for k in frame_buffers.keys() if k <= frame_id]
        for k in old_keys:
            frame_buffers.pop(k, None)


async def find_target():
    # 1) 先按固定地址找
    if DEVICE_ADDRESS:
        dev = await BleakScanner.find_device_by_address(DEVICE_ADDRESS, timeout=8.0)
        if dev is not None:
            print(f"[BLE] Found by address: {dev.address} name={dev.name}")
            return dev

    # 2) 再按名字找
    dev = await BleakScanner.find_device_by_name(DEVICE_NAME, timeout=8.0)
    if dev is not None:
        print(f"[BLE] Found by name: {dev.address} name={dev.name}")
        return dev

    # 3) 最后做一次完整扫描，打印可见设备，便于调试
    print("[BLE] Full scan...")
    devices = await BleakScanner.discover(timeout=8.0)
    for d in devices:
        print("Found:", d.name, d.address)
        if d.address == DEVICE_ADDRESS:
            return d
        if d.name == DEVICE_NAME:
            return d

    return None


async def connect_once():
    disconnected_event = asyncio.Event()

    def on_disconnect(_client):
        print("[BLE] Disconnected")
        disconnected_event.set()

    target = await find_target()
    if target is None:
        print("[BLE] Target not found this round")
        return False

    print(f"[BLE] Connecting: {target.name} {target.address}")

    client = BleakClient(
        target,
        disconnected_callback=on_disconnect,
        services=[SERVICE_UUID],   # Windows 上通常能减少服务枚举时间
        timeout=15.0,
    )

    try:
        await client.connect()
        print("[BLE] Connected =", client.is_connected)

        await client.start_notify(TX_UUID, handle_notify)
        print("[BLE] Notify subscribed")

        # 等待直到断开，或外部要求停止
        while client.is_connected and not stop_flag.is_set():
            await asyncio.sleep(0.5)

        return True

    finally:
        try:
            if client.is_connected:
                await client.disconnect()
        except Exception:
            pass


async def ble_loop_forever():
    retry_delay = 1.0

    while not stop_flag.is_set():
        try:
            ok = await connect_once()
            retry_delay = 1.0 if ok else min(retry_delay * 1.5, 8.0)

        except asyncio.CancelledError:
            print("[BLE] Connect cancelled, retrying...")
            retry_delay = min(retry_delay * 1.5, 8.0)

        except Exception as e:
            print(f"[BLE] Error: {type(e).__name__}: {e}")
            retry_delay = min(retry_delay * 1.5, 8.0)

        if stop_flag.is_set():
            break

        print(f"[BLE] Retry in {retry_delay:.1f}s")
        await asyncio.sleep(retry_delay)


def ble_thread_main():
    asyncio.run(ble_loop_forever())


class Hand3DViewer:
    def __init__(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.view = gl.GLViewWidget()
        self.view.setWindowTitle("BLE Hand 3D Viewer")
        self.view.resize(1000, 800)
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

        self.lines = []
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

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.refresh)
        self.timer.start(30)

        self.view.show()

    def empty_positions(self, n):
        return np.full((n, 3), np.nan, dtype=np.float32)

    def refresh(self):
        with assembled_lock:
            pts = latest_points.copy()
            handedness = latest_handedness

        self.points.setData(pos=pts)

        for line, (s, e) in zip(self.lines, CONNECTIONS):
            if np.isnan(pts).all():
                line.setData(pos=self.empty_positions(2))
            else:
                line.setData(pos=pts[[s, e]])

        title = "BLE Hand 3D Viewer"
        if handedness == 1:
            title += " - Left"
        elif handedness == 2:
            title += " - Right"
        self.view.setWindowTitle(title)

    def run(self):
        self.app.exec_()


if __name__ == "__main__":
    threading.Thread(target=ble_thread_main, daemon=True).start()
    viewer = Hand3DViewer()
    viewer.run()