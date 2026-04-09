import socket
import time
import cv2
import numpy as np

LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 5000
BUF_SIZE = 65535

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((LISTEN_IP, LISTEN_PORT))
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)

print(f"Listening on {LISTEN_IP}:{LISTEN_PORT}")

frame_count = 0
t0 = time.time()
fps = 0.0

while True:
    data, addr = sock.recvfrom(BUF_SIZE)

    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        continue

    frame_count += 1
    elapsed = time.time() - t0
    if elapsed >= 1.0:
        fps = frame_count / elapsed
        frame_count = 0
        t0 = time.time()

    cv2.putText(frame, f"RX from {addr[0]}  FPS:{fps:.1f}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Raspberry Pi Receiver", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):   # ESC or q
        break

cv2.destroyAllWindows()
sock.close()