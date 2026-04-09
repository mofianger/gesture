import socket
import time
import cv2

PI_IP = "192.168.137.201"   # 改成树莓派实际IP
PI_PORT = 5000

SOURCE = 0                 # 0=电脑摄像头；也可以改成 "test.mp4"
TARGET_SIZE = (480, 320)   # (width, height)
JPEG_QUALITY = 60
TARGET_FPS = 30

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise RuntimeError("无法打开视频源")

frame_interval = 1.0 / TARGET_FPS
last_send = time.time()

print(f"Sending to {PI_IP}:{PI_PORT}")

while True:
    ret, frame = cap.read()

    # 如果是视频文件读到结尾，就从头再播
    if not ret:
        if isinstance(SOURCE, str):
            cap.release()
            cap = cv2.VideoCapture(SOURCE)
            continue
        else:
            print("读取摄像头失败")
            break

    frame = cv2.resize(frame, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        continue

    payload = encoded.tobytes()

    # 单包过大时先跳过，避免 UDP 发不出去
    if len(payload) > 65000:
        print(f"frame too large: {len(payload)} bytes, lower JPEG_QUALITY")
        continue

    sock.sendto(payload, (PI_IP, PI_PORT))

    # PC 本地也显示一下发送的画面
    cv2.putText(frame, f"TX -> {PI_IP}:{PI_PORT}  {len(payload)} bytes",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("PC Sender", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):
        break

    # 简单控帧率
    now = time.time()
    sleep_time = frame_interval - (now - last_send)
    if sleep_time > 0:
        time.sleep(sleep_time)
    last_send = time.time()

cap.release()
cv2.destroyAllWindows()
sock.close()