import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter

models = [
    "models/hand_detector.tflite",
    "models/hand_landmarks_detector.tflite",
    "models/hand_landmark_lite.tflite",
    "models/palm_detection_lite.tflite",
]

for model_path in models:
    print(f"\n=== {model_path} ===")
    interpreter = Interpreter(model_path=model_path, num_threads=4)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("input_details:")
    for x in input_details:
        print(x)

    print("output_details:")
    for x in output_details:
        print(x)

    inp = input_details[0]
    x = np.zeros(inp["shape"], dtype=inp["dtype"])

    interpreter.set_tensor(inp["index"], x)

    t0 = time.perf_counter()
    interpreter.invoke()
    t1 = time.perf_counter()

    print(f"inference time: {(t1 - t0)*1000:.2f} ms")

    for i, out in enumerate(output_details):
        y = interpreter.get_tensor(out["index"])
        print(f"output[{i}] shape={y.shape}, dtype={y.dtype}")