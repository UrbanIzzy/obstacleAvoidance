import cv2
import torch
import numpy as np
import time

# --- CONFIG ---
WINDOWS_IP = "172.25.0.1" 
URL = f"http://{WINDOWS_IP}:5000/video_feed"

# --- AI SETUP ---
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)
midas.to("cpu").eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

# Initialize camera with a tiny buffer
cap = cv2.VideoCapture(URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Starting... Press 'q' on the window to quit.")

while cap.isOpened():
    start_time = time.time()
    # LAG FIX 1: Flush the buffer to get the 'NOW' frame
    # We grab 4 frames and throw them away, then retrieve the 5th
    for _ in range(4):
        cap.grab()
    
    ret, frame = cap.retrieve()
    if not ret: break

    # LAG FIX 2: Shrink image immediately (320x240 is enough for depth)
    frame = cv2.resize(frame, (640, 480))

    # AI Depth Logic
    input_batch = transform(frame).to("cpu")
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1), size=frame.shape[:2], mode="bicubic"
        ).squeeze()

    # Create Depth Image (Colored pixels)
    depth_map = prediction.cpu().numpy()
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-5)
    depth_visual = (depth_norm * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_visual, cv2.COLORMAP_MAGMA)

    # Show result
    cv2.imshow("Tactical View", depth_color)

    # LAG FIX 3: Keep waitKey very low
    if cv2.waitKey(1) == ord('q'):
        break
    dt = time.time() - start_time
    fps = 1.0 / dt if dt > 0 else 0

    print(f"FPS: {fps:.1f} | Latency per frame: {dt*1000:.1f}ms")

cap.release()
cv2.destroyAllWindows()
