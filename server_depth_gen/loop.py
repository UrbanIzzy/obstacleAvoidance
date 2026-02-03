import cv2
import torch
import numpy as np
import time

# --- CONFIGURATION ---
WINDOWS_IP = "172.25.0.1"  # REPLACE THIS
URL = f"http://{WINDOWS_IP}:5000/video_feed"
THRESHOLD_DISTANCE = 0.6     # 0.0 (Far) to 1.0 (Close). Higher = Objects must be closer to trigger warning.

# --- 1. LOAD AI MODEL ---
print("Loading MiDaS Small (This takes a minute on first run)...")
# We use MiDaS v2.1 Small because it is fast enough for CPUs (~20-30 FPS)
model_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", model_type)

device = torch.device("cpu") # Force CPU (unless you have GPU setup in WSL)
midas.to(device)
midas.eval()

# Load the image transform pipeline (Resize -> Normalize)
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# --- 2. CONNECT TO VIDEO ---
print(f"Connecting to tactical eye at {URL}...")
cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not connect to stream.")
    exit()

print("Tactical Layer Active. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    frame = cv2.resize(frame, (640, 480))
    if not ret:
        print("Stream ended")
        break

    # --- 3. AI INFERENCE (DEPTH GENERATION) ---
    # Prepare image
    input_batch = transform(frame).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)

        # Resize result to match original video size
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=frame.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    # Convert to 0-1 range (Normalized) for easier logic
    # 0.0 = Far, 1.0 = Close
    depth_map = prediction.cpu().numpy()
    depth_min = depth_map.min()
    depth_max = depth_map.max()
    depth_norm = (depth_map - depth_min) / (depth_max - depth_min)

    # --- 4. NAVIGATION LOGIC (THE BRAIN) ---
    height, width = depth_norm.shape
    one_third = width // 3

    # Calculate average "Closeness" for each zone
    # We focus on the CENTER of the image height (walking path), not the ceiling
    roi_top = int(height * 0.3)
    roi_bottom = int(height * 0.8)
    
    left_zone   = depth_norm[roi_top:roi_bottom, :one_third].mean()
    center_zone = depth_norm[roi_top:roi_bottom, one_third : 2*one_third].mean()
    right_zone  = depth_norm[roi_top:roi_bottom, 2*one_third:].mean()

    # Decision Tree
    zones = {"Left": left_zone, "Center": center_zone, "Right": right_zone}
    
    # "Safest" is the lowest value (Farthest away)
    best_path = min(zones, key=zones.get)
    
    # Check if we are trapped (Everything is too close)
    if min(zones.values()) > THRESHOLD_DISTANCE:
        command = "BLOCKED - STOP"
        color = (0, 0, 255) # Red
    else:
        command = f"Go {best_path}"
        color = (0, 255, 0) # Green

    # --- 5. VISUALIZATION ---
    # Create a nice colored depth map
    depth_visual = (depth_norm * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(depth_visual, cv2.COLORMAP_MAGMA)

    # Add Text Overlay
    cv2.putText(frame, f"CMD: {command}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, f"L:{left_zone:.2f} C:{center_zone:.2f} R:{right_zone:.2f}", (50, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Combine Side-by-Side
    combined = np.hstack((frame, depth_color))
    
    cv2.imshow("Tactical Layer (WSL)", combined)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
