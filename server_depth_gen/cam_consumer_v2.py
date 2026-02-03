import cv2
import socket
import numpy as np
import time
from collections import deque
from depth_calc import DepthEstimator

# --- CONFIGURATION ---
UDP_IP, UDP_PORT = "0.0.0.0", 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1048576)
sock.bind((UDP_IP, UDP_PORT))

# Local FPS Tracking
local_timestamps = deque(maxlen=30)
local_fps = 0.0

# Initialize Depth (Optional)
try:
    depth_engine = DepthEstimator(model_type="MiDaS_small")
    depth_enabled = False
    print("Depth Engine Loaded. Press 'd' to toggle.")
except:
    depth_engine = None
    depth_enabled = False
    print("Depth Engine not found (check 'depth_calc.py'). Running video only.")

print(f"Listening on {UDP_PORT}...")

while True:
    try:
        packet, _ = sock.recvfrom(65536)
        
        # --- 1. LOCAL FPS CALCULATION ---
        current_time = time.time()
        local_timestamps.append(current_time)
        if len(local_timestamps) > 1:
            time_diff = local_timestamps[-1] - local_timestamps[0]
            if time_diff > 0:
                local_fps = (len(local_timestamps) - 1) / time_diff

        # --- 2. DECODE PACKET ---
        stats_len = np.frombuffer(packet[:4], dtype=np.uint32)[0]
        win_stats_str = packet[4:4+stats_len].decode() # <--- Data from Windows
        
        img_data = np.frombuffer(packet[4+stats_len:], dtype=np.uint8)
        frame = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

        if frame is not None:
            # Depth Logic
            if depth_enabled and depth_engine:
                start_d = time.time()
                frame = depth_engine.compute_depth(frame)
                dt = (time.time() - start_d) * 1000
                cv2.putText(frame, f"Depth Time: {dt:.0f}ms", (20, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # --- 3. DISPLAY COMPARISON ---
            # Row 1: What Windows sent (Green)
            cv2.putText(frame, f"WIN {win_stats_str}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Row 2: What WSL actually received (Red)
            cv2.putText(frame, f"WSL RX FPS: {local_fps:.1f}", (20, 75), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("WSL Receiver", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('d'): depth_enabled = not depth_enabled

    except Exception as e:
        print(f"Error: {e}")