import cv2
import socket
import numpy as np
import time

from depth_calc import DepthEstimator

UDP_IP, UDP_PORT = "0.0.0.0", 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# Critical buffer size for smooth 720p
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1048576)
sock.bind((UDP_IP, UDP_PORT))

# Initialize Depth Model (This might take a moment to download on first run)
try:
    depth_engine = DepthEstimator(model_type="MiDaS_small")
    depth_enabled = False # Start with it OFF to ensure stream works first
    print("Depth Engine Loaded. Press 'd' to toggle depth view.")
except Exception as e:
    print(f"Failed to load depth engine: {e}")
    depth_engine = None
    depth_enabled = False

print("WSL Receiver Listening...")

while True:
    try:
        packet, _ = sock.recvfrom(65536)
        
        # 1. Read Header (First 4 bytes tells us how long the text is)
        stats_len = np.frombuffer(packet[:4], dtype=np.uint32)[0]
        
        # 2. Extract Text
        stats_str = packet[4:4+stats_len].decode()
        
        # 3. Extract Image
        img_data = np.frombuffer(packet[4+stats_len:], dtype=np.uint8)
        frame = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

        if frame is not None:
            display_frame = frame
            if depth_enabled and depth_engine:
                start_depth = time.time()
                depth_map = depth_engine.compute_depth(frame)
                depth_time = (time.time() - start_depth) * 1000 # ms
                
                # Show Depth Map side-by-side or overlay
                # For now, let's just show the depth map
                display_frame = depth_map
                
                # Add Depth calculation time to stats
                cv2.putText(display_frame, f"Depth Calc: {depth_time:.0f}ms", (20, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


            # Draw RED text to distinguish from Windows
            cv2.putText(frame, f"WSL {stats_str}", (20, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(display_frame, "[D] Toggle Depth", (20, frame.shape[0]-30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("WSL Receiver", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('d'):
            if depth_engine:
                depth_enabled = not depth_enabled
                print(f"Depth Mode: {'ON' if depth_enabled else 'OFF'}")
    except Exception as e:
        print(f"Error: {e}")

