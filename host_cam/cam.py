import cv2
import time
import socket
import numpy as np
from collections import deque

# --- CONFIGURATION ---
UDP_IP = "172.x.x.x"  # <--- UPDATE THIS with your WSL IP from 'hostname -I'
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# Initialize Camera with DirectShow for better 1080p support on Windows
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Stats & Timing
frame_timestamps = deque(maxlen=30)
min_fps = float('inf')
max_fps = 0.0
warmup_frames = 40
count = 0

print(f"Streaming to {UDP_IP}:{UDP_PORT}. Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    count += 1
    current_time = time.time()
    frame_timestamps.append(current_time)

    # 1. Calculate FPS Metrics
    stable_fps = 0
    if len(frame_timestamps) > 1:
        time_diff = frame_timestamps[-1] - frame_timestamps[0]
        if time_diff > 0:
            stable_fps = (len(frame_timestamps) - 1) / time_diff
            if count > warmup_frames:
                min_fps = min(min_fps, stable_fps)
                max_fps = max(max_fps, stable_fps)

    # 2. Prepare and Send Data to WSL
    # We compress the frame so it fits in a UDP packet (< 65KB)
    # If the window in WSL is blank, we may need to downscale to 720p
    encoded, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
    
    if len(buffer) < 65507:
        try:
            # Send the image buffer
            sock.sendto(buffer, (UDP_IP, UDP_PORT))
            # Send the Heartbeat string immediately after
            heartbeat = f"FPS:{stable_fps:.1f} Min:{min_fps:.1f} Max:{max_fps:.1f}"
            sock.sendto(heartbeat.encode(), (UDP_IP, UDP_PORT))
        except Exception as e:
            pass 

    # 3. Local Windows Display
    fps_text = f"FPS: {stable_fps:.1f} (Min: {min_fps:.1f}, Max: {max_fps:.1f})"
    cv2.putText(frame, fps_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Windows Camera Host", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
sock.close()