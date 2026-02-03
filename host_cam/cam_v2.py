import cv2
import time
import socket
import threading
import numpy as np
from collections import deque

# --- CONFIGURATION ---
UDP_IP = "172.25.5.203"  # <--- UPDATE THIS
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1048576)

# Global for threading
latest_data = None
running = True

def network_sender():
    """Background thread: Combines data into one packet to stop WSL jitter."""
    global latest_data, running
    while running:
        if latest_data is not None:
            # Unpack the data
            frame_to_send, stats_str = latest_data
            
            # Encode Image (Quality 75 is safe for 720p)
            _, img_buffer = cv2.imencode('.jpg', frame_to_send, [cv2.IMWRITE_JPEG_QUALITY, 75])
            
            # Create Packet: [Header 4 bytes] + [Stats String] + [Image Bytes]
            stats_bytes = stats_str.encode()
            header = np.array([len(stats_bytes)], dtype=np.uint32).tobytes()
            combined_packet = header + stats_bytes + img_buffer.tobytes()

            if len(combined_packet) < 65507:
                try:
                    sock.sendto(combined_packet, (UDP_IP, UDP_PORT))
                except: pass
            
            latest_data = None # Mark as sent
        time.sleep(0.001)

# Start the sender thread
threading.Thread(target=network_sender, daemon=True).start()

# --- CAMERA SETUP (Restored to YOUR working settings) ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
# Reverting to 1080 width as this worked for you (Standard is 1280, but drivers are weird)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 680) 
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Stats Init
frame_timestamps = deque(maxlen=30)
min_fps, max_fps, count = float('inf'), 0.0, 0
warmup_frames = 40

print("Windows Camera Host Started. Press 'q' to quit.")

while True:
    success, frame = cap.read()
    if not success: break

    count += 1
    current_time = time.time()
    frame_timestamps.append(current_time)

    # 1. FPS Logic
    stable_fps = 0
    if len(frame_timestamps) > 1:
        time_diff = frame_timestamps[-1] - frame_timestamps[0]
        if time_diff > 0:
            stable_fps = (len(frame_timestamps) - 1) / time_diff
            if count > warmup_frames:
                min_fps = min(min_fps, stable_fps)
                max_fps = max(max_fps, stable_fps)

    # 2. Hand off to Thread
    # We pass a copy so the thread doesn't conflict with the display
    stats_msg = f"FPS:{stable_fps:.1f} Min:{min_fps:.1f} Max:{max_fps:.1f}"
    latest_data = (frame.copy(), stats_msg)

    # 3. Windows Display
    cv2.putText(frame, f"WIN {stats_msg}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Windows Camera Host", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

cap.release()
cv2.destroyAllWindows()