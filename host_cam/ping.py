import cv2
import time
import socket
import threading
import numpy as np
from collections import deque

# --- CONFIGURATION ---
UDP_IP = "172.x.x.x"  # <--- UPDATE THIS
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1048576)

# Global for threading
latest_data = None
running = True

def network_sender():
    """Background thread with DEBUG PRINTS enabled."""
    global latest_data, running
    print("Sender Thread Started...")
    
    while running:
        if latest_data is not None:
            frame_to_send, stats_str = latest_data
            
            # 1. Force Quality to 50% to ensure we are initially under the limit
            # If this works, we can slowly increase it later.
            _, img_buffer = cv2.imencode('.jpg', frame_to_send, [cv2.IMWRITE_JPEG_QUALITY, 50])
            
            # 2. Build Packet
            stats_bytes = stats_str.encode()
            header = np.array([len(stats_bytes)], dtype=np.uint32).tobytes()
            combined_packet = header + stats_bytes + img_buffer.tobytes()
            
            packet_size = len(combined_packet)

            # 3. CRITICAL DEBUGGING
            # If packet is too big, print WARNING.
            if packet_size > 65507:
                print(f"[WARNING] Packet too big to send! ({packet_size} bytes)")
            else:
                try:
                    sock.sendto(combined_packet, (UDP_IP, UDP_PORT))
                    # Print every 30th packet so we know it's working but don't spam
                    if int(time.time() * 10) % 30 == 0:
                         print(f"[SENT] {packet_size} bytes to {UDP_IP}")
                except Exception as e:
                    print(f"[ERROR] Send Failed: {e}")
            
            latest_data = None
        time.sleep(0.001)

# Start Thread
t = threading.Thread(target=network_sender, daemon=True)
t.start()

# --- CAMERA SETUP (Your working config) ---
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

frame_timestamps = deque(maxlen=30)
min_fps, max_fps, count = float('inf'), 0.0, 0
warmup_frames = 40

print("Windows Camera Started. Watch the terminal for [SENT] or [ERROR]...")

while True:
    success, frame = cap.read()
    if not success: break

    count += 1
    current_time = time.time()
    frame_timestamps.append(current_time)

    # FPS Logic
    stable_fps = 0
    if len(frame_timestamps) > 1:
        time_diff = frame_timestamps[-1] - frame_timestamps[0]
        if time_diff > 0:
            stable_fps = (len(frame_timestamps) - 1) / time_diff
            if count > warmup_frames:
                min_fps = min(min_fps, stable_fps)
                max_fps = max(max_fps, stable_fps)

    # Update Data
    stats_msg = f"FPS:{stable_fps:.1f} Min:{min_fps:.1f} Max:{max_fps:.1f}"
    latest_data = (frame.copy(), stats_msg)

    # Display
    cv2.putText(frame, f"WIN {stats_msg}", (20, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Windows Camera Host", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        running = False
        break

cap.release()
cv2.destroyAllWindows()