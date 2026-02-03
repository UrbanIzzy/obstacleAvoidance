import cv2
import socket
import numpy as np
import time

# --- CONFIGURATION ---
UDP_IP, UDP_PORT = "0.0.0.0", 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1048576)
sock.bind((UDP_IP, UDP_PORT))
sock.settimeout(1.0) # Wait 1 second max before complaining

print(f"Diagnostic Receiver Listening on {UDP_PORT}...")

while True:
    try:
        # 1. Receive Packet
        packet, addr = sock.recvfrom(65536)
        packet_size = len(packet)

        # 2. Parse Header
        try:
            stats_len = np.frombuffer(packet[:4], dtype=np.uint32)[0]
            
            # Sanity Check: If stats length is huge, the packet is corrupt
            if stats_len > 100 or stats_len < 0:
                print(f"[ERROR] Corrupt Header (Stats Len: {stats_len}) | Size: {packet_size/1024:.1f}KB")
                continue

            stats_str = packet[4:4+stats_len].decode()
            img_data = np.frombuffer(packet[4+stats_len:], dtype=np.uint8)
            
            # 3. Decode Image
            frame = cv2.imdecode(img_data, cv2.IMREAD_COLOR)

            if frame is None:
                # THIS is likely where your issue is
                print(f"[FAIL] Decode Error! Packet Size: {packet_size/1024:.1f}KB - Data might be corrupt.")
            else:
                # 4. Success - Show Frame
                # Print size occasionally to check if we are near the limit
                if packet_size > 60000:
                    status_color = (0, 0, 255) # Red warning for large packets
                else:
                    status_color = (0, 255, 0)

                cv2.putText(frame, f"Size: {packet_size/1024:.1f}KB", (20, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                cv2.imshow("Diagnostic View", frame)

        except Exception as e:
            print(f"[ERROR] Parsing Failed: {e}")

    except socket.timeout:
        print("[TIMEOUT] No packets received for 1 second. Check Windows Sender.")
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cv2.destroyAllWindows()