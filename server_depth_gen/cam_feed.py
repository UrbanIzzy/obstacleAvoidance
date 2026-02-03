import cv2

# REPLACE THIS with the IP you got from the command above!
WINDOWS_IP = "172.25.0.1" 
URL = f"http://{WINDOWS_IP}:5000/video_feed"

print(f"Connecting to Windows Camera at: {URL}")
cap = cv2.VideoCapture(URL)

if not cap.isOpened():
    print("Error: Could not connect to stream. Check IP and Firewall.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- THIS IS WHERE YOUR ROBOT AI CODE WILL LIVE ---

    # Display the frame (WSLg will show this window on Windows)
    cv2.imshow("WSL2 Receiver (Tactical Layer)", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()