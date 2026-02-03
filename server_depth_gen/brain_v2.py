import cv2, torch, time, threading
import numpy as np
import time

# --- CONFIG ---
WINDOWS_IP = "172.25.0.1" 
URL = f"http://{WINDOWS_IP}:5000/video_feed"

# --- THREADED CAMERA READER ---
class FreshFrame:
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.ret, self.frame = False, None
        self.stopped = False
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while not self.stopped:
            # We grab() but don't retrieve() 
            # This clears the internal hardware/network buffer
            self.cap.grab() 
            # Then we only retrieve the VERY last one
            self.ret, self.frame = self.cap.retrieve()
            # Continuously grab the latest frame and discard the old buffer
            # self.ret, self.frame = self.cap.read()

    def get(self):
        return self.ret, self.frame

# --- AI SETUP ---
model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small").to("cpu").eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

# Initialize the threaded reader
stream = FreshFrame(URL)
time.sleep(2) # Wait for buffer to prime

print("Running... Press 'q' on the window to exit.")

while True:
    start_time = time.time()
    ret, frame = stream.get()
    if not ret: continue

    # 1. Resize for speed
    img = cv2.resize(frame, (640, 480)) 

    # 2. AI Depth Calculation
    input_batch = transform(img).to("cpu")
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1), size=frame.shape[:2], mode="bicubic"
        ).squeeze()

    # 3. Create Colored Image
    depth = prediction.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-5)
    colored_depth = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)

    # 4. Show result
    cv2.imshow("Zero Latency Depth", colored_depth)

    # IMPORTANT: Use a small waitKey value
    if cv2.waitKey(1) & 0xFF == ord('q'):
        stream.stopped = True
        break

    dt = time.time() - start_time
    fps = 1.0 / dt if dt > 0 else 0

    print(f"FPS: {fps:.1f} | Latency per frame: {dt*1000:.1f}ms")
 
cv2.destroyAllWindows()