import cv2
from flask import Flask, Response
import time

app = Flask(__name__)
camera = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        timestamp = time.time()
        cv2.putText(frame, str(timestamp), (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
        # 1. Resize to the exact size the AI wants (MiDaS Small = 256x256)
        # This reduces data size by ~90% compared to 1080p
        small_frame = cv2.resize(frame, (640, 480))
        
        # 2. Lower JPEG quality to 50% for faster transmission
        ret, buffer = cv2.imencode('.jpg', small_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Use threaded=True to handle the stream more efficiently
    app.run(host='0.0.0.0', port=5000, threaded=True)