import cv2
from flask import Flask, Response

app = Flask(__name__)
camera = cv2.VideoCapture(0) # 0 is usually your USB cam

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        # Stream it
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # 0.0.0.0 allows WSL to see this server
    app.run(host='0.0.0.0', port=5000)