import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))
print("WSL: Waiting for ping...")

while True:
    data, addr = sock.recvfrom(1024)
    print(f"Received: {data.decode()} from {addr}")