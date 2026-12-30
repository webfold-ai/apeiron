#!/usr/bin/env python3
"""One-request-at-a-time TCP tee: listen, dump the request body, relay to upstream."""
import socket
import sys

LISTEN = int(sys.argv[1])
UPSTREAM = int(sys.argv[2])
DUMP = sys.argv[3]


def handle(client: socket.socket) -> None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = client.recv(65536)
        if not chunk:
            client.close()
            return
        data += chunk
    head, rest = data.split(b"\r\n\r\n", 1)
    length = 0
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1].strip())
    while len(rest) < length:
        chunk = client.recv(65536)
        if not chunk:
            break
        rest += chunk
    body = rest[:length]
    with open(DUMP, "ab") as f:
        f.write(head + b"\r\n\r\n" + body + b"\n")
    up = socket.create_connection(("127.0.0.1", UPSTREAM))
    up.sendall(head + b"\r\n\r\n" + body)
    try:
        while True:
            chunk = up.recv(65536)
            if not chunk:
                break
            client.sendall(chunk)
    finally:
        up.close()
        client.close()


def main() -> None:
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", LISTEN))
    srv.listen(8)
    while True:
        conn, _ = srv.accept()
        handle(conn)


if __name__ == "__main__":
    main()
