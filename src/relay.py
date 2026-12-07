"""Bridge ESP32-CAM's local network to the AI API over Radmin VPN.

Run on the PC that shares Wi-Fi with the ESP32-CAM:
    CAMERA_URL=http://192.168.1.4/capture
    AI_API_URL=http://<AI-PC-Radmin-IP>:8001/camera/analyze
    python relay.py
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, parse_qs, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

RELAY_HOST = os.environ.get("RELAY_HOST", "0.0.0.0")
RELAY_PORT = int(os.environ.get("RELAY_PORT", "8002"))
CAMERA_URL = os.environ.get("CAMERA_URL", "http://192.168.1.4/capture")
AI_API_URL = os.environ.get("AI_API_URL", "")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


def api_url_for_slot(slot):
    parts = urlsplit(AI_API_URL)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("AI_API_URL must be an absolute HTTP(S) URL.")
    query = [(key, value) for key, value in parse_qsl(parts.query) if key != "slot"]
    query.append(("slot", slot))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


class RelayHandler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status, detail):
        body = json.dumps({"detail": detail}, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            self._send(200, b'{"ok":true}', "application/json")
            return
        if path != "/capture":
            self._send_json(404, "Unknown relay endpoint.")
            return

        try:
            with urlopen(CAMERA_URL, timeout=8) as response:
                body = response.read(MAX_IMAGE_BYTES + 1)
                content_type = response.headers.get("Content-Type", "image/jpeg")
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            self._send_json(502, f"Could not read ESP32-CAM at {CAMERA_URL}: {exc}")
            return

        if len(body) > MAX_IMAGE_BYTES:
            self._send_json(502, "Camera image exceeds the relay size limit.")
            return
        if not content_type.lower().startswith("image/"):
            self._send_json(502, f"Camera returned unexpected content type: {content_type}")
            return
        self._send(200, body, content_type)

    def do_POST(self):
        if urlsplit(self.path).path != "/camera/analyze":
            self._send_json(404, "Unknown relay endpoint.")
            return
        if not AI_API_URL:
            self._send_json(503, "AI_API_URL is not configured on the relay.")
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(411, "A valid Content-Length header is required.")
            return
        if content_length <= 0:
            self._send_json(400, "The image body is empty.")
            return
        if content_length > MAX_IMAGE_BYTES:
            self._send_json(413, "Image exceeds the relay size limit.")
            return

        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("image/jpeg"):
            self._send_json(415, "Content-Type must be image/jpeg.")
            return

        image = self.rfile.read(content_length)
        if len(image) != content_length:
            self._send_json(400, "The image upload ended before Content-Length bytes arrived.")
            return

        query = parse_qs(urlsplit(self.path).query)
        slot = query.get("slot", ["manual"])[0]
        if not slot or len(slot) > 32 or not all(c.isalnum() or c in "-_" for c in slot):
            self._send_json(400, "Invalid capture slot.")
            return

        try:
            target = api_url_for_slot(slot)
            request = Request(target, data=image, headers={"Content-Type": "image/jpeg"}, method="POST")
            with urlopen(request, timeout=30) as response:
                body = response.read(MAX_RESPONSE_BYTES + 1)
                status = response.status
                response_type = response.headers.get("Content-Type", "application/json")
        except HTTPError as exc:
            body = exc.read(MAX_RESPONSE_BYTES + 1)
            status = exc.code
            response_type = exc.headers.get("Content-Type", "application/json")
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            self._send_json(502, f"Could not forward image to AI API: {exc}")
            return

        if len(body) > MAX_RESPONSE_BYTES:
            self._send_json(502, "AI API response exceeds the relay size limit.")
            return
        self._send(status, body, response_type)

    def log_message(self, format, *args):
        print("%s - %s" % (self.address_string(), format % args))


def main():
    server = ThreadingHTTPServer((RELAY_HOST, RELAY_PORT), RelayHandler)
    print(f"ESP32-CAM relay listening on http://{RELAY_HOST}:{RELAY_PORT}")
    print(f"Camera source: {CAMERA_URL}")
    print(f"AI API target: {AI_API_URL or '(not configured)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping relay.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
