#!/usr/bin/env python3
"""Local HTTP server with COOP/COEP headers for SharedArrayBuffer + WASM."""
import http.server
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT, "web")
WASM_PATH = os.path.join(ROOT, "target", "wasm32-unknown-unknown", "release", "mandelbrot_wasm.wasm")


class MandelbrotHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def guess_type(self, path):
        if path.endswith(".wasm"):
            return "application/wasm"
        if path.endswith(".js"):
            return "application/javascript"
        return super().guess_type(path)

    def do_GET(self):
        if self.path == "/mandelbrot_wasm.wasm":
            if not os.path.exists(WASM_PATH):
                self.send_error(404, "WASM not built. Run: cargo build --target wasm32-unknown-unknown --release")
                return
            with open(WASM_PATH, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/wasm")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), MandelbrotHandler)
    print(f"Serving Mandelbrot viewer at http://127.0.0.1:{port} (COOP/COEP enabled)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
