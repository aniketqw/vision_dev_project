import http.server
import threading

from visiondev.diagnosis.server_utils import wait_for_server


def test_openai_compatible_server_without_health_endpoint_counts_as_up():
    """Ollama has /v1/models but no /health; the first E3 run silently fell back to statistics because of that."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            ok = self.path == "/v1/models"
            self.send_response(200 if ok else 404)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert wait_for_server(srv.server_port, timeout=5, poll_interval=1)
    finally:
        srv.shutdown()
