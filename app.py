import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from search import RAGSearch

HOST = "127.0.0.1"
PORT = 8000
HTML_FILE = ROOT / "index.html"
rag_search = None

class ChatHandler(BaseHTTPRequestHandler):
    def _send_response(self, status: int, body: bytes, content_type: str = "text/html"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            try:
                content = HTML_FILE.read_bytes()
                self._send_response(200, content, "text/html; charset=utf-8")
            except FileNotFoundError:
                self._send_response(404, b"<h1>404 Not Found</h1>", "text/html")
        else:
            self._send_response(404, b"<h1>404 Not Found</h1>", "text/html")

    def do_POST(self):
        if self.path != "/query":
            self._send_response(404, b"<h1>404 Not Found</h1>", "text/html")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            payload = json.loads(body.decode("utf-8"))
            query_text = payload.get("query", "").strip()
            if not query_text:
                raise ValueError("Query is required")
        except Exception as exc:
            response = {"error": f"Invalid request: {exc}"}
            self._send_response(400, json.dumps(response).encode("utf-8"), "application/json")
            return

        try:
            summary = rag_search.search_and_summarize(query_text, top_k=3)
            response = {"query": query_text, "result": summary}
            self._send_response(200, json.dumps(response).encode("utf-8"), "application/json")
        except Exception as exc:
            response = {"error": f"Search failed: {exc}"}
            self._send_response(500, json.dumps(response).encode("utf-8"), "application/json")

    def log_message(self, format: str, *args) -> None:
        return

if __name__ == "__main__":
    print(f"[INFO] Starting web UI on http://{HOST}:{PORT}")
    print("[INFO] Initializing RAG search backend... this may take a moment.")
    rag_search = RAGSearch()
    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped by user")
        server.server_close()
