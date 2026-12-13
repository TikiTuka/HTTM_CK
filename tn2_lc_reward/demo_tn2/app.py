"""Local-only TN2 comparison UI. Replay requires Python's standard library only."""
import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent


def default_run_dir():
    return HERE / "artifacts" / "tn2"


def validate_request(data):
    if not isinstance(data, dict):
        raise ValueError("Nội dung yêu cầu không hợp lệ.")
    question = data.get("question", "")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 6000:
        raise ValueError("Nhập câu hỏi từ 1 đến 6.000 ký tự.")
    language = data.get("language")
    if language not in ("en", "zh"):
        raise ValueError("Chọn ngôn ngữ en hoặc zh.")
    seed = data.get("seed", 42)
    limit = data.get("max_new_tokens", 256)
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Seed phải là số nguyên từ 0 đến 4294967295.")
    if type(limit) is not int or not 32 <= limit <= 1536:
        raise ValueError("Giới hạn sinh phải từ 32 đến 1536 token.")
    answer = data.get("answer")
    if answer is not None:
        if isinstance(answer, bool) or not isinstance(answer, (str, int, float)):
            raise ValueError("Đáp án chuẩn không hợp lệ.")
        if isinstance(answer, float) and not math.isfinite(answer):
            raise ValueError("Đáp án chuẩn không hữu hạn.")
        answer = str(answer).strip() or None
        if answer is not None and len(answer) > 100:
            raise ValueError("Đáp án chuẩn quá dài.")
    return question.strip(), language, answer, seed, limit


def make_server(port=7860, enable_live=False, run_dir=None, device="auto", offline=False, base_model=None):
    saved = json.loads((HERE / "saved_examples.json").read_text(encoding="utf-8"))
    examples = {item["row_id"]: item for item in saved["examples"]}
    state = {"engine": None}
    engine_init_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, value, content_type="application/json; charset=utf-8"):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/info":
                return self.reply(200, {
                    "live_enabled": enable_live, "model_id": saved["model_id"],
                    "steps": saved["training_steps"], "metrics": saved["metrics"],
                    "examples": [{key: row[key] for key in ("row_id", "question", "target_lang", "answer_number")}
                                 for row in examples.values()],
                })
            if url.path == "/api/replay":
                key = parse_qs(url.query).get("id", [""])[0]
                if key not in examples:
                    return self.reply(404, {"error": "Không tìm thấy mẫu đã lưu."})
                return self.reply(200, {"mode": "replay", **examples[key]})
            self.reply(404, {"error": "Không tìm thấy đường dẫn."})

        def do_POST(self):
            if self.path != "/api/generate":
                return self.reply(404, {"error": "Không tìm thấy đường dẫn."})
            if not enable_live:
                return self.reply(409, {"error": "Chưa bật sinh mới. Khởi động lại với --enable-live."})
            allowed = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if self.headers.get("Origin") and self.headers["Origin"] not in allowed:
                return self.reply(403, {"error": "Yêu cầu phải đến từ giao diện local."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Kích thước yêu cầu không hợp lệ.")
                args = validate_request(json.loads(self.rfile.read(size)))
                with engine_init_lock:
                    if state["engine"] is None:
                        from engine import LiveEngine
                        state["engine"] = LiveEngine(run_dir or default_run_dir(), device, offline, base_model)
                self.reply(200, state["engine"].compare(*args))
            except (ValueError, json.JSONDecodeError) as exc:
                self.reply(400, {"error": str(exc)})
            except Exception as exc:
                self.reply(500, {"error": str(exc) or type(exc).__name__})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--enable-live", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=default_run_dir())
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    parser.add_argument("--offline", action="store_true", help="Only use already downloaded model files.")
    parser.add_argument("--base-model", help="Local folder containing the original Qwen base at the recorded revision.")
    options = parser.parse_args()
    server = make_server(options.port, options.enable_live, options.run_dir, options.device, options.offline, options.base_model)
    print(f"TN2 demo: http://127.0.0.1:{server.server_port}", flush=True)
    print("Live inference enabled; first generation loads the model." if options.enable_live else "Replay only: displaying recorded outputs; no model is running.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
