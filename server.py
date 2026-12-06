"""Web chat server for the Research Agent (Python standard library only).

Run:   python server.py
Open:  http://localhost:8000
Chats are saved as JSON files in ./chats/
"""

import json
import os
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.chat_agent import ChatSession

HOST = "127.0.0.1"
PORT = int(os.getenv("PORT", "8000"))
ROOT = Path(__file__).parent
WEB_DIR = ROOT / "web"
CHATS_DIR = ROOT / "chats"
CHATS_DIR.mkdir(exist_ok=True)

ID_RE = re.compile(r"^[A-Za-z0-9-]{6,64}$")

SESSIONS: dict[str, ChatSession] = {}
LOCK = threading.Lock()


# ---------- chat storage ----------
def chat_path(chat_id: str) -> Path:
    if not ID_RE.match(chat_id or ""):
        raise ValueError("Invalid chat id")
    return CHATS_DIR / f"{chat_id}.json"


def load_chat(chat_id: str) -> dict | None:
    path = chat_path(chat_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def save_chat(chat: dict) -> None:
    path = chat_path(chat["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(chat, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def make_title(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 60 else text[:57].rstrip() + "…"


def list_chats() -> list[dict]:
    chats = []
    for p in CHATS_DIR.glob("*.json"):
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            chats.append({"id": c["id"], "title": c.get("title", "Untitled"), "updated": c.get("updated", "")})
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return sorted(chats, key=lambda c: c["updated"], reverse=True)


def get_session(chat_id: str) -> ChatSession:
    with LOCK:
        session = SESSIONS.get(chat_id)
        if session is None:
            session = ChatSession()
            saved = load_chat(chat_id)
            if saved:
                session.load_messages(saved.get("messages", []))
            SESSIONS[chat_id] = session
        return session


def friendly_error(exc: Exception) -> str:
    text = str(exc)
    low = text.lower()
    if "getaddrinfo" in low or "name or service not known" in low or "connecterror" in low or "connection refused" in low:
        return "I can't reach the internet right now. Please check your connection and try again."
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "I've reached today's free Gemini limit. Please try again a little later."
    if "GEMINI_API_KEY" in text or "API key not valid" in text or "API_KEY_INVALID" in text:
        return "The Gemini API key is missing or invalid. Please check the .env file."
    if "404" in text and "model" in low:
        return "The Gemini model in .env isn't available. Please update GEMINI_MODEL."
    if "timed out" in low or "timeout" in low or "DEADLINE_EXCEEDED" in text or "504" in text:
        return "Gemini took too long to respond. Please try again."
    if "503" in text or "UNAVAILABLE" in text or "overloaded" in low:
        return "Gemini is busy right now. Please try again in a moment."
    return f"Something went wrong: {text[:300]}"


# ---------- HTTP ----------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # response ends when the connection closes (lets us stream)

    def log_message(self, fmt, *args):
        pass

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _stream(self, obj: dict) -> None:
        self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.wfile.flush()

    # GET
    def do_GET(self):
        if self.path in ("/", "/index.html") or self.path.startswith("/?"):
            return self._send_bytes((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send_json({"ok": True})
        if self.path == "/api/chats":
            return self._send_json(list_chats())
        if self.path.startswith("/api/chats/"):
            chat_id = self.path.rsplit("/", 1)[-1]
            try:
                chat = load_chat(chat_id)
            except ValueError:
                chat = None
            return self._send_json(chat) if chat else self._send_json({"error": "Not found"}, 404)
        self.send_error(404)

    # DELETE
    def do_DELETE(self):
        if self.path.startswith("/api/chats/"):
            chat_id = self.path.rsplit("/", 1)[-1]
            try:
                chat_path(chat_id).unlink(missing_ok=True)
            except ValueError:
                return self._send_json({"error": "Invalid id"}, 400)
            with LOCK:
                SESSIONS.pop(chat_id, None)
            return self._send_json({"ok": True})
        self.send_error(404)

    # POST
    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_error(404)

        body = self._read_json()
        message = (body.get("message") or "").strip()
        chat_id = body.get("chat_id") or str(uuid.uuid4())
        if not message:
            return self._send_json({"error": "Empty message"}, 400)
        if not ID_RE.match(chat_id):
            return self._send_json({"error": "Invalid chat id"}, 400)

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        searches: list[str] = []

        def on_event(kind: str, text: str) -> None:
            try:
                if kind == "tool_call":
                    call = json.loads(text)
                    if call["name"] == "web_search":
                        q = call["args"].get("query", "")
                        searches.append(q)
                        self._stream({"type": "status", "kind": "search", "text": q})
                    elif call["name"] == "save_report":
                        self._stream({"type": "status", "kind": "save", "text": call["args"].get("title", "")})
                elif kind == "thinking":
                    self._stream({"type": "status", "kind": "thinking", "text": ""})
                elif kind == "token":
                    self._stream({"type": "token", "text": text})
                elif kind == "reset":
                    self._stream({"type": "reset"})
            except (BrokenPipeError, ConnectionResetError):
                pass

        print(f"\n▶ Question: {message[:80]}")
        started = time.time()
        try:
            self._stream({"type": "status", "kind": "thinking", "text": ""})
            answer = get_session(chat_id).ask(message, on_event=on_event)

            # Save the conversation
            now = datetime.now().isoformat(timespec="seconds")
            with LOCK:
                chat = load_chat(chat_id) or {"id": chat_id, "title": make_title(message), "created": now, "messages": []}
                chat["messages"].append({"role": "user", "text": message})
                chat["messages"].append({"role": "assistant", "text": answer, "searches": searches})
                chat["updated"] = now
                save_chat(chat)

            self._stream({"type": "answer", "text": answer, "chat_id": chat_id, "title": chat["title"]})
            print(f"✔ Answered in {time.time() - started:.1f}s")
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            print(f"✖ Error after {time.time() - started:.1f}s: {str(exc)[:300]}")
            try:
                self._stream({"type": "error", "text": friendly_error(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"\n  🔎 Research Agent chat is running at {url}")
    print("  Press Ctrl + C to stop.\n")
    if not os.getenv("NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
