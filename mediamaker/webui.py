"""A small local web UI (stdlib only) on top of service.py. `mediamaker ui`."""
from __future__ import annotations

import json
import mimetypes
import queue
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field, asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import comfy, config, service
from .config import Settings, load_settings
from .graph import GenRequest
from .registry import add_custom_profile, load_profiles, remove_custom_profile

STATIC = Path(__file__).parent / "static"


@dataclass
class Job:
    id: str
    profile: str
    prompt: str
    status: str = "queued"      # queued | running | done | error
    progress: float = 0.0
    step: str = ""
    files: list[str] = field(default_factory=list)
    error: str | None = None
    created: float = field(default_factory=time.time)
    seconds: float = 0.0
    request: dict = field(default_factory=dict)


_jobs: dict[str, Job] = {}
_q: "queue.Queue[Job]" = queue.Queue()


def _worker() -> None:
    while True:
        job = _q.get()
        job.status = "running"
        req = GenRequest(**job.request)

        def prog(ev: dict, j=job):
            t, d = ev.get("type"), ev.get("data", {})
            if t == "progress":
                j.progress = d.get("value", 0) / max(d.get("max", 1), 1)
            elif t == "executing" and d.get("node"):
                j.step = f"node {d['node']}"

        try:
            res = service.generate(job.profile, req, on_progress=prog)
            job.seconds = res.seconds
            if res.error:
                job.status, job.error = "error", res.error
            else:
                job.status, job.progress = "done", 1.0
                job.files = [str(f.relative_to(config.outputs_dir())).replace("\\", "/") for f in res.files]
        except Exception as e:  # noqa: BLE001
            job.status, job.error = "error", str(e)


class Handler(BaseHTTPRequestHandler):
    settings: Settings = load_settings()

    def log_message(self, fmt, *args):  # quieter
        if "/api/state" not in (args[0] if args else ""):
            super().log_message(fmt, *args)

    # ---- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path):
        if not path.is_file():
            return self._json({"error": "not found"}, 404)
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        size = path.stat().st_size
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        if rng and rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start = int(a or 0)
            end = int(b) if b else size - 1
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n) if n else b""

    def _safe(self, root: Path, rel: str) -> Path:
        p = (root / unquote(rel)).resolve()
        if root.resolve() not in p.parents and p != root.resolve():
            raise PermissionError(rel)
        return p

    # ---- routes
    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._file(STATIC / "index.html")
        if u.path == "/api/state":
            return self._json({
                "profiles": [p.to_dict() for p in load_profiles().values()],
                "comfy_running": comfy.is_running(self.settings),
                "comfy_url": self.settings.comfy_url,
                "downloads": service.download_states(),
                "jobs": [asdict(j) for j in sorted(_jobs.values(), key=lambda j: -j.created)][:50],
                "inputs": sorted(p.name for p in config.inputs_dir().iterdir() if p.is_file()),
            })
        if u.path == "/api/outputs":
            return self._json(service.list_outputs())
        if u.path.startswith("/outputs/"):
            return self._file(self._safe(config.outputs_dir(), u.path[len("/outputs/"):]))
        if u.path.startswith("/inputs/"):
            return self._file(self._safe(config.inputs_dir(), u.path[len("/inputs/"):]))
        if u.path == "/favicon.ico":
            return self._file(config.BUNDLE_DIR / "assets" / "mediamaker.ico")
        if u.path.startswith("/static/"):
            return self._file(self._safe(STATIC, u.path[len("/static/"):]))
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/generate":
            d = json.loads(self._body() or b"{}")
            pid = d.pop("profile")
            loras = [(l["name"], float(l.get("strength", 1.0))) for l in d.pop("loras", []) if l.get("name")]
            extra = d.pop("extra", {}) or {}
            req = {k: v for k, v in d.items() if k in GenRequest.__dataclass_fields__ and v not in ("", None)}
            req["loras"], req["extra"] = loras, extra
            job = Job(id=uuid.uuid4().hex[:8], profile=pid, prompt=req.get("prompt", ""), request=req)
            _jobs[job.id] = job
            _q.put(job)
            return self._json({"job": job.id})
        if u.path == "/api/profiles":          # add custom weights (ported from ZForge)
            d = json.loads(self._body() or b"{}")
            try:
                prof = add_custom_profile(d.get("name", ""), d.get("base", ""), d.get("source", ""))
            except (KeyError, ValueError) as e:
                return self._json({"error": str(e).strip("'\"")}, 400)
            return self._json({"profile": prof.to_dict()})
        if u.path == "/api/profiles/delete":
            d = json.loads(self._body() or b"{}")
            try:
                remove_custom_profile(d.get("profile", ""))
            except KeyError as e:
                return self._json({"error": str(e).strip("'\"")}, 400)
            return self._json({"ok": True})
        if u.path == "/api/download":
            d = json.loads(self._body() or b"{}")
            st = service.download_profile(d["profile"], blocking=False)
            return self._json(asdict(st))
        if u.path == "/api/upload":
            name = Path(parse_qs(u.query).get("name", ["upload.png"])[0]).name
            dest = config.inputs_dir() / name
            dest.write_bytes(self._body())
            return self._json({"name": name})
        if u.path == "/api/interrupt":
            try:
                comfy.ComfyClient(self.settings).interrupt()
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 500)
            return self._json({"ok": True})
        if u.path == "/api/start_comfy":
            try:
                comfy.start(self.settings)
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 500)
            return self._json({"ok": True})
        if u.path == "/api/free":
            try:
                comfy.ComfyClient(self.settings).free()
            except Exception as e:  # noqa: BLE001
                return self._json({"error": str(e)}, 500)
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)


def serve_ui(s: Settings | None = None, open_browser: bool = True) -> None:
    s = s or load_settings()
    Handler.settings = s
    config.ensure_dirs()
    threading.Thread(target=_worker, daemon=True).start()
    try:
        print("Starting ComfyUI …")
        comfy.start(s)
        print(f"ComfyUI ready at {s.comfy_url}")
    except Exception as e:  # noqa: BLE001
        print(f"ComfyUI not started: {e}\n(you can start it from the UI or with `mediamaker serve`)")
    httpd = ThreadingHTTPServer(("127.0.0.1", s.ui_port), Handler)
    url = f"http://127.0.0.1:{s.ui_port}"
    print(f"Media Maker UI → {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
