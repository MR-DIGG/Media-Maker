"""ComfyUI process management + HTTP/WebSocket API client."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import requests

from . import config
from .config import Settings, load_settings

ProgressCb = Callable[[dict], None]


# ─────────────────────────── process ───────────────────────────

def is_running(s: Settings | None = None) -> bool:
    s = s or load_settings()
    try:
        return requests.get(f"{s.comfy_url}/system_stats", timeout=2).ok
    except requests.RequestException:
        return False


def write_extra_model_paths(s: Settings | None = None) -> Path:
    """Point ComfyUI at <Media Maker>/models/* so every profile's files live in one place."""
    s = s or load_settings()
    code_dir = config.comfy_code_dir(s)
    if code_dir is None:
        raise RuntimeError("ComfyUI is not installed. Run `mediamaker setup` first.")
    import yaml
    data = {"mediamaker": {"base_path": str(config.models_root()).replace("\\", "/"), **{d: d for d in config.MODEL_DIRS}}}
    path = code_dir / "extra_model_paths.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def launch_args(s: Settings | None = None) -> list[str]:
    s = s or load_settings()
    py, main = config.comfy_main(s)
    if not main:
        raise RuntimeError("ComfyUI is not installed. Run `mediamaker setup` first.")
    args = [str(py), "-s", str(main), "--listen", s.comfy_host, "--port", str(s.comfy_port), "--disable-auto-launch",
            "--output-directory", str(config.outputs_dir()), "--input-directory", str(config.inputs_dir())]
    if (main.parent.parent / "python_embeded").exists():
        args.append("--windows-standalone-build")
    args += list(s.comfy_args or [])
    return args


def start(s: Settings | None = None, wait: float = 240.0, log_path: Path | None = None) -> subprocess.Popen | None:
    """Start ComfyUI in the background (no-op if already running). Returns the Popen or None."""
    s = s or load_settings()
    if is_running(s):
        return None
    config.ensure_dirs()
    write_extra_model_paths(s)
    args = launch_args(s)
    log_path = log_path or (config.ROOT / "comfyui.log")
    log = open(log_path, "ab")
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(args, cwd=str(Path(args[2]).parent), stdout=log, stderr=subprocess.STDOUT, **kw)
    t0 = time.time()
    while time.time() - t0 < wait:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited early (code {proc.returncode}). See {log_path}")
        if is_running(s):
            return proc
        time.sleep(1.0)
    raise TimeoutError(f"ComfyUI did not answer on {s.comfy_url} within {wait:.0f}s. See {log_path}")


# ─────────────────────────── API client ───────────────────────────

@dataclass
class JobResult:
    prompt_id: str
    files: list[Path] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0


class ComfyClient:
    def __init__(self, s: Settings | None = None):
        self.s = s or load_settings()
        self.base = self.s.comfy_url
        self.client_id = uuid.uuid4().hex

    # -- basic endpoints
    def object_info(self) -> dict:
        return requests.get(f"{self.base}/object_info", timeout=60).json()

    def system_stats(self) -> dict:
        return requests.get(f"{self.base}/system_stats", timeout=10).json()

    def queue(self) -> dict:
        return requests.get(f"{self.base}/queue", timeout=10).json()

    def interrupt(self) -> None:
        requests.post(f"{self.base}/interrupt", timeout=10)

    def free(self, unload_models: bool = True) -> None:
        requests.post(f"{self.base}/free", json={"unload_models": unload_models, "free_memory": True}, timeout=30)

    def upload_image(self, path: Path, subfolder: str = "") -> str:
        """Upload a reference image into ComfyUI's input dir; returns the name to use in LoadImage."""
        with open(path, "rb") as f:
            r = requests.post(f"{self.base}/upload/image", files={"image": (path.name, f)},
                              data={"subfolder": subfolder, "overwrite": "true"}, timeout=120)
        r.raise_for_status()
        d = r.json()
        return (d.get("subfolder") + "/" if d.get("subfolder") else "") + d["name"]

    def submit(self, prompt: dict) -> str:
        r = requests.post(f"{self.base}/prompt", json={"prompt": prompt, "client_id": self.client_id}, timeout=120)
        if r.status_code != 200:
            try:
                err = r.json()
            except ValueError:
                err = {"error": r.text}
            raise RuntimeError("ComfyUI rejected the workflow:\n" + format_validation_error(err))
        return r.json()["prompt_id"]

    def history(self, prompt_id: str) -> dict | None:
        r = requests.get(f"{self.base}/history/{prompt_id}", timeout=30)
        return r.json().get(prompt_id) if r.ok else None

    # -- run & wait
    def run(self, prompt: dict, on_progress: ProgressCb | None = None, poll: float = 2.0) -> JobResult:
        """Submit and block until finished. Streams progress over the websocket when available; always
        confirms completion via /history so a job that finishes (or fails) instantly is never missed."""
        t0 = time.time()
        ws = None
        try:
            import websocket  # websocket-client
            ws = websocket.create_connection(
                f"ws://{self.s.comfy_host}:{self.s.comfy_port}/ws?clientId={self.client_id}", timeout=poll)
        except Exception:  # noqa: BLE001 — fall back to pure polling
            ws = None
        pid = self.submit(prompt)
        try:
            while True:
                if ws is not None:
                    try:
                        msg = ws.recv()
                        if isinstance(msg, str):
                            data = json.loads(msg)
                            t, d = data.get("type"), data.get("data", {})
                            if on_progress and t in ("progress", "executing", "execution_cached", "execution_error", "status"):
                                on_progress(data)
                            if d.get("prompt_id") == pid and (
                                (t == "executing" and d.get("node") is None)
                                or t in ("execution_error", "execution_interrupted", "execution_success")):
                                break
                        continue
                    except Exception as e:  # noqa: BLE001 — timeout or socket error -> check history
                        if "timed out" not in str(e).lower():
                            ws = None
                else:
                    time.sleep(poll)
                if self._finished(pid):
                    break
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass
        # history can lag the websocket by a moment
        hist = None
        for _ in range(20):
            hist = self.history(pid)
            if hist and (hist.get("status", {}).get("completed") is not None or hist.get("outputs")):
                break
            time.sleep(0.25)
        hist = hist or {}
        res = JobResult(prompt_id=pid, seconds=round(time.time() - t0, 1))
        status = hist.get("status", {})
        if status.get("status_str") == "error":
            res.error = extract_history_error(status)
        for node_out in hist.get("outputs", {}).values():
            for key in ("images", "videos", "gifs", "audio"):
                for item in node_out.get(key, []) or []:
                    if item.get("type") != "output":
                        continue
                    res.files.append(config.outputs_dir() / item.get("subfolder", "") / item["filename"])
        return res

    def _finished(self, prompt_id: str) -> bool:
        h = self.history(prompt_id)
        return bool(h) and (h.get("status", {}).get("completed") is not None or bool(h.get("outputs")))


def format_validation_error(err: dict) -> str:
    lines = []
    e = err.get("error")
    if isinstance(e, dict):
        lines.append(f"{e.get('type')}: {e.get('message')} {e.get('details', '')}".strip())
    elif e:
        lines.append(str(e))
    for nid, ne in (err.get("node_errors") or {}).items():
        lines.append(f"  node {nid} ({ne.get('class_type')}):")
        for er in ne.get("errors", []):
            lines.append(f"    - {er.get('message')}: {er.get('details')}")
    return "\n".join(lines) or json.dumps(err)[:2000]


def extract_history_error(status: dict) -> str:
    for m in status.get("messages", []):
        if m[0] == "execution_error":
            d = m[1]
            return f"{d.get('node_type')} (node {d.get('node_id')}): {d.get('exception_message')}"
    return "unknown execution error"
