"""High-level operations shared by the CLI and the web UI."""
from __future__ import annotations

import json
import random
import shutil
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

from . import comfy, config
from .comfy import ComfyClient, JobResult
from .config import load_settings
from .download import fetch_model_file
from .graph import GenRequest
from .registry import Profile, get_profile, load_profiles
from .workflows import build


def ensure_comfy() -> None:
    if not comfy.is_running():
        comfy.start()


def stage_input(path: str | Path) -> str:
    """Copy an image into Media Maker/inputs (ComfyUI's input dir) and return its name for LoadImage."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        cand = config.inputs_dir() / p
        if cand.exists():
            return p.name
    if not p.exists():
        raise FileNotFoundError(p)
    dest = config.inputs_dir() / p.name
    if dest.resolve() != p.resolve():
        shutil.copy2(p, dest)
    return p.name


def generate(profile_id: str, req: GenRequest, on_progress: Callable[[dict], None] | None = None) -> JobResult:
    p = get_profile(profile_id)
    missing = p.missing()
    if missing:
        names = ", ".join(f"models/{m.dir}/{m.name}" for m in missing)
        raise FileNotFoundError(f"Profile '{p.id}' is missing files: {names}. Run `mediamaker models download {p.id}`.")
    if req.seed is None or req.seed < 0:
        # pick the random seed here (not inside the builder) so the sidecar records the real one
        req.seed = random.randint(0, 2**53 - 1)
    if req.image:
        req.image = stage_input(req.image)
    if req.image2:
        req.image2 = stage_input(req.image2)
    ensure_comfy()
    prompt = build(p, req)
    res = ComfyClient().run(prompt, on_progress=on_progress)
    _write_sidecar(res, p, req, prompt)
    return res


def _write_sidecar(res: JobResult, p: Profile, req: GenRequest, prompt: dict) -> None:
    """Save the parameters next to each output so results are reproducible."""
    for f in res.files:
        meta = {"profile": p.id,
                "request": {k: v for k, v in asdict(req).items() if k != "explicit" and v not in (None, [], {})},
                "prompt_id": res.prompt_id, "seconds": res.seconds, "workflow_api": prompt}
        try:
            f.with_suffix(f.suffix + ".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


# ─────────────────────────── downloads (background, observable) ───────────────────────────

@dataclass
class DownloadState:
    profile: str
    files: list[dict] = field(default_factory=list)   # {name, done, total, rate, status}
    current: str = ""
    error: str | None = None
    finished: bool = False


_downloads: dict[str, DownloadState] = {}
_dl_lock = threading.Lock()


def download_profile(profile_id: str, blocking: bool = True, log: Callable[[str], None] | None = None) -> DownloadState:
    p = get_profile(profile_id)
    st = DownloadState(profile=p.id)
    with _dl_lock:
        if profile_id in _downloads and not _downloads[profile_id].finished:
            return _downloads[profile_id]
        _downloads[profile_id] = st
    token = load_settings().token()

    def work():
        try:
            for mf in p.files.values():
                entry = {"name": mf.name, "done": 0, "total": int(mf.size_gb * 2**30), "rate": 0.0, "status": "pending"}
                st.files.append(entry)
                if mf.exists():
                    entry.update(status="present", done=entry["total"])
                    continue
                st.current = mf.name
                entry["status"] = "downloading"
                if log:
                    log(f"↓ {mf.name} ({mf.size_gb} GB) → models/{mf.dir}/")

                def prog(done, total, rate, e=entry):
                    e.update(done=done, total=total or e["total"], rate=rate)
                    if log and total:
                        print(f"\r   {done / total * 100:5.1f}%  {rate / 2**20:6.1f} MB/s", end="", flush=True)

                fetch_model_file(mf, token=token, on_progress=prog)
                if log:
                    print()
                entry["status"] = "done"
        except Exception as e:  # noqa: BLE001
            st.error = str(e)
            if log:
                log(f"✗ {e}")
        finally:
            st.finished = True
            st.current = ""

    if blocking:
        work()
    else:
        threading.Thread(target=work, daemon=True).start()
    return st


def download_states() -> dict[str, dict]:
    return {k: asdict(v) for k, v in _downloads.items()}


def _sidecar_info(p: Path) -> dict:
    """Prompt / seed / size from an output's .json sidecar, for the gallery card and viewer."""
    side = p.with_suffix(p.suffix + ".json")
    if not side.is_file():
        return {}
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    r = meta.get("request") or {}
    keep = ("prompt", "negative", "width", "height", "steps", "cfg", "seed", "batch", "seconds", "fps", "image", "denoise", "loras")
    info = {k: r[k] for k in keep if k in r}
    info["profile"] = meta.get("profile", "")
    if meta.get("seconds"):
        info["took"] = meta["seconds"]
    return info


def list_outputs(limit: int = 200) -> list[dict]:
    out = []
    root = config.outputs_dir()
    for p in root.rglob("*"):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm", ".mkv", ".gif"):
            out.append({"path": str(p.relative_to(root)).replace("\\", "/"), "mtime": p.stat().st_mtime,
                        "kind": "video" if p.suffix.lower() in (".mp4", ".webm", ".mkv") else "image",
                        "meta": p.with_suffix(p.suffix + ".json").exists(), "_p": p})
    out.sort(key=lambda d: -d["mtime"])
    out = out[:limit]
    for d in out:
        d["info"] = _sidecar_info(d.pop("_p")) if d["meta"] else {}
    return out
