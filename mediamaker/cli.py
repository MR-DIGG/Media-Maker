"""Media Maker command line.

  mediamaker setup [--method portable|git]      install ComfyUI (Blackwell-ready) + wire folders
  mediamaker doctor                             check GPU / torch / ComfyUI / model files
  mediamaker models [--all]                     list profiles and which files are present
  mediamaker models download <profile> [...]    fetch missing files for one or more profiles
  mediamaker serve                              start ComfyUI (foreground log)
  mediamaker gen   -m <profile> "prompt" [...]  make an image
  mediamaker video -m <profile> "prompt" [...]  make a video
  mediamaker ui                                 start ComfyUI + the Media Maker web UI
  mediamaker workflow -m <profile> "prompt"     print the ComfyUI API workflow JSON (debug / paste into ComfyUI)
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from . import __version__, comfy, config
from .config import load_settings, save_settings
from .graph import GenRequest
from .registry import get_profile, load_profiles


def _print_progress(ev: dict) -> None:
    t, d = ev.get("type"), ev.get("data", {})
    if t == "progress":
        v, m = d.get("value", 0), d.get("max", 1)
        bar = "█" * int(30 * v / max(m, 1))
        print(f"\r  [{bar:<30}] {v}/{m}", end="", flush=True)
        if v == m:
            print()
    elif t == "executing" and d.get("node"):
        pass


def _req_from_args(a: argparse.Namespace) -> GenRequest:
    loras = []
    for item in a.lora or []:
        name, _, s = item.partition(":")
        loras.append((name, float(s) if s else 1.0))
    r = GenRequest(prompt=a.prompt, negative=a.negative, width=a.width, height=a.height, steps=a.steps, cfg=a.cfg,
                   seed=a.seed, sampler=a.sampler, scheduler=a.scheduler, batch=a.batch or 1, image=a.image,
                   image2=getattr(a, "image2", None), denoise=getattr(a, "strength", None), loras=loras, filename_prefix=a.prefix)
    if hasattr(a, "frames"):
        r.length, r.seconds, r.fps = a.frames, a.seconds, a.fps
    if getattr(a, "no_lightning", False):
        r.extra["lightning"] = False
    return r


def _add_common(sp: argparse.ArgumentParser, default_profile: str) -> None:
    sp.add_argument("prompt")
    sp.add_argument("-m", "--model", default=default_profile, help="profile id (see `mediamaker models`)")
    sp.add_argument("-n", "--negative")
    sp.add_argument("-W", "--width", type=int)
    sp.add_argument("-H", "--height", type=int)
    sp.add_argument("--steps", type=int)
    sp.add_argument("--cfg", type=float)
    sp.add_argument("--seed", type=int, default=-1)
    sp.add_argument("--sampler")
    sp.add_argument("--scheduler")
    sp.add_argument("--batch", type=int, default=1)
    sp.add_argument("-i", "--image", help="reference / start image (path, or name inside inputs/)")
    sp.add_argument("--lora", action="append", help="lora_file.safetensors[:strength] (repeatable)")
    sp.add_argument("--prefix", help="output filename prefix")
    sp.add_argument("--open", action="store_true", help="open the result when done")


def main(argv: list[str] | None = None) -> int:
    s = load_settings()
    ap = argparse.ArgumentParser(prog="mediamaker", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("setup", help="install ComfyUI and wire folders")
    sp.add_argument("--method", choices=["portable", "git"])

    sub.add_parser("doctor", help="environment check")
    sub.add_parser("serve", help="run ComfyUI in the foreground")
    sp = sub.add_parser("update", help="update ComfyUI")

    sp = sub.add_parser("models", help="list / download model profiles")
    sp.add_argument("action", nargs="?", choices=["list", "download"], default="list")
    sp.add_argument("profiles", nargs="*")
    sp.add_argument("--all", action="store_true", help="show every file")

    sp = sub.add_parser("gen", help="generate an image")
    _add_common(sp, s.default_image_profile)
    sp.add_argument("--image2", help="second reference image (FLUX.2 Klein edit)")
    sp.add_argument("--strength", type=float,
                    help="img2img: how far to move from the -i seed image, 0-1 (default 0.6; Krea 2 / Z-Image / Qwen)")

    sp = sub.add_parser("video", help="generate a video")
    _add_common(sp, s.default_video_profile)
    sp.add_argument("--frames", type=int, help="number of frames (4k+1)")
    sp.add_argument("--seconds", type=float, help="clip length in seconds (alternative to --frames)")
    sp.add_argument("--fps", type=int)
    sp.add_argument("--no-lightning", action="store_true", help="Wan 14B: full 20-step sampling without the 4-step LoRAs")

    sp = sub.add_parser("workflow", help="print the API workflow JSON for a request without running it")
    _add_common(sp, s.default_image_profile)
    sp.add_argument("--image2")
    sp.add_argument("--frames", type=int)
    sp.add_argument("--seconds", type=float)
    sp.add_argument("--fps", type=int)
    sp.add_argument("--no-lightning", action="store_true")

    sp = sub.add_parser("ui", help="start ComfyUI and the web UI")
    sp.add_argument("--no-browser", action="store_true")
    sp.add_argument("--port", type=int)

    sp = sub.add_parser("config", help="show or set settings (e.g. config hf_token hf_xxx)")
    sp.add_argument("key", nargs="?")
    sp.add_argument("value", nargs="?")

    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        # Double-clicking MediaMaker.exe (or running with no command) opens the web UI.
        argv = ["ui"]
    a = ap.parse_args(argv)

    if a.cmd == "setup":
        from .setup import run_setup
        run_setup(a.method)
        return 0

    if a.cmd == "doctor":
        return doctor()

    if a.cmd == "update":
        from .setup import update_comfy
        update_comfy(print)
        return 0

    if a.cmd == "serve":
        import subprocess
        comfy.write_extra_model_paths(s)
        args = comfy.launch_args(s)
        print(" ".join(args))
        return subprocess.call(args, cwd=str(Path(args[2]).parent))

    if a.cmd == "models":
        return models_cmd(a)

    if a.cmd == "workflow":
        from .workflows import build
        p = get_profile(a.model)
        print(json.dumps(build(p, _req_from_args(a)), indent=1, ensure_ascii=False))
        return 0

    if a.cmd in ("gen", "video"):
        from .service import generate
        p = get_profile(a.model)
        if a.cmd == "gen" and p.kind != "image":
            print(f"'{p.id}' is a video profile — use `mediamaker video`.")
        if a.cmd == "video" and p.kind != "video":
            print(f"'{p.id}' is an image profile — use `mediamaker gen`.")
        print(f"▶ {p.name}")
        try:
            res = generate(p.id, _req_from_args(a), on_progress=_print_progress)
        except Exception as e:  # noqa: BLE001
            print(f"\n✗ {e}")
            return 1
        if res.error:
            print(f"\n✗ ComfyUI error: {res.error}")
            return 1
        for f in res.files:
            print(f"✓ {f}")
            if a.open:
                webbrowser.open(f.as_uri())
        print(f"  {res.seconds}s")
        return 0

    if a.cmd == "ui":
        from .webui import serve_ui
        if a.port:
            s.ui_port = a.port
        serve_ui(s, open_browser=not a.no_browser)
        return 0

    if a.cmd == "config":
        if a.key is None:
            print(json.dumps(s.__dict__, indent=1))
        elif a.value is None:
            print(getattr(s, a.key))
        else:
            cur = getattr(s, a.key)
            val: object = a.value
            if isinstance(cur, bool):
                val = a.value.lower() in ("1", "true", "yes")
            elif isinstance(cur, int):
                val = int(a.value)
            elif isinstance(cur, list):
                val = a.value.split()
            setattr(s, a.key, val)
            save_settings(s)
            print(f"{a.key} = {val!r}")
        return 0
    return 0


def models_cmd(a: argparse.Namespace) -> int:
    profiles = load_profiles()
    if a.action == "download":
        from .service import download_profile
        if not a.profiles:
            print("Which profile(s)? e.g. `mediamaker models download krea2-desirex z-image-turbo`")
            return 1
        for pid in a.profiles:
            st = download_profile(pid, blocking=True, log=print)
            if st.error:
                return 1
        return 0
    print(f"{'profile':26s} {'ready':6s} {'VRAM':13s} {'total':7s} {'missing':8s} name")
    for p in profiles.values():
        print(f"{p.id:26s} {'✓' if p.ready() else '·':6s} {p.vram_tier:13s} {p.total_gb():>5.1f}G {p.missing_gb():>6.1f}G  {p.name}")
        if a.all:
            for f in p.files.values():
                mark = "✓" if f.exists() else ("↓" if f.url else "✗ supply")
                print(f"{'':22s}   {mark} {f.dir}/{f.name}{'  (gated)' if f.gated else ''}")
    print("\n'·' = files missing. `mediamaker models download <profile>` fetches them; '✗ supply' files have no URL.")
    return 0


def doctor() -> int:
    s = load_settings()
    from .setup import gpu_report
    print(f"Media Maker {__version__}  root={config.ROOT}")
    print(f"python   : {sys.version.split()[0]} ({sys.executable})")
    py, main = config.comfy_main(s)
    print(f"ComfyUI  : {main if main else 'NOT INSTALLED — run `mediamaker setup`'}")
    if main:
        print(f"GPU/torch: {gpu_report(s)}")
    print(f"running  : {'yes' if comfy.is_running(s) else 'no'} ({s.comfy_url})")
    print(f"models   : {config.models_root()}")
    ready = [p.id for p in load_profiles().values() if p.ready()]
    print(f"ready    : {', '.join(ready) if ready else 'none — download or add model files'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
