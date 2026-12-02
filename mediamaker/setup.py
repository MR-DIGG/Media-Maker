"""`mediamaker setup`: install ComfyUI for an RTX 50-series card and wire it to the Media Maker folders.

Two install methods:
  portable (default, Windows): downloads the official ComfyUI_windows_portable_nvidia.7z (Python 3.13 +
           PyTorch CUDA 13.0 — the build that supports Blackwell / sm_120) and unpacks it to <root>/ComfyUI.
  git:     clones ComfyUI, makes a venv with the current Python and installs torch from the cu130 index.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import config
from .config import ROOT, Settings, load_settings, save_settings
from .download import download
from .registry import all_model_files

PORTABLE_URL = "https://github.com/comfyanonymous/ComfyUI/releases/latest/download/ComfyUI_windows_portable_nvidia.7z"
COMFY_GIT = "https://github.com/comfyanonymous/ComfyUI.git"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"

Log = Callable[[str], None]


def adopt_loose_models(log: Log) -> list[Path]:
    """Move model files dropped in the Media Maker root into the right models/<dir>/ folder."""
    moved = []
    known = {f.name: f for f in all_model_files()}
    for p in ROOT.glob("*.safetensors"):
        mf = known.get(p.name)
        if mf:
            dest = mf.path
        else:
            # unknown file: a big one is almost certainly a diffusion model, otherwise leave it alone
            if p.stat().st_size < 2 * 1024**3:
                log(f"  ? {p.name}: not in profiles.yaml and small — leaving it where it is")
                continue
            dest = config.models_root() / "diffusion_models" / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            log(f"  = {p.name} already in models/{dest.parent.name}/ — leaving root copy")
            continue
        shutil.move(str(p), str(dest))
        moved.append(dest)
        log(f"  → moved {p.name} → models/{dest.parent.name}/")
    return moved


SEVENZR_URL = "https://www.7-zip.org/a/7zr.exe"   # standalone 7-Zip console (handles BCJ2, which py7zr cannot)


def _find_7zip() -> str | None:
    for cand in ("7z", "7za", "7zr", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe",
                 str(ROOT / "_downloads" / "7zr.exe")):
        if shutil.which(cand) or Path(cand).exists():
            return cand
    return None


def _extract_7z(archive: Path, into: Path, log: Log) -> None:
    into.mkdir(parents=True, exist_ok=True)
    exe = _find_7zip()
    if exe is None and os.name == "nt":
        # The official portable uses the BCJ2 filter, which the pure-Python py7zr cannot decode,
        # so fetch 7-Zip's standalone console build (≈0.6 MB) and use that.
        dest = ROOT / "_downloads" / "7zr.exe"
        log(f"  7-Zip not found; downloading standalone 7zr.exe → {dest}")
        download(SEVENZR_URL, dest)
        exe = str(dest)
    if exe:
        log(f"  extracting with 7-Zip ({exe}) — about a minute …")
        subprocess.check_call([exe, "x", "-y", f"-o{into}", str(archive)])
        return
    try:
        import py7zr  # type: ignore
    except ImportError:
        subprocess.check_call([config.system_python(), "-m", "pip", "install", "-q", "py7zr"])
        import py7zr  # type: ignore
    log("  extracting with py7zr (slow; fails on BCJ2 archives — install 7-Zip if this errors) …")
    with py7zr.SevenZipFile(archive, mode="r") as z:
        z.extractall(path=into)


def install_portable(log: Log, s: Settings) -> Path:
    target = config.comfy_root(s)
    if (target / "python_embeded").exists():
        log(f"ComfyUI portable already present at {target}")
        return target
    if os.name != "nt":
        raise RuntimeError("The portable build is Windows-only; use --method git on this OS.")
    dl_dir = ROOT / "_downloads"
    archive = dl_dir / "ComfyUI_windows_portable_nvidia.7z"
    log(f"Downloading ComfyUI portable (≈3 GB) → {archive}")

    def prog(done, total, rate):
        pct = f"{done / total * 100:5.1f}%" if total else f"{done / 2**20:.0f} MB"
        print(f"\r  {pct}  {rate / 2**20:6.1f} MB/s", end="", flush=True)

    download(PORTABLE_URL, archive, on_progress=prog)
    print()
    tmp = ROOT / "_extract"
    if tmp.exists():
        shutil.rmtree(tmp)
    _extract_7z(archive, tmp, log)
    inner = next((p for p in tmp.iterdir() if (p / "python_embeded").exists()), None)
    if inner is None:
        raise RuntimeError(f"Could not find python_embeded inside the extracted archive at {tmp}")
    shutil.move(str(inner), str(target))
    shutil.rmtree(tmp, ignore_errors=True)
    archive.unlink(missing_ok=True)
    log(f"ComfyUI portable installed at {target}")
    return target


def install_git(log: Log, s: Settings) -> Path:
    target = config.comfy_root(s)
    if not (target / "main.py").exists():
        if not shutil.which("git"):
            raise RuntimeError("git is not installed. Install Git for Windows or use --method portable.")
        log(f"Cloning ComfyUI → {target}")
        subprocess.check_call(["git", "clone", "--depth", "1", COMFY_GIT, str(target)])
    venv = target / ".venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        log("Creating venv …")
        subprocess.check_call([config.system_python(), "-m", "venv", str(venv)])
    log("Installing PyTorch (CUDA 13.0 build, required for RTX 50-series) …")
    subprocess.check_call([str(py), "-m", "pip", "install", "-U", "pip"])
    subprocess.check_call([str(py), "-m", "pip", "install", "torch", "torchvision", "torchaudio", "--extra-index-url", TORCH_INDEX])
    log("Installing ComfyUI requirements …")
    subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(target / "requirements.txt")])
    return target


def update_comfy(log: Log, s: Settings | None = None) -> None:
    s = s or load_settings()
    py, main = config.comfy_main(s)
    if not main:
        raise RuntimeError("ComfyUI is not installed.")
    code = main.parent
    if (code / ".git").exists() and shutil.which("git"):
        log("git pull …")
        subprocess.check_call(["git", "-C", str(code), "pull", "--ff-only"])
        subprocess.check_call([str(py), "-m", "pip", "install", "-r", str(code / "requirements.txt")])
    else:
        upd = code.parent / "update" / "update_comfyui.bat"
        if upd.exists():
            log("running portable update script …")
            subprocess.check_call([str(upd)], cwd=str(upd.parent), shell=True)
        else:
            log("No updater found (portable without update/ folder, or not a git checkout).")


def gpu_report(s: Settings | None = None) -> str:
    """Ask ComfyUI's own Python about torch/CUDA; returns a human readable line."""
    s = s or load_settings()
    py, main = config.comfy_main(s)
    if not py:
        return "ComfyUI not installed"
    code = ("import torch,json;print(json.dumps({'torch':torch.__version__,'cuda':torch.version.cuda,"
            "'ok':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
            "'cc':list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,"
            "'vram_gb':round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if torch.cuda.is_available() else None,"
            "'archs':torch.cuda.get_arch_list()}))")
    try:
        out = subprocess.check_output([str(py), "-c", code], text=True, timeout=120, stderr=subprocess.STDOUT).strip().splitlines()[-1]
        import json
        d = json.loads(out)
    except Exception as e:  # noqa: BLE001
        return f"could not query torch: {e}"
    if not d["ok"]:
        return f"torch {d['torch']} (cuda {d['cuda']}) — CUDA NOT AVAILABLE. Update the NVIDIA driver (needs a CUDA 13-capable driver)."
    warn = ""
    if d["cc"] and d["cc"][0] >= 12 and not any(a in ("sm_120", "sm_121", "compute_120") for a in d["archs"]):
        warn = "  ⚠ torch build lacks sm_120 (Blackwell) kernels — reinstall from the cu130 index."
    return f"{d['gpu']} ({d['vram_gb']} GB, sm_{d['cc'][0]}{d['cc'][1]}) — torch {d['torch']} / CUDA {d['cuda']}{warn}"


def run_setup(method: str | None = None, log: Log = print) -> None:
    s = load_settings()
    method = method or s.install_method or "portable"
    s.install_method = method
    config.ensure_dirs()
    log("Adopting model files found in the Media Maker folder …")
    adopt_loose_models(log)
    log(f"Installing ComfyUI ({method}) …")
    (install_portable if method == "portable" else install_git)(log, s)
    save_settings(s)
    from .comfy import write_extra_model_paths
    log(f"Wrote {write_extra_model_paths(s)}")
    log("GPU check: " + gpu_report(s))
    log("Setup complete. Next: `mediamaker models` to see what is downloadable, `mediamaker ui` to start.")
