"""Paths and user settings."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

# True when running as the bundled MediaMaker.exe (PyInstaller).
FROZEN = bool(getattr(sys, "frozen", False))

# Files shipped inside the program (static UI, default profiles.yaml, icon).
# From source this is the repo folder; inside the exe it is PyInstaller's unpack folder.
BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))

# The Media Maker root holds models/, outputs/, ComfyUI/, settings.yaml ...
# From source: the folder that holds the `mediamaker` package. As an exe: the folder the exe sits in.
_default_root = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
ROOT = Path(os.environ.get("MEDIAMAKER_ROOT", _default_root))


def system_python() -> str:
    """A real Python interpreter for helper steps (pip, venv). Inside the exe sys.executable is the exe itself."""
    if not FROZEN:
        return sys.executable
    import shutil
    for cand in ("python", "py", "python3"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("This step needs Python 3.11+ installed and on PATH.")

MODEL_DIRS = [
    "diffusion_models",
    "text_encoders",
    "vae",
    "loras",
    "checkpoints",
    "latent_upscale_models",
    "upscale_models",
    "clip_vision",
    "controlnet",
]


@dataclass
class Settings:
    comfy_host: str = "127.0.0.1"
    comfy_port: int = 8188
    ui_port: int = 8765
    # Extra ComfyUI flags. `--fast` turns on the fp16-accumulation / cublas / fp8 fast paths that
    # a Blackwell card benefits from. Add e.g. "--reserve-vram 1.5" if the desktop + browser eat VRAM.
    comfy_args: list[str] = field(default_factory=lambda: ["--fast"])
    # Hugging Face token for gated repos (e.g. Lightricks/LTX-2.5). Also read from env HF_TOKEN.
    hf_token: str = ""
    # Where ComfyUI lives. Default: <root>/ComfyUI (portable: contains python_embeded + ComfyUI/)
    comfy_dir: str = ""
    # install method used by `setup`: "portable" (default, self-contained) or "git" (uses system python)
    install_method: str = "portable"
    default_image_profile: str = "krea2-desirex"
    default_video_profile: str = "wan22-5b"

    @property
    def comfy_url(self) -> str:
        return f"http://{self.comfy_host}:{self.comfy_port}"

    def token(self) -> str:
        return self.hf_token or os.environ.get("HF_TOKEN", "")


SETTINGS_PATH = ROOT / "settings.yaml"


def load_settings() -> Settings:
    s = Settings()
    if SETTINGS_PATH.exists():
        data = yaml.safe_load(SETTINGS_PATH.read_text(encoding="utf-8")) or {}
        for k, v in data.items():
            if hasattr(s, k):
                setattr(s, k, v)
    return s


def save_settings(s: Settings) -> None:
    SETTINGS_PATH.write_text(yaml.safe_dump(asdict(s), sort_keys=False), encoding="utf-8")


def models_root() -> Path:
    return ROOT / "models"


def outputs_dir() -> Path:
    return ROOT / "outputs"


def inputs_dir() -> Path:
    return ROOT / "inputs"


def comfy_root(s: Settings | None = None) -> Path:
    """Folder that holds the ComfyUI install (portable bundle or git clone)."""
    s = s or load_settings()
    return Path(s.comfy_dir) if s.comfy_dir else ROOT / "ComfyUI"


def comfy_main(s: Settings | None = None) -> tuple[Path | None, Path | None]:
    """Return (python_executable, main.py) for the installed ComfyUI, or (None, None)."""
    base = comfy_root(s)
    # Windows portable layout: <base>/python_embeded/python.exe + <base>/ComfyUI/main.py
    emb = base / "python_embeded" / ("python.exe" if os.name == "nt" else "python")
    if emb.exists() and (base / "ComfyUI" / "main.py").exists():
        return emb, base / "ComfyUI" / "main.py"
    # git layout: <base>/main.py + <base>/.venv
    if (base / "main.py").exists():
        venv_py = base / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        return (venv_py if venv_py.exists() else Path(sys.executable)), base / "main.py"
    return None, None


def comfy_code_dir(s: Settings | None = None) -> Path | None:
    """The folder that contains main.py (where extra_model_paths.yaml must go)."""
    _, main = comfy_main(s)
    return main.parent if main else None


def ensure_dirs() -> None:
    for d in MODEL_DIRS:
        (models_root() / d).mkdir(parents=True, exist_ok=True)
    outputs_dir().mkdir(exist_ok=True)
    inputs_dir().mkdir(exist_ok=True)
