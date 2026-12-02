"""Model registry: loads profiles.yaml and reports which files are present."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import BUNDLE_DIR, ROOT, models_root

# The editable profiles.yaml next to the app wins; the copy built into the exe is the fallback.
PROFILES_PATH = ROOT / "profiles.yaml"
if not PROFILES_PATH.exists() and (BUNDLE_DIR / "profiles.yaml").exists():
    PROFILES_PATH = BUNDLE_DIR / "profiles.yaml"
# Profiles added from the web UI ("Add custom weights", ported from ZForge). Kept in their own file so the
# hand-written profiles.yaml (comments, anchors) is never rewritten by the program.
CUSTOM_PATH = ROOT / "profiles.custom.yaml"


@dataclass
class ModelFile:
    role: str            # e.g. diffusion_model / text_encoder / vae / lora_high
    name: str            # file name inside models/<dir>/
    dir: str             # ComfyUI model folder
    url: str | None      # None = user-supplied
    size_gb: float = 0.0
    gated: bool = False

    @property
    def path(self) -> Path:
        return models_root() / self.dir / self.name

    def exists(self) -> bool:
        return self.path.is_file() and self.path.stat().st_size > 0


@dataclass
class Profile:
    id: str
    name: str
    family: str
    kind: str                       # image | video
    modes: list[str]                # t2i / img2img / edit / t2v / i2v
    vram_tier: str
    files: dict[str, ModelFile]
    defaults: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    notes: str = ""
    license: str = ""
    custom: bool = False            # added from the UI (profiles.custom.yaml); removable there

    def missing(self) -> list[ModelFile]:
        return [f for f in self.files.values() if not f.exists()]

    def ready(self) -> bool:
        return not self.missing()

    def file(self, role: str) -> str:
        return self.files[role].name

    def total_gb(self) -> float:
        return round(sum(f.size_gb for f in self.files.values()), 1)

    def missing_gb(self) -> float:
        return round(sum(f.size_gb for f in self.missing()), 1)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "family": self.family, "kind": self.kind,
            "modes": self.modes, "vram_tier": self.vram_tier, "notes": self.notes, "license": self.license,
            "defaults": self.defaults, "ready": self.ready(), "total_gb": self.total_gb(),
            "missing_gb": self.missing_gb(), "custom": self.custom,
            "files": [{"role": f.role, "name": f.name, "dir": f.dir, "present": f.exists(),
                       "size_gb": f.size_gb, "downloadable": bool(f.url), "gated": f.gated}
                      for f in self.files.values()],
        }


def _parse(pid: str, p: dict, custom: bool = False) -> Profile:
    files = {
        role: ModelFile(role=role, name=f["name"], dir=f["dir"], url=f.get("url"),
                        size_gb=float(f.get("size_gb", 0)), gated=bool(f.get("gated", False)))
        for role, f in p["files"].items()
    }
    return Profile(
        id=pid, name=p["name"], family=p["family"], kind=p["kind"], modes=list(p.get("modes", [])),
        vram_tier=str(p.get("vram_tier", "")), files=files, defaults=dict(p.get("defaults", {})),
        params=dict(p.get("params", {})), notes=str(p.get("notes", "")).strip(),
        license=str(p.get("license", "")), custom=custom,
    )


def _read_custom(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(data.get("profiles") or {})


def load_profiles(path: Path = PROFILES_PATH, custom_path: Path | None = None) -> dict[str, Profile]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: dict[str, Profile] = {pid: _parse(pid, p) for pid, p in data["profiles"].items()}
    if custom_path is None and path == PROFILES_PATH:
        custom_path = CUSTOM_PATH
    if custom_path is not None:
        for pid, p in _read_custom(custom_path).items():
            if pid not in out:              # built-in ids always win
                try:
                    out[pid] = _parse(pid, p, custom=True)
                except (KeyError, TypeError):
                    continue                # a hand-mangled custom entry shouldn't take the app down
    return out


def _slug(text: str) -> str:
    s = "".join(c.lower() if c.isalnum() else "-" for c in text).strip("-")
    while "--" in s:
        s = s.replace("--", "-")
    return s[:48] or "model"


def add_custom_profile(name: str, base: str, source: str, custom_path: Path | None = None) -> Profile:
    """Clone an existing profile with different main weights (ZForge's "custom weights from online").

    `source` is either a download URL to a single .safetensors file (Hugging Face `/resolve/` link, Civitai
    download link, ...) or the name of a file already sitting in models/diffusion_models/. Everything else
    (text encoder, VAE, workflow family, defaults) comes from `base`, which must share the architecture.
    """
    custom_path = custom_path or CUSTOM_PATH
    name, source = name.strip(), source.strip().strip('"')
    if not name or not source:
        raise ValueError("Both a display name and a source are required.")
    profiles = load_profiles()
    if base not in profiles:
        raise KeyError(f"Unknown base profile '{base}'.")
    b = profiles[base]
    if "diffusion_model" not in b.files:
        raise ValueError(f"Base profile '{base}' has no single main model file to swap.")
    is_url = source.lower().startswith(("http://", "https://"))
    if is_url:
        url = source.replace("/blob/", "/resolve/")      # a pasted HF page link -> the file itself
        fname = Path(url.split("?")[0].rstrip("/")).name
        if not fname.lower().endswith((".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".sft")):
            fname = f"{_slug(name)}.safetensors"
    else:
        url, fname = None, Path(source).name
    pid = f"custom-{_slug(name)}"
    n = 2
    while pid in profiles:
        pid = f"custom-{_slug(name)}-{n}"
        n += 1
    files = {}
    for role, f in b.files.items():
        files[role] = {"name": f.name, "dir": f.dir, "url": f.url, "size_gb": f.size_gb}
        if f.gated:
            files[role]["gated"] = True
    main = b.files["diffusion_model"]
    files["diffusion_model"] = {"name": fname, "dir": main.dir, "url": url, "size_gb": 0.0}
    entry = {"name": name, "family": b.family, "kind": b.kind, "modes": list(b.modes), "vram_tier": b.vram_tier,
             "license": "", "notes": f"Custom weights on top of {b.name}." + ("" if url else
                                     f" Put {fname} in models/{main.dir}/."),
             "files": files, "defaults": dict(b.defaults), "params": dict(b.params), "base": base}
    custom = _read_custom(custom_path)
    custom[pid] = entry
    _write_custom(custom, custom_path)
    return load_profiles()[pid] if custom_path == CUSTOM_PATH else _parse(pid, entry, custom=True)


def remove_custom_profile(pid: str, custom_path: Path | None = None) -> None:
    custom_path = custom_path or CUSTOM_PATH
    custom = _read_custom(custom_path)
    if pid not in custom:
        raise KeyError(f"'{pid}' is not a custom profile.")
    del custom[pid]
    _write_custom(custom, custom_path)


def _write_custom(custom: dict, path: Path) -> None:
    head = "# Custom-weight profiles added from the Media Maker UI. Safe to edit; same format as profiles.yaml.\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(head + yaml.safe_dump({"profiles": custom}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    tmp.replace(path)


def get_profile(pid: str) -> Profile:
    profiles = load_profiles()
    if pid not in profiles:
        raise KeyError(f"Unknown profile '{pid}'. Known: {', '.join(profiles)}")
    return profiles[pid]


def all_model_files() -> list[ModelFile]:
    """Every distinct file referenced by any profile."""
    seen: dict[tuple[str, str], ModelFile] = {}
    for p in load_profiles().values():
        for f in p.files.values():
            seen.setdefault((f.dir, f.name), f)
    return list(seen.values())
