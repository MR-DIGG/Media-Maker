"""Offline tests: `python -m pytest tests -q` from the Media Maker folder. No GPU / ComfyUI needed."""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MEDIAMAKER_ROOT"] = str(ROOT)

from mediamaker import config  # noqa: E402
from mediamaker.graph import GenRequest, Graph  # noqa: E402
from mediamaker.registry import load_profiles  # noqa: E402
from mediamaker.workflows import build  # noqa: E402


# ───────────── registry ─────────────

def test_profiles_load_and_are_well_formed():
    ps = load_profiles()
    assert len(ps) >= 10
    for p in ps.values():
        assert p.kind in ("image", "video")
        assert p.family in ("krea2", "z_image", "flux2_klein", "qwen_image_21", "wan22_5b", "wan22_14b", "ltx25")
        assert p.files, p.id
        for f in p.files.values():
            assert f.name.endswith(".safetensors")
            assert f.dir in config.MODEL_DIRS
            assert f.url is None or f.url.startswith("https://")
        assert p.to_dict()["id"] == p.id


def test_local_krea2_model_is_user_supplied():
    p = load_profiles()["krea2-desirex"]
    assert p.files["diffusion_model"].url is None
    assert p.files["diffusion_model"].name == "BSSDesirexKrea2_x2INT8ConvrotFastest.safetensors"
    assert p.params["clip_type"] == "krea2"


# ───────────── request resolution ─────────────

def test_request_defaults_and_rounding():
    r = GenRequest(prompt="x", width=1000, height=777).resolved({"steps": 8, "cfg": 1.0, "width": 1024, "height": 1024})
    assert (r.width, r.height) == (992, 768)      # multiples of 16
    assert r.steps == 8 and r.cfg == 1.0
    assert r.seed is not None and r.seed >= 0
    assert r.negative == ""


def test_explicit_values_win_over_defaults():
    r = GenRequest(prompt="x", steps=12, cfg=2.5, seed=7).resolved({"steps": 8, "cfg": 1.0})
    assert (r.steps, r.cfg, r.seed) == (12, 2.5, 7)


# ───────────── graph builder ─────────────

def _nodes(prompt: dict, cls: str) -> list[dict]:
    return [n for n in prompt.values() if n["class_type"] == cls]


def _links_valid(prompt: dict) -> None:
    for nid, n in prompt.items():
        for k, v in n["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in prompt, f"node {nid}.{k} points at missing node {v[0]}"


def test_graph_helper_refs():
    g = Graph()
    a = g.add("A", x=1)
    b = g.add("B", src=a, other=g.out(a, 1))
    assert g.prompt()[b.node]["inputs"] == {"src": ["1", 0], "other": ["1", 1]}


@pytest.mark.parametrize("pid", list(load_profiles()))
def test_every_profile_builds(pid):
    p = load_profiles()[pid]
    kw = {"prompt": "test"}
    if "i2v" in p.modes and "t2v" not in p.modes:
        kw["image"] = "test.png"
    prompt = build(p, GenRequest(**kw))
    _links_valid(prompt)
    savers = _nodes(prompt, "SaveImage") + _nodes(prompt, "SaveVideo")
    assert len(savers) == 1
    # every referenced model file is one of the profile's files (or a user LoRA)
    names = {f.name for f in p.files.values()}
    for n in prompt.values():
        for k in ("unet_name", "clip_name", "vae_name", "lora_name", "model_name"):
            if k in n["inputs"]:
                assert n["inputs"][k] in names, (pid, k, n["inputs"][k])


def test_krea2_uses_turbo_settings_and_zeroed_negative():
    p = load_profiles()["krea2-desirex"]
    pr = build(p, GenRequest(prompt="cabin"))
    ks = _nodes(pr, "KSampler")[0]["inputs"]
    assert ks["steps"] == 8 and ks["cfg"] == 1.0 and ks["sampler_name"] == "euler"
    assert _nodes(pr, "ConditioningZeroOut") and not [n for n in _nodes(pr, "CLIPTextEncode") if n["inputs"]["text"] != "cabin"]
    assert _nodes(pr, "CLIPLoader")[0]["inputs"]["type"] == "krea2"


def test_krea2_negative_prompt_used_when_cfg_above_one():
    p = load_profiles()["krea2-desirex"]
    pr = build(p, GenRequest(prompt="cabin", negative="blurry", cfg=2.0))
    assert not _nodes(pr, "ConditioningZeroOut")
    assert {n["inputs"]["text"] for n in _nodes(pr, "CLIPTextEncode")} == {"cabin", "blurry"}


def test_lora_chain():
    p = load_profiles()["krea2-turbo"]
    pr = build(p, GenRequest(prompt="x", loras=[("a.safetensors", 0.5), ("b.safetensors", 1.0)]))
    loras = _nodes(pr, "LoraLoaderModelOnly")
    assert [l["inputs"]["lora_name"] for l in loras] == ["a.safetensors", "b.safetensors"]
    assert _nodes(pr, "KSampler")[0]["inputs"]["model"][0] == [k for k, v in pr.items() if v is loras[1]][0]


def test_klein_edit_adds_reference_latents_and_follows_image_size():
    p = load_profiles()["flux2-klein-4b"]
    pr = build(p, GenRequest(prompt="blue", image="a.png", image2="b.png"))
    assert len(_nodes(pr, "LoadImage")) == 2
    assert len(_nodes(pr, "ReferenceLatent")) == 4           # 2 images x (pos, neg)
    lat = _nodes(pr, "EmptyFlux2LatentImage")[0]["inputs"]
    assert isinstance(lat["width"], list) and isinstance(lat["height"], list)   # linked to GetImageSize
    assert _nodes(pr, "ImageScaleToTotalPixels")[0]["inputs"]["resolution_steps"] == 1


def test_klein_base_vs_distilled():
    ps = load_profiles()
    d = build(ps["flux2-klein-4b"], GenRequest(prompt="x", negative="n"))
    b = build(ps["flux2-klein-4b-base"], GenRequest(prompt="x", negative="n"))
    assert _nodes(d, "Flux2Scheduler")[0]["inputs"]["steps"] == 4 and _nodes(d, "CFGGuider")[0]["inputs"]["cfg"] == 1.0
    assert _nodes(b, "Flux2Scheduler")[0]["inputs"]["steps"] == 20 and _nodes(b, "CFGGuider")[0]["inputs"]["cfg"] == 5.0
    assert _nodes(d, "ConditioningZeroOut") and not _nodes(b, "ConditioningZeroOut")


def test_wan_frame_counts():
    ps = load_profiles()
    pr = build(ps["wan22-5b"], GenRequest(prompt="x", seconds=2, fps=24))
    assert _nodes(pr, "Wan22ImageToVideoLatent")[0]["inputs"]["length"] == 49       # 2*24+1 -> 4k+1
    pr = build(ps["wan22-14b-t2v"], GenRequest(prompt="x", length=80))
    assert _nodes(pr, "EmptyHunyuanLatentVideo")[0]["inputs"]["length"] == 77


def test_wan14b_lightning_and_full():
    ps = load_profiles()
    lit = build(ps["wan22-14b-i2v"], GenRequest(prompt="x", image="a.png"))
    full = build(ps["wan22-14b-i2v"], GenRequest(prompt="x", image="a.png", extra={"lightning": False}))
    assert len(_nodes(lit, "LoraLoaderModelOnly")) == 2 and not _nodes(full, "LoraLoaderModelOnly")
    s = sorted(_nodes(lit, "KSamplerAdvanced"), key=lambda n: n["inputs"]["start_at_step"])
    assert (s[0]["inputs"]["end_at_step"], s[1]["inputs"]["start_at_step"], s[1]["inputs"]["end_at_step"]) == (2, 2, 4)
    s = sorted(_nodes(full, "KSamplerAdvanced"), key=lambda n: n["inputs"]["start_at_step"])
    assert s[0]["inputs"]["cfg"] == 3.5 and (s[0]["inputs"]["end_at_step"], s[1]["inputs"]["end_at_step"]) == (10, 20)
    assert s[0]["inputs"]["add_noise"] == "enable" and s[1]["inputs"]["add_noise"] == "disable"
    with pytest.raises(ValueError):
        build(ps["wan22-14b-i2v"], GenRequest(prompt="x"))


def test_ltx25_two_stage_with_audio():
    p = load_profiles()["ltx-2.5"]
    pr = build(p, GenRequest(prompt="x", seconds=3, image="a.png"))
    assert len(_nodes(pr, "SamplerCustomAdvanced")) == 2
    assert len(_nodes(pr, "LTXVImgToVideoInplace")) == 2
    assert _nodes(pr, "EmptyLTXVLatentVideo")[0]["inputs"] == {"width": 640, "height": 352, "length": 73, "batch_size": 1}
    assert _nodes(pr, "CreateVideo")[0]["inputs"]["audio"]
    sv = _nodes(pr, "SaveVideo")[0]["inputs"]
    assert sv["format"] == "auto" and sv["format.codec"] == "auto"
    rz = _nodes(pr, "ResizeImageMaskNode")[0]["inputs"]
    assert rz["resize_type"] == "scale longer dimension" and rz["resize_type.longer_size"] == 1536


# ───────────── downloader (resume) ─────────────

class _RangeHandler(BaseHTTPRequestHandler):
    DATA = bytes(range(256)) * 4000   # ~1 MB
    fail_once = {"n": 0}

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/gated":
            self.send_response(401); self.end_headers(); return
        data = self.DATA
        rng = self.headers.get("Range")
        start = int(rng[6:].split("-")[0]) if rng else 0
        chunk = data[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        if self.path == "/flaky" and self.fail_once["n"] == 0:
            self.fail_once["n"] = 1
            self.wfile.write(chunk[: len(chunk) // 3])   # cut the connection mid-stream once
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(chunk)


@pytest.fixture(scope="module")
def http_server():
    srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_download_resumes_after_cut(http_server, tmp_path):
    from mediamaker.download import download, DownloadError
    dest = tmp_path / "m.safetensors"
    import mediamaker.download as dl
    dl.CHUNK = 64 * 1024
    out = download(f"{http_server}/flaky", dest, retries=3)
    assert out.read_bytes() == _RangeHandler.DATA
    assert not dest.with_suffix(".safetensors.part").exists()
    with pytest.raises(DownloadError, match="gated"):
        download(f"{http_server}/gated", tmp_path / "g.safetensors")


# ───────────── web UI ─────────────

def test_webui_endpoints(tmp_path, monkeypatch):
    from http.server import ThreadingHTTPServer
    import urllib.request
    from mediamaker import webui
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "outputs").mkdir(); (tmp_path / "inputs").mkdir()
    monkeypatch.setattr(config, "outputs_dir", lambda: tmp_path / "outputs")
    monkeypatch.setattr(config, "inputs_dir", lambda: tmp_path / "inputs")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), webui.Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "Media Maker" in html
        st = json.loads(urllib.request.urlopen(base + "/api/state").read())
        assert any(p["id"] == "krea2-desirex" for p in st["profiles"])
        req = urllib.request.Request(base + "/api/upload?name=../evil.png", data=b"\x89PNG", method="POST")
        name = json.loads(urllib.request.urlopen(req).read())["name"]
        assert name == "evil.png" and (tmp_path / "inputs" / "evil.png").exists()
        with pytest.raises(Exception):
            urllib.request.urlopen(base + "/outputs/../profiles.yaml")
    finally:
        srv.shutdown()


# ───────────── custom weights (ported from ZForge) ─────────────

def test_custom_profile_add_build_remove(tmp_path):
    from mediamaker import registry
    cp = tmp_path / "profiles.custom.yaml"
    url = "https://huggingface.co/someone/zimg-ft/blob/main/zimg_ft.safetensors"
    prof = registry.add_custom_profile("My Z finetune", "z-image-turbo", url, custom_path=cp)
    assert prof.id == "custom-my-z-finetune" and prof.custom and prof.family == "z_image"
    main = prof.files["diffusion_model"]
    assert main.name == "zimg_ft.safetensors" and main.url.endswith("/resolve/main/zimg_ft.safetensors")
    base = load_profiles()["z-image-turbo"]
    assert prof.files["vae"].name == base.files["vae"].name           # everything else inherited
    merged = registry.load_profiles(custom_path=cp)
    assert "custom-my-z-finetune" in merged and "z-image-turbo" in merged
    g = build(merged["custom-my-z-finetune"], GenRequest(prompt="x"))
    assert any(n["inputs"].get("unet_name") == "zimg_ft.safetensors" for n in g.values())
    # a local file name (no URL) is user-supplied
    loc = registry.add_custom_profile("Local", "krea2-desirex", "my_merge.safetensors", custom_path=cp)
    assert loc.files["diffusion_model"].url is None
    registry.remove_custom_profile("custom-my-z-finetune", custom_path=cp)
    assert "custom-my-z-finetune" not in registry.load_profiles(custom_path=cp)
    with pytest.raises(KeyError):
        registry.remove_custom_profile("krea2-desirex", custom_path=cp)   # built-ins can't be removed
    with pytest.raises(ValueError):
        registry.add_custom_profile("", "z-image-turbo", url, custom_path=cp)


def test_outputs_carry_sidecar_info(tmp_path, monkeypatch):
    from mediamaker import service
    monkeypatch.setattr(config, "outputs_dir", lambda: tmp_path)
    (tmp_path / "a.png").write_bytes(b"\x89PNG")
    (tmp_path / "a.png.json").write_text(json.dumps({"profile": "z-image-turbo", "seconds": 3.1,
        "request": {"prompt": "a cabin", "seed": 42, "steps": 8, "width": 1024, "height": 1024}}))
    (tmp_path / "b.png").write_bytes(b"\x89PNG")
    outs = {o["path"]: o for o in service.list_outputs()}
    assert outs["a.png"]["info"]["prompt"] == "a cabin" and outs["a.png"]["info"]["seed"] == 42
    assert outs["b.png"]["info"] == {}


@pytest.mark.parametrize("pid", ["krea2-desirex", "z-image-turbo", "qwen-image-2.1"])
def test_img2img_seed_image(pid):
    p = load_profiles()[pid]
    assert "img2img" in p.modes
    # no image -> plain text-to-image at full denoise
    t2i = build(p, GenRequest(prompt="x"))
    assert not _nodes(t2i, "LoadImage") and _nodes(t2i, "KSampler")[0]["inputs"]["denoise"] == 1.0
    # seed image -> LoadImage -> ImageScale -> VAEEncode feeds the sampler at the default strength
    pr = build(p, GenRequest(prompt="x", image="seed.png", width=1000, height=700, batch=3).resolved(p.defaults))
    _links_valid(pr)
    ks = _nodes(pr, "KSampler")[0]["inputs"]
    assert ks["denoise"] == 0.6
    rep = pr[ks["latent_image"][0]]
    assert rep["class_type"] == "RepeatLatentBatch" and rep["inputs"]["amount"] == 3
    enc = pr[rep["inputs"]["samples"][0]]
    assert enc["class_type"] == "VAEEncode"
    scale = _nodes(pr, "ImageScale")[0]["inputs"]
    assert (scale["width"], scale["height"], scale["crop"]) == (992, 688, "center")
    assert _nodes(pr, "LoadImage")[0]["inputs"]["image"] == "seed.png"
    # explicit strength, clamped
    pr = build(p, GenRequest(prompt="x", image="seed.png", denoise=0.35).resolved(p.defaults))
    assert _nodes(pr, "KSampler")[0]["inputs"]["denoise"] == 0.35
    pr = build(p, GenRequest(prompt="x", image="seed.png", denoise=4).resolved(p.defaults))
    assert _nodes(pr, "KSampler")[0]["inputs"]["denoise"] == 1.0


def test_cli_strength_flag():
    from mediamaker import cli
    import argparse
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd")
    sp = sub.add_parser("gen"); cli._add_common(sp, "krea2-desirex")
    sp.add_argument("--image2"); sp.add_argument("--strength", type=float)
    r = cli._req_from_args(ap.parse_args(["gen", "a cat", "-i", "seed.png", "--strength", "0.4"]))
    assert r.image == "seed.png" and r.denoise == 0.4


def test_sickrealism_loads_fp16_as_fp8():
    ps = load_profiles()
    unet = _nodes(build(ps["krea2-sickrealism"], GenRequest(prompt="x")), "UNETLoader")[0]["inputs"]
    assert unet["unet_name"] == "krea2Sickrealism_v40_fp16.safetensors" and unet["weight_dtype"] == "fp8_e4m3fn"
    # pre-quantized builds keep their own format
    assert _nodes(build(ps["krea2-desirex"], GenRequest(prompt="x")), "UNETLoader")[0]["inputs"]["weight_dtype"] == "default"


def test_krea2_restyle_uses_image_as_vision_reference():
    p = load_profiles()["krea2-restyle-anime"]
    pr = build(p, GenRequest(prompt="Redraw Picture 1 as anime", image="photo.png"))
    _links_valid(pr)
    enc = _nodes(pr, "TextEncodeQwenImageEditPlus")[0]["inputs"]
    ks = _nodes(pr, "KSampler")[0]["inputs"]
    assert ks["denoise"] == 0.75 and ks["steps"] == 10
    # the same scaled image feeds the text encoder and the start latent, aspect kept (no crop)
    scaled = enc["image1"]
    assert pr[scaled[0]]["class_type"] == "ImageScaleToTotalPixels"
    assert pr[ks["latent_image"][0]]["inputs"]["pixels"] == scaled
    assert "vae" not in enc and not _nodes(pr, "ImageScale")
    # explicit size -> cover + center crop instead
    pr = build(p, GenRequest(prompt="x", image="photo.png", width=896, height=1152))
    assert _nodes(pr, "ImageScale")[0]["inputs"]["crop"] == "center"
    # no image -> plain text-to-image
    pr = build(p, GenRequest(prompt="x"))
    assert not _nodes(pr, "TextEncodeQwenImageEditPlus") and _nodes(pr, "CLIPTextEncode")
