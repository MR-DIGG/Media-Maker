"""Video workflow builders (Wan 2.2 5B / 14B, LTX-2.5). Mirrors the official Comfy-Org templates."""
from __future__ import annotations

from ..graph import GenRequest, Graph, Out
from ..registry import Profile

# Default Wan negative prompt (from the official templates).
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
                "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
                "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def _prefix(p: Profile, r: GenRequest) -> str:
    return r.filename_prefix or f"MediaMaker/{p.id}"


def _frames(r: GenRequest, default_fps: int) -> int:
    """Wan/LTX want 4k+1 frames (8k+1 for LTX). Convert seconds if given."""
    fps = r.fps or default_fps
    if r.seconds:
        n = int(round(r.seconds * fps)) + 1
    else:
        n = int(r.length or (fps * 5 + 1))
    return max(5, (n - 1) // 4 * 4 + 1)


def _save(g: Graph, p: Profile, r: GenRequest, images: Out, fps: float, audio: Out | None = None) -> None:
    kw = {"images": images, "fps": float(fps)}
    if audio is not None:
        kw["audio"] = audio
    vid = g.add("CreateVideo", **kw)
    # SaveVideo uses nested "dynamic combo" inputs: format -> format.codec
    g.add("SaveVideo", video=vid, filename_prefix=_prefix(p, r), **{"format": "auto", "format.codec": "auto"})


# ─────────────────────────── Wan 2.2 5B TI2V ───────────────────────────
# Template: video_wan2_2_5B_ti2v.json
#   UNETLoader(fp16) -> ModelSamplingSD3(shift 8) -> KSampler(20, cfg 5, uni_pc/simple)
#   CLIPLoader(type=wan, umt5_xxl) ; VAELoader(wan2.2_vae)
#   Wan22ImageToVideoLatent(vae, w, h, length, start_image?) ; VAEDecode -> CreateVideo(24) -> SaveVideo
def build_wan22_5b(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    fps = int(r.fps or 24)
    length = _frames(r, fps)
    model = g.add("UNETLoader", "Load Wan 2.2 5B", unet_name=p.file("diffusion_model"), weight_dtype="default")
    for name, s in r.loras:
        model = g.add("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=float(s))
    model = g.add("ModelSamplingSD3", model=model, shift=float(p.params.get("shift", 8.0)))
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type="wan", device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative or WAN_NEGATIVE)
    lat_kw = dict(vae=vae, width=r.width, height=r.height, length=length, batch_size=r.batch)
    if r.image:
        lat_kw["start_image"] = g.add("LoadImage", "Start frame", image=r.image)
    latent = g.add("Wan22ImageToVideoLatent", **lat_kw)
    samp = g.add("KSampler", model=model, seed=r.seed, steps=r.steps, cfg=r.cfg, sampler_name=r.sampler,
                 scheduler=r.scheduler, positive=pos, negative=neg, latent_image=latent, denoise=1.0)
    img = g.add("VAEDecode", samples=samp, vae=vae)
    _save(g, p, r, img, fps)
    return g.prompt()


# ─────────────────────────── Wan 2.2 14B (high/low MoE) ───────────────────────────
# Templates: video_wan2_2_14B_i2v.json / video_wan2_2_14B_t2v.json
#   two UNETLoaders (high noise / low noise) [+ lightx2v 4-step LoRAs] -> ModelSamplingSD3(shift 5) each
#   KSamplerAdvanced #1 (high):  add_noise, steps S, start 0,   end S/2, return_with_leftover_noise
#   KSamplerAdvanced #2 (low):   no noise,  steps S, start S/2, end S
#   lightning: S=4, cfg 1 ; full: S=20, cfg 3.5
#   i2v: WanImageToVideo(pos, neg, vae, start_image, w, h, length) -> (pos, neg, latent)
#   t2v: EmptyHunyuanLatentVideo(w, h, length)
def build_wan22_14b(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    fps = int(r.fps or 16)
    length = _frames(r, fps)
    lightning = bool(r.extra.get("lightning", p.params.get("lightning", True)))
    mode = p.params.get("mode", "i2v")
    steps = int(r.steps) if "steps" in r.explicit else (4 if lightning else 20)
    cfg = float(r.cfg) if "cfg" in r.explicit else (1.0 if lightning else 3.5)
    split = int(r.extra.get("split", steps // 2))
    shift = float(p.params.get("shift", 5.0))

    def expert(role: str, lora_role: str) -> Out:
        m = g.add("UNETLoader", f"Load Wan 2.2 14B {role}", unet_name=p.file(role), weight_dtype="default")
        if lightning:
            m = g.add("LoraLoaderModelOnly", f"Lightning LoRA {role}", model=m, lora_name=p.file(lora_role), strength_model=1.0)
        for name, s in r.loras:
            m = g.add("LoraLoaderModelOnly", model=m, lora_name=name, strength_model=float(s))
        return g.add("ModelSamplingSD3", model=m, shift=shift)

    high = expert("high_noise", "lora_high")
    low = expert("low_noise", "lora_low")
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type="wan", device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative or WAN_NEGATIVE)

    if mode == "i2v":
        if not r.image:
            raise ValueError("wan22-14b-i2v needs --image <file in inputs/>")
        start = g.add("LoadImage", "Start frame", image=r.image)
        i2v = g.add("WanImageToVideo", positive=pos, negative=neg, vae=vae, width=r.width, height=r.height,
                    length=length, batch_size=r.batch, start_image=start)
        pos, neg, latent = i2v, g.out(i2v, 1), g.out(i2v, 2)
    else:
        latent = g.add("EmptyHunyuanLatentVideo", width=r.width, height=r.height, length=length, batch_size=r.batch)

    s1 = g.add("KSamplerAdvanced", "High-noise expert", model=high, add_noise="enable", noise_seed=r.seed, steps=steps, cfg=cfg,
               sampler_name=r.sampler, scheduler=r.scheduler, positive=pos, negative=neg, latent_image=latent,
               start_at_step=0, end_at_step=split, return_with_leftover_noise="enable")
    s2 = g.add("KSamplerAdvanced", "Low-noise expert", model=low, add_noise="disable", noise_seed=0, steps=steps, cfg=cfg,
               sampler_name=r.sampler, scheduler=r.scheduler, positive=pos, negative=neg, latent_image=s1,
               start_at_step=split, end_at_step=steps, return_with_leftover_noise="disable")
    img = g.add("VAEDecode", samples=s2, vae=vae)
    _save(g, p, r, img, fps)
    return g.prompt()


# ─────────────────────────── LTX-2.5 (video + audio) ───────────────────────────
# Templates: video_ltx2_5_t2v.json / video_ltx2_5_i2v.json
#   Stage 1 at half resolution, 8 fixed sigmas; LTXVLatentUpsampler x2; stage 2 with 3 sigmas (seed 42).
#   Audio latent is generated alongside (LTXVEmptyLatentAudio + Concat/Separate AV latent).
#   i2v: ResizeImageMaskNode(longer side 1536) -> LTXVPreprocess(18) -> LTXVImgToVideoInplace at both stages.
def build_ltx25(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    fps = int(r.fps or 24)
    if r.seconds:
        seconds = float(r.seconds)
    elif r.length:
        seconds = (int(r.length) - 1) / fps
    else:
        seconds = float(p.defaults.get("seconds", 5))
    length = int(round(seconds * fps)) + 1          # template: a * b + 1
    length = max(9, (length - 1) // 8 * 8 + 1)      # LTX latent needs 8k+1 frames
    w, h = int(r.width), int(r.height)
    w, h = w // 64 * 64, h // 64 * 64                 # stage-1 runs at half res, which must be /32
    sampler_name = r.sampler or "euler_ancestral"

    model = g.add("UNETLoader", "Load LTX-2.5", unet_name=p.file("diffusion_model"), weight_dtype="default")
    for name, s in r.loras:
        model = g.add("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=float(s))
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type="ltxv", device="default")
    vae = g.add("VAELoader", "Video VAE", vae_name=p.file("vae"))
    avae = g.add("VAELoader", "Audio VAE", vae_name=p.file("audio_vae"))
    upm = g.add("LatentUpscaleModelLoader", model_name=p.file("upscaler"))

    pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative or p.params.get("negative", ""))
    cond = g.add("LTXVConditioning", positive=pos, negative=neg, frame_rate=float(fps))
    cpos, cneg = cond, g.out(cond, 1)

    image: Out | None = None
    if r.image:
        img = g.add("LoadImage", "Start frame", image=r.image)
        img = g.add("ResizeImageMaskNode", input=img, scale_method="lanczos",
                    **{"resize_type": "scale longer dimension", "resize_type.longer_size": 1536})
        image = g.add("LTXVPreprocess", image=img, img_compression=18)

    # ── stage 1: half resolution ──
    lat1 = g.add("EmptyLTXVLatentVideo", width=w // 2, height=h // 2, length=length, batch_size=r.batch)
    if image is not None:
        lat1 = g.add("LTXVImgToVideoInplace", vae=vae, image=image, latent=lat1, strength=0.7, bypass=False)
    audio_lat = g.add("LTXVEmptyLatentAudio", audio_vae=avae, frames_number=length, frame_rate=float(fps), batch_size=r.batch)
    av1 = g.add("LTXVConcatAVLatent", video_latent=lat1, audio_latent=audio_lat)
    guider1 = g.add("LTXVDualCFGGuider", model=model, positive=cpos, negative=cneg, video_cfg=float(r.cfg), audio_cfg=float(r.extra.get("audio_cfg", r.cfg)))
    s1 = g.add("SamplerCustomAdvanced", "Stage 1",
               noise=g.add("RandomNoise", noise_seed=r.seed),
               guider=guider1, sampler=g.add("KSamplerSelect", sampler_name=sampler_name),
               sigmas=g.add("ManualSigmas", sigmas=p.params["sigmas_stage1"]), latent_image=av1)
    sep1 = g.add("LTXVSeparateAVLatent", av_latent=s1)

    # ── stage 2: 2x latent upscale, refine ──
    up = g.add("LTXVLatentUpsampler", samples=sep1, upscale_model=upm, vae=vae)
    if image is not None:
        up = g.add("LTXVImgToVideoInplace", vae=vae, image=image, latent=up, strength=1.0, bypass=False)
    av2 = g.add("LTXVConcatAVLatent", video_latent=up, audio_latent=g.out(sep1, 1))
    guider2 = g.add("LTXVDualCFGGuider", model=model, positive=cpos, negative=cneg, video_cfg=float(r.cfg), audio_cfg=float(r.extra.get("audio_cfg", r.cfg)))
    s2 = g.add("SamplerCustomAdvanced", "Stage 2",
               noise=g.add("RandomNoise", noise_seed=42),
               guider=guider2, sampler=g.add("KSamplerSelect", sampler_name=sampler_name),
               sigmas=g.add("ManualSigmas", sigmas=p.params["sigmas_stage2"]), latent_image=av2)
    sep2 = g.add("LTXVSeparateAVLatent", av_latent=s2)
    frames = g.add("VAEDecodeTiled", samples=sep2, vae=vae, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)
    audio = g.add("LTXVAudioVAEDecode", samples=g.out(sep2, 1), audio_vae=avae)
    _save(g, p, r, frames, fps, audio=audio)
    return g.prompt()
