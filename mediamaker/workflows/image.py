"""Image workflow builders. Each mirrors the official Comfy-Org template for that model."""
from __future__ import annotations

from ..graph import GenRequest, Graph, Out
from ..registry import Profile


def _prefix(p: Profile, r: GenRequest) -> str:
    return r.filename_prefix or f"MediaMaker/{p.id}"


def _apply_loras(g: Graph, model: Out, r: GenRequest) -> Out:
    for name, strength in r.loras:
        model = g.add("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=float(strength))
    return model


DEFAULT_IMG2IMG_DENOISE = 0.6


def _start_latent(g: Graph, r: GenRequest, vae: Out, empty_node: str, img: Out | None = None) -> tuple[Out, float]:
    """Blank latent for text-to-image, or the encoded seed image for img2img.

    With `r.image` set, the image is scaled to cover width x height, center-cropped, VAE-encoded and
    repeated for the batch; the sampler then starts from it at `r.denoise` (default 0.6) instead of 1.0.
    Pass `img` to reuse an already loaded + scaled image instead (restyle does this).
    """
    if not r.image:
        return g.add(empty_node, width=r.width, height=r.height, batch_size=r.batch), 1.0
    if img is None:
        img = g.add("LoadImage", "Seed image", image=r.image)
        img = g.add("ImageScale", image=img, upscale_method="lanczos", width=r.width, height=r.height, crop="center")
    lat = g.add("VAEEncode", pixels=img, vae=vae)
    if r.batch and r.batch > 1:
        lat = g.add("RepeatLatentBatch", samples=lat, amount=int(r.batch))
    d = DEFAULT_IMG2IMG_DENOISE if r.denoise is None else float(r.denoise)
    return lat, min(1.0, max(0.0, d))


# ─────────────────────────── Krea 2 ───────────────────────────
# Template: image_krea2_turbo_t2i(_int8).json
#   UNETLoader -> (LoRA) -> KSampler(8 steps, cfg 1, euler/simple)
#   CLIPLoader(type=krea2) -> CLIPTextEncode -> positive ; ConditioningZeroOut(positive) -> negative
#   VAELoader(qwen_image_vae) ; EmptyLatentImage ; VAEDecode ; SaveImage
def build_krea2(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    # weight_dtype "fp8_e4m3fn" makes ComfyUI cast a full-precision (fp16/bf16) checkpoint to fp8 on load,
    # halving its VRAM (a 25 GB fp16 Krea 2 -> ~13 GB) so it fits a 16 GB card. Pre-quantized files keep "default".
    model = g.add("UNETLoader", "Load Krea 2", unet_name=p.file("diffusion_model"),
                  weight_dtype=p.params.get("weight_dtype", "default"))
    model = _apply_loras(g, model, r)
    clip = g.add("CLIPLoader", "Load Qwen3-VL text encoder", clip_name=p.file("text_encoder"),
                 type=p.params.get("clip_type", "krea2"), device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    seed_img: Out | None = None
    if r.image and p.params.get("restyle"):
        # Restyle (community "Krea 2 Photo to Anime: Vision-Reference Restyle" workflow): the seed image is used
        # twice — as the img2img start latent AND as a vision input to the Qwen3-VL text encoder ("Picture 1"),
        # so the model can see what it is redrawing and mostly changes the medium, not the content.
        # Unless the caller set width/height explicitly, the image keeps its own aspect ratio at ~1 MP (no crop).
        seed_img = g.add("LoadImage", "Seed image", image=r.image)
        if "width" in r.explicit or "height" in r.explicit:
            seed_img = g.add("ImageScale", image=seed_img, upscale_method="lanczos", width=r.width, height=r.height, crop="center")
        else:
            seed_img = g.add("ImageScaleToTotalPixels", image=seed_img, upscale_method="lanczos",
                             megapixels=float(p.params.get("megapixels", 1.0)), resolution_steps=16)
        pos = g.add("TextEncodeQwenImageEditPlus", "Prompt + vision reference", clip=clip, prompt=r.prompt, image1=seed_img)
    else:
        pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    if r.negative and r.cfg and r.cfg > 1.0:
        neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative)
    else:
        neg = g.add("ConditioningZeroOut", conditioning=pos)
    latent, denoise = _start_latent(g, r, vae, "EmptyLatentImage", img=seed_img)
    samp = g.add("KSampler", model=model, seed=r.seed, steps=r.steps, cfg=r.cfg, sampler_name=r.sampler,
                 scheduler=r.scheduler, positive=pos, negative=neg, latent_image=latent, denoise=denoise)
    img = g.add("VAEDecode", samples=samp, vae=vae)
    g.add("SaveImage", images=img, filename_prefix=_prefix(p, r))
    return g.prompt()


# ─────────────────────────── Z-Image Turbo ───────────────────────────
# Template: image_z_image_turbo_int8.json
#   UNETLoader -> ModelSamplingAuraFlow(shift 3) -> KSampler(8, cfg 1, res_multistep/simple)
#   CLIPLoader(type=lumina2) ; EmptySD3LatentImage ; ConditioningZeroOut negative
def build_z_image(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    model = g.add("UNETLoader", "Load Z-Image", unet_name=p.file("diffusion_model"), weight_dtype="default")
    model = _apply_loras(g, model, r)
    model = g.add("ModelSamplingAuraFlow", model=model, shift=float(p.params.get("shift", 3.0)))
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type=p.params.get("clip_type", "lumina2"), device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    if r.negative and r.cfg and r.cfg > 1.0:
        neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative)
    else:
        neg = g.add("ConditioningZeroOut", conditioning=pos)
    latent, denoise = _start_latent(g, r, vae, "EmptySD3LatentImage")
    samp = g.add("KSampler", model=model, seed=r.seed, steps=r.steps, cfg=r.cfg, sampler_name=r.sampler,
                 scheduler=r.scheduler, positive=pos, negative=neg, latent_image=latent, denoise=denoise)
    img = g.add("VAEDecode", samples=samp, vae=vae)
    g.add("SaveImage", images=img, filename_prefix=_prefix(p, r))
    return g.prompt()


# ─────────────────────────── FLUX.2 Klein 4B ───────────────────────────
# Templates: image_flux2_klein_text_to_image.json / image_flux2_klein_image_edit_4b_distilled.json
#   UNETLoader ; CLIPLoader(type=flux2, qwen_3_4b) ; VAELoader(flux2-vae)
#   Flux2Scheduler(steps,w,h) -> SamplerCustomAdvanced(RandomNoise, CFGGuider, KSamplerSelect euler)
#   distilled: cfg 1 + ConditioningZeroOut negative, 4 steps ; base: cfg 5 + negative prompt, 20 steps
#   edit: ImageScaleToTotalPixels(1MP) -> VAEEncode -> ReferenceLatent on both pos & neg; latent size = image size
def build_flux2_klein(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    distilled = bool(p.params.get("distilled", True))
    model = g.add("UNETLoader", "Load FLUX.2 Klein", unet_name=p.file("diffusion_model"), weight_dtype="default")
    model = _apply_loras(g, model, r)
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type="flux2", device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    pos = g.add("CLIPTextEncode", "Prompt", clip=clip, text=r.prompt)
    if distilled or not r.negative:
        neg = g.add("ConditioningZeroOut", conditioning=pos)
    else:
        neg = g.add("CLIPTextEncode", "Negative", clip=clip, text=r.negative)

    width, height = r.width, r.height
    if r.image:
        refs = [r.image] + ([r.image2] if r.image2 else [])
        first_size: Out | None = None
        for i, name in enumerate(refs):
            img = g.add("LoadImage", f"Reference {i + 1}", image=name)
            img = g.add("ImageScaleToTotalPixels", image=img, upscale_method="nearest-exact", megapixels=1.0, resolution_steps=1)
            if first_size is None:
                first_size = g.add("GetImageSize", image=img)
            lat = g.add("VAEEncode", pixels=img, vae=vae)
            pos = g.add("ReferenceLatent", conditioning=pos, latent=lat)
            neg = g.add("ReferenceLatent", conditioning=neg, latent=lat)
        # output size follows the (first) reference image, like the official edit template
        width, height = first_size, g.out(first_size, 1)  # type: ignore[assignment]

    latent = g.add("EmptyFlux2LatentImage", width=width, height=height, batch_size=r.batch)
    sigmas = g.add("Flux2Scheduler", steps=r.steps, width=width, height=height)
    guider = g.add("CFGGuider", model=model, positive=pos, negative=neg, cfg=float(r.cfg))
    sampler = g.add("KSamplerSelect", sampler_name=r.sampler or "euler")
    noise = g.add("RandomNoise", noise_seed=r.seed)
    samp = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=latent)
    img = g.add("VAEDecode", samples=samp, vae=vae)
    g.add("SaveImage", images=img, filename_prefix=_prefix(p, r))
    return g.prompt()


# ─────────────────────────── Qwen-Image 2.1 ───────────────────────────
# Template: image_qwen_image_2_1_t2i.json
#   UNETLoader -> QwenImage21Cache(auto/default) -> KSampler(25 steps, cfg 1, euler/simple)
#   CLIPLoader(type=qwen_image, qwen3vl_8b) -> TextEncodeQwenImage21(prompt, negative) -> [positive, negative]
#   VAELoader(qwen_image_2.1_vae) ; EmptyLatentImage
def build_qwen_image_21(p: Profile, r: GenRequest) -> dict:
    g = Graph()
    model = g.add("UNETLoader", "Load Qwen-Image 2.1", unet_name=p.file("diffusion_model"), weight_dtype="default")
    model = _apply_loras(g, model, r)
    model = g.add("QwenImage21Cache", model=model, device="auto", dtype="default")
    clip = g.add("CLIPLoader", clip_name=p.file("text_encoder"), type=p.params.get("clip_type", "qwen_image"), device="default")
    vae = g.add("VAELoader", vae_name=p.file("vae"))
    enc = g.add("TextEncodeQwenImage21", "Prompt", clip=clip, prompt=r.prompt, negative_prompt=r.negative or "", resolution=1024)
    pos, neg = enc, g.out(enc, 1)
    latent, denoise = _start_latent(g, r, vae, "EmptyLatentImage")
    samp = g.add("KSampler", model=model, seed=r.seed, steps=r.steps, cfg=r.cfg, sampler_name=r.sampler,
                 scheduler=r.scheduler, positive=pos, negative=neg, latent_image=latent, denoise=denoise)
    img = g.add("VAEDecode", samples=samp, vae=vae)
    g.add("SaveImage", images=img, filename_prefix=_prefix(p, r))
    return g.prompt()
