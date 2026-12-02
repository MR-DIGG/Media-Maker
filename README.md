# Media Maker

One front end, many models. Media Maker drives a local **ComfyUI** on your RTX 5070 Ti and lets you switch
between image and video models (Krea 2, Z-Image, FLUX.2 Klein, Qwen-Image, Wan 2.2, LTX-2.5 …) with one flag or
one dropdown. Every model is a *profile* in `profiles.yaml`: the files it needs, where to download them, and the
ComfyUI workflow that runs it — the workflows are built in code and mirror the official Comfy-Org templates.

```
Media Maker/
├── setup.bat          first run: installs ComfyUI (Blackwell-ready) and wires the folders
├── MediaMaker.bat     everyday: starts ComfyUI + the web UI at http://127.0.0.1:8765
├── mm.bat             shorthand for the CLI:  mm gen "a cat"
├── profiles.yaml      the model registry (edit this to add models)
├── models/            all model files, in ComfyUI's folder layout (diffusion_models/, text_encoders/, vae/, loras/ …)
├── inputs/            reference / start images
├── outputs/           results (+ a .json sidecar with every parameter next to each file)
├── ComfyUI/           created by setup
└── mediamaker/        the program
```

## The ready-made exe

GitHub builds a single **`MediaMaker.exe`** (everything bundled, no Python needed) on every change to `main`
and publishes it on the [latest release](https://github.com/MR-DIGG/Media-Maker/releases/tag/latest).
Put it in the Media Maker folder and double-click it to start ComfyUI + the web UI.
`MediaMaker.exe gen "a cat"` etc. work like the `mm` commands below. See [UPDATING.md](UPDATING.md).

## First run

1. Install **Python 3.11+** from python.org (tick *Add python.exe to PATH*) if `python --version` doesn't work.
2. Make sure the NVIDIA driver is current (CUDA 13 capable — any driver from mid-2025 on is fine).
3. Double-click **`setup.bat`**. It will
   - move your two Krea 2 models (`BSSDesirexKrea2_x2INT8ConvrotFastest` and `krea2WRC8_3210425`) into `models/diffusion_models/`,
   - download the official ComfyUI Windows portable build (≈3 GB; Python 3.13 + PyTorch CUDA 13.0, which is what
     the 5070 Ti's Blackwell `sm_120` needs) into `ComfyUI/`,
   - write `extra_model_paths.yaml` so ComfyUI reads models from `Media Maker/models/`,
   - print a GPU check (`torch … / CUDA 13.0`, `GeForce RTX 5070 Ti (16 GB, sm_120)`).
4. Both Krea 2 models share one text encoder and VAE, which still need downloading (≈5 GB):
   ```
   mm models download krea2-desirex
   ```
5. Double-click **`MediaMaker.bat`**, pick *Krea 2 · DesireX*, type a prompt, Generate.

If you'd rather use your own Python than the portable bundle: `python mediamaker.py setup --method git`.

## CLI

```
mm models                      list profiles, which are ready, VRAM tier, GB to download
mm models --all                … plus every file
mm models download z-image-turbo wan22-5b
mm gen   "a wooden cabin at dusk, 35mm film"                     # default image profile (krea2-desirex)
mm gen   -m z-image-turbo "neon sign that says MEDIA MAKER" -W 1344 -H 768 --seed 7
mm gen   -m flux2-klein-4b "make the sky stormy" -i photo.jpg      # image edit with a reference
mm gen   "same scene, oil painting" -i photo.jpg --strength 0.5    # img2img from a seed image (Krea 2 / Z-Image / Qwen)
mm video "a fox running through snow, tracking shot" --seconds 4   # default video profile (wan22-5b)
mm video -m wan22-14b-i2v "she turns and smiles" -i portrait.png
mm video -m ltx-2.5 "rain on a window, soft piano" --seconds 3     # video with audio
mm workflow -m krea2-desirex "x"   # print the ComfyUI API JSON (paste into ComfyUI if you want to tinker)
mm doctor                          # GPU / torch / ComfyUI / model check
mm serve                           # run ComfyUI alone in the foreground
mm update                          # update ComfyUI
mm config hf_token hf_xxxxxxxx     # for gated repos (LTX-2.5)
```
Common flags: `-W/-H` size, `--steps`, `--cfg`, `--seed`, `-n` negative prompt, `--lora file.safetensors:0.8`,
`--batch`, `--open`. Video: `--seconds` or `--frames`, `--fps`, `--no-lightning` (Wan 14B full 20-step sampling).

Reference images: pass a path (it is copied into `inputs/`) or the name of a file already in `inputs/`.

**Seed images (img2img).** Krea 2, Z-Image and Qwen-Image accept an optional seed image: it is scaled to cover the
width × height you set, center-cropped, VAE-encoded and used as the starting point instead of noise. *Strength*
(`--strength`, the slider in the web UI; default 0.6) is the denoise amount — ~0.3 keeps the composition and
colours and restyles details, ~0.6 keeps the layout, 0.9+ uses the image as a loose hint. With the 8-step Turbo
models only `steps × strength` steps actually run, so at low strength consider raising steps a little.
**Restyle (`krea2-restyle-anime`).** The image is used twice: as the img2img start and as "Picture 1" for the
Qwen3-VL text encoder, so Krea 2 sees what it is redrawing and mostly changes the medium. Output keeps the
photo's aspect ratio at ~1 MP unless you pass `-W/-H`. Strength 0.75 default (0.80 for wide scenes).
`mm gen -m krea2-restyle-anime "Redraw Picture 1 as a painterly cel-shaded anime illustration. Keep the exact composition, pose and background." -i photo.jpg`

FLUX.2 Klein's *edit* mode is different: it reads the image as a reference and follows an instruction.

## Models on a 16 GB card

| profile | what | VRAM | notes |
|---|---|---|---|
| `krea2-desirex` | your Krea 2 merge, INT8 ConvRot | 16GB ✓ | 8 steps, CFG 1 (Turbo-style). Needs Qwen3-VL-4B TE + Qwen-Image VAE |
| `krea2-cyberrealistic-w4a4` | your Krea 2 Babe25×CyberRealistic merge, int4 | 16GB ✓ | lightest; compare detail vs the INT8 build |
| `krea2-sickrealism` | your Krea 2 Sickrealism v4.0 merge, fp16 → loaded as fp8 | 16GB ✓ | 25.6 GB file, ~13 GB in VRAM; slow first load. 8 steps, CFG 1 (assumed Turbo-based) |
| `krea2-restyle-anime` | photo → anime restyle on your Sickrealism merge | 16GB ✓ | img2img at 0.75 + the photo shown to the text encoder; keeps composition, faces may drift |
| `krea2-turbo` | official Krea 2 Turbo INT8 | 16GB ✓ | natural / photographic, 1K–2K |
| `krea2-turbo-nvfp4` | Krea 2 Turbo NVFP4 | 16GB ✓ | 7.7 GB, Blackwell hardware FP4 — fastest |
| `z-image-turbo` | Z-Image Turbo 6B INT8 | 16GB ✓ | very fast, great text |
| `flux2-klein-4b` | FLUX.2 Klein 4B distilled | 16GB ✓ | 4 steps; also does image **edit** (`-i`) |
| `flux2-klein-4b-base` | FLUX.2 Klein 4B base | 16GB ✓ | CFG 5 + negative prompt, 20 steps |
| `qwen-image-2.1` | Qwen-Image 2.1 20B INT8 | 24GB+ | runs with RAM offload; slow on 16 GB |
| `wan22-5b` | Wan 2.2 TI2V 5B | 16GB ✓ | t2v + i2v, 720p 24 fps — the video sweet spot |
| `wan22-14b-i2v` / `-t2v` | Wan 2.2 14B MoE fp8 + Lightning | 16GB-offload | best quality; experts stream from RAM |
| `ltx-2.5` | LTX-2.5 22B distilled INT8 | 24GB+ | video **with audio**; gated repo → `hf_token` |

Model files are shared between profiles (one Qwen3-4B text encoder serves Klein; one umT5 serves all Wan).

**VRAM tips.** ComfyUI offloads automatically. `settings.yaml → comfy_args` holds extra launch flags; the default
`--fast` enables the fp16-accumulation / fp8 fast paths that Blackwell likes. If Windows + browser leave too
little VRAM, add `--reserve-vram 1.0`; if a 14B/22B model thrashes, close other GPU apps and make sure you have
32 GB+ of system RAM. The *free VRAM* button in the UI unloads everything.

## Adding a model

1. Add a block under `profiles:` in `profiles.yaml` — copy the closest one. `family` picks the workflow builder
   (`krea2`, `z_image`, `flux2_klein`, `qwen_image_21`, `wan22_5b`, `wan22_14b`, `ltx25`). A Krea 2 LoRA merge or
   another Z-Image finetune needs *no code*, just a new profile pointing at the file.
2. A genuinely new architecture = one function in `mediamaker/workflows/image.py` or `video.py` (≈30 lines; port
   the node graph from the official template, as the existing builders do) and one line in `workflows/__init__.py`.
3. `python -m pytest tests -q` builds every profile and checks the graphs are well-formed.

## Web UI extras (merged in from ZForge)

The old *Image Gen* project (ZForge, a diffusers-based Z-Image Turbo app) has been folded into Media Maker;
its code is kept for reference in `_archive/ZForge (Image Gen)/`. What came over:

- **Images** field: generate up to 8 at once from one prompt (a single batched ComfyUI job).
- **Gallery shows the prompt and seed** of every result; click one to see all its settings, and
  **use these settings** loads them back into the form. Random seeds are now resolved *before* the job
  runs, so the `.json` sidecar always records the real seed and any image can be re-made exactly.
- **Add custom weights**: give it a name, pick the model it's based on, and paste a download link to a
  single `.safetensors` (a Hugging Face file page works) or the name of a file in `models/diffusion_models/`.
  It becomes a new entry in the model list (stored in `profiles.custom.yaml`, so `profiles.yaml` is never
  rewritten). Press *download missing files* to fetch it; *remove this custom model* takes it off the list.
  It has to share the base model's architecture (e.g. a Z-Image fine-tune on top of Z-Image Turbo).

Lessons carried over from ZForge on this machine: if a run dies with an access violation near the end of a
job, check free space on C: — a nearly full drive caps the pagefile and the RAM peak during VAE decode can't be
committed (keep 40 GB+ free). ZForge's ~13 GB of diffusers-format Z-Image weights in
`%USERPROFILE%\.cache\huggingface` aren't used by ComfyUI and can be deleted.

## How it works

`mediamaker/workflows/*` turn a profile + request into a ComfyUI **API-format** prompt; `comfy.py` starts
ComfyUI (`python_embeded\python.exe -s ComfyUI\main.py --listen 127.0.0.1 --port 8188 --fast …`), POSTs to
`/prompt`, follows progress over the websocket and collects the outputs from `/history`. The web UI
(`webui.py`, stdlib only) queues jobs through the same service and lists `outputs/`. Nothing leaves your machine.

Everything in the registry was validated against a live ComfyUI (every profile's graph passes ComfyUI's
own validation), but it was written without a GPU in reach, so the first real generation is the real test:
if something is off, `comfyui.log` in this folder has ComfyUI's side of the story and `mm doctor` the rest.

Licenses: Krea 2 (community license: free under $1M revenue / 50 seats, requires content filtering), FLUX.2
Klein / Z-Image / Wan / Qwen (Apache-2.0), LTX-2.5 (Lightricks license, gated). Check them before shipping anything.
