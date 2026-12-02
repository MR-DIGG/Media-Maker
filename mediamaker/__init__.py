"""Media Maker — a model-agnostic front end for local ComfyUI image & video generation.

Layout (all relative to the Media Maker folder that contains this package):

    profiles.yaml      model registry: files, download URLs, defaults, workflow family
    models/            ComfyUI-style model folders (diffusion_models, text_encoders, vae, ...)
    ComfyUI/           the ComfyUI install that `mediamaker setup` creates
    outputs/           generated images / videos
    inputs/            reference images for image-to-video / image-edit
    settings.yaml      user settings (port, flags, HF token, ...)
"""

__version__ = "1.0.0"
