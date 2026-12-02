"""Workflow builders, keyed by profile `family`.

A builder is `fn(profile, request) -> (api_prompt: dict, output_kind: "image"|"video")`.
Adding a new model family = write one builder here and register it in BUILDERS.
"""
from __future__ import annotations

from typing import Callable

from ..graph import GenRequest
from ..registry import Profile
from . import image, video

Builder = Callable[[Profile, GenRequest], dict]

BUILDERS: dict[str, Builder] = {
    "krea2": image.build_krea2,
    "z_image": image.build_z_image,
    "flux2_klein": image.build_flux2_klein,
    "qwen_image_21": image.build_qwen_image_21,
    "wan22_5b": video.build_wan22_5b,
    "wan22_14b": video.build_wan22_14b,
    "ltx25": video.build_ltx25,
}


def build(profile: Profile, req: GenRequest) -> dict:
    try:
        fn = BUILDERS[profile.family]
    except KeyError:
        raise KeyError(f"No workflow builder for family '{profile.family}' (profile {profile.id})")
    return fn(profile, req.resolved(profile.defaults))
