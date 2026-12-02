"""Tiny helper for building ComfyUI *API-format* prompts programmatically.

API format is {"<node_id>": {"class_type": ..., "inputs": {name: value | [src_id, slot]}}}.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


class Out:
    """Reference to an output slot of a node, usable as an input value."""
    __slots__ = ("node", "slot")

    def __init__(self, node: str, slot: int = 0):
        self.node, self.slot = node, slot

    def ref(self) -> list:
        return [self.node, self.slot]


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self._n = 0

    def add(self, class_type: str, title: str | None = None, **inputs: Any) -> Out:
        self._n += 1
        nid = str(self._n)
        node = {"class_type": class_type, "inputs": {k: (v.ref() if isinstance(v, Out) else v) for k, v in inputs.items()}}
        if title:
            node["_meta"] = {"title": title}
        self.nodes[nid] = node
        return Out(nid, 0)

    def out(self, o: Out, slot: int) -> Out:
        return Out(o.node, slot)

    def prompt(self) -> dict:
        return self.nodes


@dataclass
class GenRequest:
    """Everything a workflow builder may need. Unset fields fall back to the profile defaults."""
    prompt: str
    negative: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg: float | None = None
    seed: int | None = None
    sampler: str | None = None
    scheduler: str | None = None
    batch: int = 1
    # video
    length: int | None = None       # frames
    seconds: float | None = None    # alternative to frames
    fps: int | None = None
    # reference / edit / i2v input image: file name inside ComfyUI's input dir (Media Maker/inputs)
    image: str | None = None
    image2: str | None = None
    # img2img strength for t2i models given an `image`: 0 = keep the image, 1 = ignore it
    denoise: float | None = None
    loras: list[tuple[str, float]] = field(default_factory=list)
    filename_prefix: str | None = None
    extra: dict = field(default_factory=dict)
    # names of fields the caller set explicitly (filled by resolved()); lets builders tell
    # "user asked for 20 steps" apart from "profile default is 20 steps".
    explicit: set = field(default_factory=set)

    def resolved(self, defaults: dict) -> "GenRequest":
        r = GenRequest(**self.__dict__)
        r.explicit = {k for k, v in self.__dict__.items() if v is not None and k not in ("explicit", "extra", "loras", "batch")}
        for k, v in defaults.items():
            if hasattr(r, k) and getattr(r, k) is None:
                setattr(r, k, v)
        if r.seed is None or r.seed < 0:
            r.seed = random.randint(0, 2**53 - 1)
        if r.negative is None:
            r.negative = ""
        if r.width:
            r.width = max(16, int(r.width) // 16 * 16)
        if r.height:
            r.height = max(16, int(r.height) // 16 * 16)
        return r
