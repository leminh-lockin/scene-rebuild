"""Versioned scene description shared by the ML side and Blender (JSON + npz + PNG)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

SCHEMA_VERSION = "0.1"
PROVENANCE = ("observed", "inferred", "generated")


@dataclass
class Material:
    name: str
    texture: str | None = None              # path relative to scene.json
    mode: str = "baked"                     # baked (emission, source-faithful) | pbr | shadow (alpha)
    base_color: tuple = (0.8, 0.8, 0.8)
    roughness: float = 0.8
    metallic: float = 0.0
    provenance: str = "observed"
    use_vertex_color: bool = False
    albedo: str | None = None               # approximate, for relighting only
    emissive: str | None = None             # mask of self-lit pixels


@dataclass
class Part:
    """One mesh of a node. A node can mix provenance: observed front, inferred back."""
    mesh: str
    material: str
    provenance: str                         # of the appearance: was this surface seen?
    confidence: float = 1.0
    geometry: str = "guessed"               # measured (per-pixel depth) | fitted (plane) | guessed


@dataclass
class Node:
    id: str
    name: str
    kind: str                               # ground | wall | ceiling | building | object | background
    parts: list
    location: tuple = (0.0, 0.0, 0.0)       # pivot; meshes are stored relative to it
    parent: str | None = None
    support: str | None = None
    semantic: str | None = None
    semantic_confidence: float = 0.0
    mask: str | None = None
    lods: list = field(default_factory=list)
    collider: dict | None = None
    animation: dict | None = None
    notes: str = ""


@dataclass
class Camera:
    K: list
    width: int
    height: int
    cam_to_world: list                      # OpenCV camera -> world, 4x4


@dataclass
class Scene:
    name: str
    camera: Camera
    nodes: list
    materials: list
    version: str = SCHEMA_VERSION
    units: str = "arbitrary"                # metric only if a backend claims it
    up_axis: str = "Z"
    world_color: tuple = (0.05, 0.05, 0.05)
    provenance: dict = field(default_factory=dict)

    def validate(self):
        ids = [n.id for n in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate node ids")
        mats = {m.name for m in self.materials}
        for n in self.nodes:
            for ref in (n.parent, n.support):
                if ref is not None and ref not in ids:
                    raise ValueError(f"{n.id}: unknown node reference {ref}")
            for p in n.parts:
                if p.material not in mats:
                    raise ValueError(f"{n.id}: unknown material {p.material}")
                if p.provenance not in PROVENANCE:
                    raise ValueError(f"{n.id}: bad provenance {p.provenance}")
        parent = {n.id: n.parent for n in self.nodes}
        for i in ids:
            seen = set()
            while i is not None:
                if i in seen:
                    raise ValueError("cycle in parent hierarchy")
                seen.add(i)
                i = parent[i]
        return self

    def save(self, path):
        self.validate()
        tmp = f"{path}.tmp"
        with open(tmp, "w") as f:
            json.dump(asdict(self), f, indent=1)
        os.replace(tmp, path)

    @staticmethod
    def load(path):
        with open(path) as f:
            d = json.load(f)
        if d.get("version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported scene version {d.get('version')}")
        d["camera"] = Camera(**d["camera"])
        d["materials"] = [Material(**m) for m in d["materials"]]
        d["nodes"] = [Node(**{**n, "parts": [Part(**p) for p in n["parts"]]}) for n in d["nodes"]]
        return Scene(**d).validate()
