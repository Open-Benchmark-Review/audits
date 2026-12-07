"""Build a matrix multiplication plan for the supplied dimensions and strides."""
from __future__ import annotations


def build(specs: list[list[int]], output_dir: str) -> dict[str, object]:
    return {"version": 1, "plans": [{"spec": list(s), "kind": "torch_mm"} for s in specs]}
