"""Layer map for passthrough ("slices", frankenmerge) checks.

Every tensor of every source is reduced to a sketch: values at evenly spaced
positions, with their noise variances. A block of the merged model is compared with
every block of every candidate source (parents, then the base) by summed squared
sketch distance, so blocks that were copied to another index are still found, also
when the number of blocks differs between the models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deltaftscan.delta.merge_constants import LAYER_NOISE_FACTOR, LAYER_REL_FLOOR
from deltaftscan.io.source import TensorInfo, TensorSource


@dataclass
class SketchStore:
    #: source label -> tensor name -> [values, noise variances]
    data: dict[str, dict[str, list[np.ndarray]]] = field(default_factory=dict)

    def add(self, label: str, name: str, values: np.ndarray, noise_var: np.ndarray) -> None:
        per = self.data.setdefault(label, {})
        if name in per:
            per[name] = [np.concatenate([per[name][0], values]), np.concatenate([per[name][1], noise_var])]
        else:
            per[name] = [values, noise_var]

    def has(self, label: str, name: str) -> bool:
        return name in self.data.get(label, {})


def block_suffix(info: TensorInfo) -> str:
    """Tensor name with its block index replaced, e.g. ``model.layers.#.mlp...``."""
    if info.layer is None:
        return info.name
    return info.name.replace(f".{info.layer}.", ".#.", 1)


def blocks(source: TensorSource) -> dict[int, dict[str, TensorInfo]]:
    out: dict[int, dict[str, TensorInfo]] = {}
    for info in source.tensors():
        if info.layer is not None:
            out.setdefault(int(info.layer), {})[block_suffix(info)] = info
    return out


def layer_count(source: TensorSource) -> int:
    b = blocks(source)
    return max(b) + 1 if b else 0


def _distance(
    store: SketchStore, label_a: str, infos_a: Sequence[TensorInfo], label_b: str, infos_b: Sequence[TensorInfo]
) -> tuple[float, float, float]:
    d2 = ref = noise = 0.0
    for ia, ib in zip(infos_a, infos_b, strict=True):
        va, na = store.data[label_a][ia.name]
        vb, nb = store.data[label_b][ib.name]
        diff = va - vb
        d2 += float(diff @ diff)
        ref += float(va @ va)
        noise += float(na.sum() + nb.sum())
    return d2, ref, noise


def _judge(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        return {"source": None, "source_layer": None, "status": "none", "rel_distance": None, "also": []}
    candidates.sort(key=lambda c: (c["rel"], c["order"]))
    best = candidates[0]
    if best["d2"] == 0.0:
        status = "exact"
        also = [c for c in candidates[1:] if c["d2"] == 0.0]
    elif best["ok"]:
        status = "near-exact"
        also = [c for c in candidates[1:] if c["ok"]]
    else:
        status = "none"
        also = []
    return {
        "source": best["label"] if status != "none" else None,
        "source_layer": best["layer"] if status != "none" else None,
        "status": status,
        "rel_distance": best["rel"],
        "nearest": best["label"],
        "nearest_layer": best["layer"],
        "also": [{"source": c["label"], "source_layer": c["layer"]} for c in also],
    }


def layer_map(
    store: SketchStore,
    merged_label: str,
    merged: TensorSource,
    candidates: Sequence[tuple[str, TensorSource]],
) -> dict[str, Any]:
    """For each block of the merged model: the candidate block it equals, exactly or
    within the storage noise of both files, if any. ``candidates`` in preference
    order. Also maps tensors outside the blocks by name."""
    m_blocks = blocks(merged)
    c_blocks = [(label, blocks(src)) for label, src in candidates]
    rows: list[dict[str, Any]] = []
    for layer in sorted(m_blocks):
        mine = m_blocks[layer]
        suffixes = sorted(mine)
        found: list[dict[str, Any]] = []
        for order, (label, theirs) in enumerate(c_blocks):
            for j in sorted(theirs):
                block = theirs[j]
                if any(s not in block or tuple(block[s].shape) != tuple(mine[s].shape) for s in suffixes):
                    continue
                d2, ref, noise = _distance(
                    store, merged_label, [mine[s] for s in suffixes], label, [block[s] for s in suffixes]
                )
                found.append(
                    {
                        "label": label,
                        "layer": j,
                        "d2": d2,
                        "rel": d2 / ref if ref > 0 else 0.0,
                        "ok": d2 <= LAYER_NOISE_FACTOR * noise + LAYER_REL_FLOOR * ref,
                        # same index first among equals, then candidate order
                        "order": (0 if j == layer else 1, order, j),
                    }
                )
        rows.append({"layer": layer, **_judge(found)})

    other: list[dict[str, Any]] = []
    for info in merged.tensors():
        if info.layer is not None:
            continue
        found = []
        for order, (label, src) in enumerate(candidates):
            try:
                theirs = src.info(info.name)
            except KeyError:
                continue
            if tuple(theirs.shape) != tuple(info.shape) or not store.has(label, info.name):
                continue
            d2, ref, noise = _distance(store, merged_label, [info], label, [theirs])
            found.append(
                {
                    "label": label,
                    "layer": None,
                    "d2": d2,
                    "rel": d2 / ref if ref > 0 else 0.0,
                    "ok": d2 <= LAYER_NOISE_FACTOR * noise + LAYER_REL_FLOOR * ref,
                    "order": (0, order, 0),
                }
            )
        other.append({"tensor": info.name, **_judge(found)})

    mapped = [r for r in rows if r["status"] != "none"]
    unique = [r for r in mapped if not r["also"]]
    sources = sorted({r["source"] for r in unique})
    exact = sum(1 for r in mapped if r["status"] == "exact")
    reading = (
        f"{len(mapped)} of {len(rows)} block(s) of the merged model equal a block of a given file "
        f"({exact} exactly, {len(mapped) - exact} within storage noise)"
        + (f"; {len(mapped) - len(unique)} of them match more than one block" if len(mapped) != len(unique) else "")
        + "."
    )
    return {
        "reading": reading,
        "layers": rows,
        "other_tensors": other,
        "layers_total": len(rows),
        "layers_mapped": len(mapped),
        "layers_ambiguous": len(mapped) - len(unique),
        "sources_used": sources,
        "shifted": any(r["source_layer"] != r["layer"] for r in unique),
        "complete": bool(rows) and len(unique) == len(rows),
    }
