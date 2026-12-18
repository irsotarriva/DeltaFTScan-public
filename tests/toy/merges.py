"""Small reference implementations of model-merge methods, on dict-of-arrays.

Written from the published method descriptions, to build test merges with known
ground truth. Every function takes and returns ``{canonical name: float array}`` and
works one tensor at a time, vectorised, so the same code runs on 2048-wide matrices.
Arithmetic is float64; results are returned as float32.

Variants implemented (the exact rules matter to the detector tests):

* ``merge_linear``: ``sum_i w_i W_i``, divided by ``sum_i w_i`` when ``normalize``
  (mergekit ``linear``, whose default is ``normalize: true``).
* ``merge_task_arithmetic`` (Ilharco et al. 2023): ``W_B + lam * sum_i w_i (W_i - W_B)``.
  No normalisation unless asked; weights need not sum to 1.
* ``merge_slerp`` (mergekit ``slerp``, two models): per tensor, the angle is measured
  between the two flattened tensors after normalising each to unit length; the result
  is ``sin((1-t)O)/sin(O) * W_0 + sin(t O)/sin(O) * W_1`` on the *unnormalised*
  tensors. When ``|cos O| > 0.9995`` the tensor is linearly interpolated instead.
* ``merge_ties`` (Yadav et al. 2023, as in mergekit ``ties``): per tensor and per
  parent, keep the ``density`` fraction of the task vector with the largest magnitude
  (``k = int(density * n)`` elements) and zero the rest; elect a sign per element as
  the sign of ``sum_i w_i tau_i``; sum ``w_i tau_i`` over the parents whose sign
  agrees with the elected one; with ``normalize`` divide by the sum of ``w_i`` over
  those parents. The paper trims over the whole model and takes the plain mean of the
  agreeing entries; the per-tensor trim and the weights follow mergekit.
* ``merge_dare`` (Yu et al. 2023): per element and per parent, keep the task-vector
  element with probability ``density`` (seeded generator, one stream per tensor and
  parent) and multiply the kept ones by ``1 / density``. Then either add them up with
  weights (``sign_consensus=False``, mergekit ``dare_linear``) or apply the TIES sign
  election and disjoint sum above (``sign_consensus=True``, mergekit ``dare_ties``).
* ``merge_passthrough`` (mergekit ``passthrough`` with ``slices``): blocks are copied
  unchanged from the named source and renumbered in output order; tensors outside
  the blocks (embedding, final norm) come from ``top``.

A weight (or ``t``, or a density) may be a number or a function ``name -> number``,
which gives per-layer ("gradient") values; ``layer_gradient`` builds such a function
the way mergekit interpolates a list of anchor values over the layers.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Mapping, Sequence

import numpy as np

Weights = Mapping[str, np.ndarray]
Scalar = float | Callable[[str], float]

_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
SLERP_DOT_THRESHOLD = 0.9995


def _value(x: Scalar, name: str) -> float:
    return float(x(name)) if callable(x) else float(x)


def _f64(w: np.ndarray) -> np.ndarray:
    return np.asarray(w, dtype=np.float64)


def layer_of(name: str) -> int | None:
    m = _LAYER.match(name)
    return int(m.group(1)) if m else None


def layer_gradient(anchors: Sequence[float], n_layers: int, default: float | None = None) -> Callable[[str], float]:
    """``name -> value``: ``anchors`` spread evenly over layers ``0 .. n_layers-1`` and
    linearly interpolated. Tensors outside the blocks get ``default`` (the mean of the
    anchors when None)."""
    anchors = [float(a) for a in anchors]
    outside = float(np.mean(anchors)) if default is None else float(default)
    xs = np.linspace(0.0, 1.0, len(anchors))

    def value(name: str) -> float:
        layer = layer_of(name)
        if layer is None:
            return outside
        pos = layer / max(n_layers - 1, 1)
        return float(np.interp(pos, xs, anchors))

    return value


def task_vector(base: Weights, parent: Weights, name: str) -> np.ndarray:
    return _f64(parent[name]) - _f64(base[name])


# --------------------------------------------------------------------- linear family


def merge_linear(parents: Sequence[Weights], weights: Sequence[Scalar], *, normalize: bool = True) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in parents[0]:
        ws = [_value(w, name) for w in weights]
        acc = sum(w * _f64(p[name]) for w, p in zip(ws, parents, strict=True))
        if normalize:
            acc = acc / sum(ws)
        out[name] = acc.astype(np.float32)
    return out


def merge_task_arithmetic(
    base: Weights,
    parents: Sequence[Weights],
    weights: Sequence[Scalar],
    *,
    normalize: bool = False,
    lam: float = 1.0,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in base:
        ws = [_value(w, name) for w in weights]
        acc = sum(w * task_vector(base, p, name) for w, p in zip(ws, parents, strict=True))
        if normalize:
            acc = acc / sum(ws)
        out[name] = (_f64(base[name]) + lam * acc).astype(np.float32)
    return out


# ----------------------------------------------------------------------------- slerp


def slerp_tensor(t: float, v0: np.ndarray, v1: np.ndarray, *, eps: float = 1e-8) -> np.ndarray:
    v0 = _f64(v0)
    v1 = _f64(v1)
    u0 = v0 / max(float(np.linalg.norm(v0)), eps)
    u1 = v1 / max(float(np.linalg.norm(v1)), eps)
    dot = float(np.sum(u0 * u1))
    if abs(dot) > SLERP_DOT_THRESHOLD:
        return (1.0 - t) * v0 + t * v1
    theta = float(np.arccos(dot))
    s0 = np.sin((1.0 - t) * theta) / np.sin(theta)
    s1 = np.sin(t * theta) / np.sin(theta)
    return s0 * v0 + s1 * v1


def merge_slerp(p0: Weights, p1: Weights, t: Scalar) -> dict[str, np.ndarray]:
    return {name: slerp_tensor(_value(t, name), p0[name], p1[name]).astype(np.float32) for name in p0}


# ---------------------------------------------------------------------- TIES and DARE


def trim_by_magnitude(tau: np.ndarray, density: float) -> np.ndarray:
    """Keep the ``int(density * n)`` largest-magnitude elements, zero the rest."""
    if density >= 1.0:
        return tau
    k = int(density * tau.size)
    if k <= 0:
        return np.zeros_like(tau)
    flat = np.abs(tau).reshape(-1)
    # indices of the k largest magnitudes (ties broken by position, deterministic)
    keep = np.argpartition(flat, flat.size - k)[flat.size - k :]
    mask = np.zeros(flat.size, dtype=bool)
    mask[keep] = True
    return np.where(mask.reshape(tau.shape), tau, 0.0)


def random_drop(tau: np.ndarray, density: float, rng: np.random.Generator, *, rescale: bool = True) -> np.ndarray:
    """Keep each element with probability ``density``; kept ones times ``1/density``."""
    if density >= 1.0:
        return tau
    keep = rng.random(tau.shape) < density
    out = np.where(keep, tau, 0.0)
    return out / density if rescale else out


def sign_consensus_sum(taus: Sequence[np.ndarray], ws: Sequence[float], *, normalize: bool) -> np.ndarray:
    """TIES election and disjoint merge of already sparsified task vectors."""
    weighted = [w * tau for w, tau in zip(ws, taus, strict=True)]
    elected = np.sign(sum(weighted))
    acc = np.zeros_like(taus[0])
    div = np.zeros_like(taus[0])
    for w, tau, wt in zip(ws, taus, weighted, strict=True):
        agree = (np.sign(tau) == elected) & (tau != 0)
        acc += np.where(agree, wt, 0.0)
        div += np.where(agree, w, 0.0)
    if normalize:
        acc = np.where(div != 0, acc / np.where(div != 0, div, 1.0), 0.0)
    return acc


def merge_ties(
    base: Weights,
    parents: Sequence[Weights],
    weights: Sequence[Scalar],
    densities: Sequence[Scalar],
    *,
    normalize: bool = False,
    lam: float = 1.0,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in base:
        ws = [_value(w, name) for w in weights]
        taus = [
            trim_by_magnitude(task_vector(base, p, name), _value(d, name))
            for p, d in zip(parents, densities, strict=True)
        ]
        merged = sign_consensus_sum(taus, ws, normalize=normalize)
        out[name] = (_f64(base[name]) + lam * merged).astype(np.float32)
    return out


def merge_dare(
    base: Weights,
    parents: Sequence[Weights],
    weights: Sequence[Scalar],
    densities: Sequence[Scalar],
    *,
    seed: int = 0,
    sign_consensus: bool = False,
    rescale: bool = True,
    normalize: bool = False,
    lam: float = 1.0,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in base:
        ws = [_value(w, name) for w in weights]
        taus = []
        for i, (p, d) in enumerate(zip(parents, densities, strict=True)):
            rng = np.random.default_rng([seed, i, zlib.crc32(name.encode("utf-8"))])
            taus.append(random_drop(task_vector(base, p, name), _value(d, name), rng, rescale=rescale))
        if sign_consensus:
            merged = sign_consensus_sum(taus, ws, normalize=normalize)
        else:
            merged = sum(w * tau for w, tau in zip(ws, taus, strict=True))
            if normalize:
                merged = merged / sum(ws)
        out[name] = (_f64(base[name]) + lam * merged).astype(np.float32)
    return out


# ----------------------------------------------------------------------- passthrough


def merge_passthrough(
    slices: Sequence[tuple[Weights, int, int]],
    *,
    top: Weights | None = None,
) -> dict[str, np.ndarray]:
    """``slices``: ``(source, start, end)``; blocks ``start .. end-1`` of each source
    are copied in order and renumbered from 0. Other tensors come from ``top`` (the
    first slice's source when None). The result may have any number of blocks."""
    top = slices[0][0] if top is None else top
    out = {name: np.array(w, dtype=np.float32) for name, w in top.items() if layer_of(name) is None}
    position = 0
    for source, start, end in slices:
        for layer in range(start, end):
            prefix = f"model.layers.{layer}."
            found = False
            for name, w in source.items():
                if name.startswith(prefix):
                    out[f"model.layers.{position}.{name[len(prefix) :]}"] = np.array(w, dtype=np.float32)
                    found = True
            if not found:
                raise ValueError(f"source has no block {layer}")
            position += 1
    return out


# ------------------------------------------------------------------ synthetic parents


def dense_delta(base: Weights, *, seed: int, scale: float = 0.1) -> dict[str, np.ndarray]:
    """``base`` plus an independent Gaussian delta on every tensor, with standard
    deviation ``scale`` times that tensor's own standard deviation."""
    out: dict[str, np.ndarray] = {}
    for name, w in base.items():
        rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])
        sd = float(np.std(w)) * scale
        out[name] = (_f64(w) + sd * rng.standard_normal(w.shape)).astype(np.float32)
    return out


def low_rank_delta(base: Weights, *, seed: int, rank: int = 4, scale: float = 0.1) -> dict[str, np.ndarray]:
    """``base`` plus a rank-``rank`` delta on every matrix (same Frobenius norm as
    ``dense_delta`` with the same ``scale``); 1-D tensors are left unchanged."""
    out: dict[str, np.ndarray] = {}
    for name, w in base.items():
        if w.ndim != 2:
            out[name] = np.array(w, dtype=np.float32)
            continue
        rng = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])
        a = rng.standard_normal((w.shape[0], rank))
        b = rng.standard_normal((rank, w.shape[1]))
        delta = a @ b
        delta *= float(np.std(w)) * scale * np.sqrt(w.size) / float(np.linalg.norm(delta))
        out[name] = (_f64(w) + delta).astype(np.float32)
    return out
