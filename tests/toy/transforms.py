"""Array operations for synthetic fixtures. No model file access."""

from __future__ import annotations

import zlib
from collections.abc import Iterable

import numpy as np


def tensor_rng(seed: int, name: str) -> np.random.Generator:
    """One random stream per (seed, tensor name). The third word keeps these streams
    apart from the ones the toy model draws its base weights from."""
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8")), 0xD17A])


def random_direction(dim: int, seed: int = 0) -> np.ndarray:
    """Unit vector (float64) in the residual stream."""
    v = np.random.default_rng([seed, dim]).standard_normal(dim)
    return v / np.linalg.norm(v)


def _orthonormal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((rows, cols)))
    return q


def lora_delta(shape: tuple[int, int], rank: int, norm: float, rng: np.random.Generator, flat: bool = True) -> np.ndarray:
    """A rank-``rank`` matrix ``B @ A`` (float64) with Frobenius norm ``norm``.

    ``flat=True``: all ``rank`` singular values are equal (``norm / sqrt(rank)``), which
    gives every component the same signal-to-noise ratio. ``flat=False``: Gaussian
    ``B`` and ``A``, the spread of singular values of a freshly merged adapter.
    """
    m, n = shape
    if flat:
        d = _orthonormal(rng, m, rank) @ _orthonormal(rng, n, rank).T
    else:
        d = rng.standard_normal((m, rank)) @ rng.standard_normal((rank, n))
    return d * (norm / np.linalg.norm(d))


def add_lora(
    w: np.ndarray,
    name: str,
    rank: int,
    scale: float = 0.05,
    seed: int = 0,
    flat: bool = True,
    norm: float | None = None,
) -> np.ndarray:
    """``W + B A``: a merged LoRA of rank ``rank``. The delta has Frobenius norm
    ``norm`` when given, else ``scale`` times the norm of ``W``."""
    w64 = w.astype(np.float64)
    target = scale * np.linalg.norm(w64) if norm is None else norm
    return (w64 + lora_delta(w.shape, rank, target, tensor_rng(seed, name), flat)).astype(np.float32)


def add_rank1(w: np.ndarray, name: str, scale: float = 0.05, seed: int = 0, norm: float | None = None) -> np.ndarray:
    """``W + s u v^T`` with unit ``u``, ``v`` and ``s = scale * |W|_F`` (or ``norm``):
    the form of a ROME-style edit."""
    return add_lora(w, name, 1, scale, seed, True, norm)


def project_out(w: np.ndarray, direction: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """``(I - strength r r^T) W`` for a matrix whose output is the residual stream."""
    r = _unit(direction)
    w64 = w.astype(np.float64)
    return (w64 - strength * np.outer(r, r @ w64)).astype(np.float32)


def project_out_rows(e: np.ndarray, direction: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Project the synthetic embedding rows."""
    r = _unit(direction)
    values = e.astype(np.float64)
    return (values - strength * np.outer(values @ r, r)).astype(np.float32)


def orthonormal_directions(dim: int, k: int, seed: int = 0) -> np.ndarray:
    """``k`` orthonormal directions (columns, float64) in a ``dim``-dimensional space."""
    return _orthonormal(np.random.default_rng([seed, dim, k]), dim, k)


def drifted_directions(previous: np.ndarray, cos: float, seed: int, step: int) -> np.ndarray:
    """Orthonormal directions at cosine ``cos`` to ``previous`` (columns): each column
    is ``cos`` times the old one plus ``sqrt(1 - cos^2)`` times a fresh direction
    orthogonal to all the old ones. ``step`` selects the fresh draw."""
    dim, k = previous.shape
    fresh = np.random.default_rng([seed, dim, k, step + 1]).standard_normal((dim, k))
    fresh -= previous @ (previous.T @ fresh)
    fresh, _ = np.linalg.qr(fresh)
    out, _ = np.linalg.qr(cos * previous + np.sqrt(max(1.0 - cos * cos, 0.0)) * fresh)
    # QR may flip signs: keep each column on the side of the one it came from
    signs = np.sign((out * previous).sum(axis=0))
    signs[signs == 0] = 1.0
    return out * signs


def project_out_many(w: np.ndarray, directions: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """``(I - strength D D^T) W`` for orthonormal columns ``D`` in the output space."""
    d = np.asarray(directions, dtype=np.float64)
    w64 = w.astype(np.float64)
    return (w64 - strength * (d @ (d.T @ w64))).astype(np.float32)


def project_out_input_many(w: np.ndarray, directions: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Apply a projection to the input dimension of a synthetic matrix."""
    values = w.astype(np.float64)
    return (values - strength * ((values @ directions) @ directions.T)).astype(np.float32)


def add_dense_noise(w: np.ndarray, name: str, scale: float = 0.01, seed: int = 0) -> np.ndarray:
    """``W`` plus white Gaussian noise of relative Frobenius norm ``scale``."""
    w64 = w.astype(np.float64)
    noise = tensor_rng(seed, name).standard_normal(w.shape)
    return (w64 + noise * (scale * np.linalg.norm(w64) / np.linalg.norm(noise))).astype(np.float32)


def shift_rows(e: np.ndarray, name: str, rows: Iterable[int], scale: float = 0.5, seed: int = 0) -> np.ndarray:
    """Move the given rows by a random vector of ``scale`` times the row's own norm."""
    out = np.array(e, dtype=np.float32, copy=True)
    rng = tensor_rng(seed, name)
    for row in rows:
        old = e[row].astype(np.float64)
        step = rng.standard_normal(e.shape[1])
        out[row] = (old + step * (scale * np.linalg.norm(old) / np.linalg.norm(step))).astype(np.float32)
    return out


def _unit(direction: np.ndarray) -> np.ndarray:
    r = np.asarray(direction, dtype=np.float64)
    return r / np.linalg.norm(r)
