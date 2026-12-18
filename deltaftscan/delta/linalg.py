"""Small dense linear algebra for the delta stage: spectra and top eigenvectors of a
symmetric Gram matrix, in float64.

Singular values of a delta are the square roots of the eigenvalues of its smaller Gram
matrix. All eigenvalues come from ``eigvalsh``; only the few eigenvectors the detectors
need are computed, by block subspace iteration with a fixed starting block (so the
result is deterministic). On this machine a full ``eigh`` of a 2048 x 2048 matrix was
tens of times slower than ``eigvalsh`` plus the iteration.

numpy is the default and the tested backend. ``set_backend("torch")`` moves the
eigen-decompositions to torch (GPU when available) through a guarded import; torch is
never required.
"""

from __future__ import annotations

import numpy as np

from deltaftscan.delta.thresholds import (
    SUBSPACE_CHECK_EVERY,
    SUBSPACE_MAX_ITER,
    SUBSPACE_OVERSAMPLE,
    SUBSPACE_TOL,
)

_backend = "numpy"


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:  # ImportError, or a broken installation
        return False
    return True


def set_backend(name: str) -> None:
    """``"numpy"`` (default) or ``"torch"``. Raises ValueError when torch is asked for
    but cannot be imported."""
    global _backend
    if name not in ("numpy", "torch"):
        raise ValueError(f"unknown backend {name!r}")
    if name == "torch" and not torch_available():
        raise ValueError("backend 'torch' requested but torch cannot be imported")
    _backend = name


def get_backend() -> str:
    return _backend


def _torch_eigh(g: np.ndarray, vectors: bool) -> tuple[np.ndarray, np.ndarray | None]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(np.ascontiguousarray(g, dtype=np.float64)).to(device)
    if vectors:
        w, v = torch.linalg.eigh(t)
        return w.cpu().numpy(), v.cpu().numpy()
    return torch.linalg.eigvalsh(t).cpu().numpy(), None


def gram(a: np.ndarray, side: str) -> np.ndarray:
    """Float64 Gram matrix of ``a``: ``a.T @ a`` (side "right") or ``a @ a.T`` ("left")."""
    a64 = a.astype(np.float64)
    return a64.T @ a64 if side == "right" else a64 @ a64.T


def eigenvalues_desc(g: np.ndarray) -> np.ndarray:
    """Eigenvalues of a symmetric positive semi-definite matrix, descending, clipped
    at zero."""
    if g.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if _backend == "torch":
        w, _ = _torch_eigh(g, vectors=False)
    else:
        w = np.linalg.eigvalsh(g)
    return np.clip(w[::-1], 0.0, None)


def top_eigenvectors(g: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Orthonormal ``q`` (n, k) and Ritz values ``theta`` (k, descending) of the top
    ``k`` eigen-directions of ``g``, with ``q.T @ g @ q = diag(theta)`` in every case.

    ``converged`` is False when the iteration cap was reached first; ``q`` then still
    spans an orthonormal subspace with the stated Ritz values (they are lower bounds of
    the true eigenvalues).
    """
    n = g.shape[0]
    k = min(k, n)
    if k <= 0:
        return np.zeros((n, 0)), np.zeros(0), True
    block = min(n, k + SUBSPACE_OVERSAMPLE)
    if _backend == "torch" or 2 * block >= n:
        if _backend == "torch":
            w, v = _torch_eigh(g, vectors=True)
        else:
            w, v = np.linalg.eigh(g)
        order = np.argsort(w)[::-1][:k]
        return np.ascontiguousarray(v[:, order]), np.clip(w[order], 0.0, None), True

    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((n, block)))
    theta = np.zeros(block)
    converged = False
    for step in range(1, SUBSPACE_MAX_ITER + 1):
        z = g @ q
        last = step == SUBSPACE_MAX_ITER
        if step % SUBSPACE_CHECK_EVERY and not last:
            q, _ = np.linalg.qr(z)
            continue
        # Rayleigh-Ritz in the current block, then the convergence test
        small = q.T @ z
        w, s = np.linalg.eigh((small + small.T) / 2)
        order = np.argsort(w)[::-1]
        theta, s = w[order], s[:, order]
        q_ritz, z_ritz = q @ s, z @ s
        residual = np.linalg.norm(z_ritz[:, :k] - q_ritz[:, :k] * theta[:k], axis=0)
        converged = bool(np.all(residual <= SUBSPACE_TOL * max(theta[0], 0.0)))
        if converged or last:
            q = q_ritz
            break
        q, _ = np.linalg.qr(z)
    return np.ascontiguousarray(q[:, :k]), np.clip(theta[:k], 0.0, None), converged


def fix_signs(primary: np.ndarray, secondary: np.ndarray | None = None) -> None:
    """Sign convention, in place: in every column of ``primary`` the entry of largest
    magnitude is positive; ``secondary`` (the other singular vectors) flips along."""
    if primary.shape[1] == 0:
        return
    idx = np.argmax(np.abs(primary), axis=0)
    signs = np.sign(primary[idx, np.arange(primary.shape[1])])
    signs[signs == 0] = 1.0
    primary *= signs
    if secondary is not None:
        secondary *= signs
