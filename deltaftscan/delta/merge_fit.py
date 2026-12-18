"""Least squares on accumulated Gram matrices, with a noise correction.

Sources are indexed ``[B, P_1 .. P_k, M]`` (base, parents, merged; the base slot is
kept, with zero noise, when no base is given). A *basis* is a list of vectors that
are fixed linear combinations of the sources, described by a matrix ``A`` (one row
per vector, one column per source). Two bases are used:

* delta basis: ``dW_1 .. dW_k, W_B, dW_M`` with ``dW_x = W_x - W_B``. Regressing
  ``dW_M`` on the ``dW_i`` is the task-vector fit; adding ``W_B`` as a regressor
  allows the weights of the full models not to sum to 1 (SLERP, unnormalised linear).
* weight basis: ``W_1, W_2 - W_1 .. W_k - W_1, W_M - W_1``. Regressing the last on
  the others is the fit ``W_M ~ sum_i w_i W_i`` written so that the regressors are
  not nearly parallel; ``w_1 = 1 + c_0 - sum_j c_j`` and ``w_j = c_j``.

Only the Gram matrix of a basis (float64, summed over elements) is kept per tensor,
so any group of tensors is fitted by adding matrices.

Noise: every source carries independent per-element noise of known energy ``q_s``
(quantization steps, float rounding). The noise part of a Gram matrix is then
``A diag(q) A^T``. It is subtracted before solving, which removes the bias towards
zero that noisy regressors cause; the residual of the solution is compared with the
noise energy it must contain, ``sum_s rho_s^2 q_s`` (``rho`` = residual expressed in
sources).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from deltaftscan.delta.merge_constants import COND_MAX, NOISE_FACTOR, RESIDUAL_FLOOR, UNIDENTIFIABLE_LOADING


def delta_basis(k: int) -> np.ndarray:
    """Rows ``dW_1 .. dW_k, W_B, dW_M`` over sources ``[B, P_1 .. P_k, M]``."""
    a = np.zeros((k + 2, k + 2))
    for i in range(k):
        a[i, 1 + i] = 1.0
        a[i, 0] = -1.0
    a[k, 0] = 1.0
    a[k + 1, k + 1] = 1.0
    a[k + 1, 0] = -1.0
    return a


def weight_basis(k: int) -> np.ndarray:
    """Rows ``W_1, W_2 - W_1 .. W_k - W_1, W_M - W_1``."""
    a = np.zeros((k + 1, k + 2))
    a[0, 1] = 1.0
    for j in range(1, k):
        a[j, 1 + j] = 1.0
        a[j, 1] = -1.0
    a[k, k + 1] = 1.0
    a[k, 1] = -1.0
    return a


def gram(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Symmetric matrix of inner products of float64 arrays of one shape."""
    m = len(vectors)
    flat = [v.reshape(-1) for v in vectors]
    g = np.zeros((m, m))
    for i in range(m):
        for j in range(i, m):
            g[i, j] = g[j, i] = float(np.dot(flat[i], flat[j]))
    return g


def at_noise(rss: float, noise: float, yy: float) -> bool:
    """Residual energy is no larger than what the noise model predicts."""
    return rss <= NOISE_FACTOR * noise + RESIDUAL_FLOOR * yy


@dataclass
class Fit:
    regs: list[int]  # basis rows used as regressors
    target: int  # basis row fitted
    coef: np.ndarray  # one per regressor; 0 where the regressor carries no signal
    cov: np.ndarray  # covariance of ``coef``
    active: np.ndarray  # regressor has energy above its own noise
    identifiable: np.ndarray  # coefficient is determined by the data
    cond: float  # condition number of the regressors' correlation matrix
    rss: float  # residual energy (raw, noise included)
    noise: float  # noise energy the residual must contain
    yy: float  # target energy
    n: int  # elements

    @property
    def stderr(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    @property
    def excess(self) -> float:
        return max(self.rss - self.noise, 0.0)

    @property
    def is_at_noise(self) -> bool:
        return at_noise(self.rss, self.noise, self.yy)

    @property
    def r2(self) -> float:
        return 1.0 - self.rss / self.yy if self.yy > 0 else 1.0

    @property
    def unexplained_fraction(self) -> float:
        """Residual energy above noise, as a fraction of the target energy."""
        return self.excess / self.yy if self.yy > 0 else 0.0

    def vector(self, m: int) -> np.ndarray:
        """The residual as a combination of basis rows."""
        v = np.zeros(m)
        v[self.target] = 1.0
        v[self.regs] = -self.coef
        return v

    def residual_on(self, g: np.ndarray, a: np.ndarray, q: np.ndarray) -> tuple[float, float]:
        """(residual energy, predicted noise energy) of this solution on another
        Gram matrix of the same basis, e.g. one tensor under the global fit."""
        v = self.vector(g.shape[0])
        rho = v @ a
        return max(float(v @ g @ v), 0.0), float(np.sum(rho * rho * q))


def solve(g: np.ndarray, a: np.ndarray, q: np.ndarray, n: int, regs: Sequence[int], target: int) -> Fit:
    """Noise-corrected least squares of basis row ``target`` on rows ``regs``."""
    regs = list(regs)
    p = len(regs)
    noise_g = (a * q) @ a.T
    gc = g - noise_g
    raw_diag = np.array([g[r, r] for r in regs])
    noise_diag = np.array([noise_g[r, r] for r in regs])
    signal = raw_diag - noise_diag
    # a regressor is usable when its energy clears its own noise by the usual margin
    active = (raw_diag > 0) & (signal > (NOISE_FACTOR - 1.0) * noise_diag)
    coef = np.zeros(p)
    cov = np.zeros((p, p))
    identifiable = np.zeros(p, dtype=bool)
    cond = 1.0
    idx = [i for i in range(p) if active[i]]
    c_inv = np.zeros((0, 0))
    scale = np.ones(0)
    if idx:
        rows = [regs[i] for i in idx]
        sub = gc[np.ix_(rows, rows)]
        scale = np.sqrt(np.diag(sub))
        corr = sub / np.outer(scale, scale)
        w, v = np.linalg.eigh((corr + corr.T) / 2.0)
        w_max = float(w[-1])
        keep = w > w_max / COND_MAX
        cond = w_max / max(float(w[0]), w_max * 1e-300) if w[0] > 0 else float("inf")
        vk = v[:, keep]
        c_inv = (vk / w[keep]) @ vk.T
        rhs = gc[rows, target] / scale
        coef_sub = (c_inv @ rhs) / scale
        dropped = v[:, ~keep]
        loading = np.sum(dropped * dropped, axis=1) if dropped.size else np.zeros(len(idx))
        for j, i in enumerate(idx):
            coef[i] = coef_sub[j]
            identifiable[i] = loading[j] < UNIDENTIFIABLE_LOADING
    fit = Fit(regs, target, coef, cov, active, identifiable, cond, 0.0, 0.0, float(g[target, target]), int(n))
    fit.rss, fit.noise = fit.residual_on(g, a, q)
    if idx:
        sigma2 = max(fit.rss, fit.noise) / max(n - len(idx), 1)
        cov_sub = sigma2 * c_inv / np.outer(scale, scale)
        for j, i in enumerate(idx):
            for j2, i2 in enumerate(idx):
                cov[i, i2] = cov_sub[j, j2]
    return fit


def weights_from_fit(fit: Fit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-model weights ``w_1 .. w_k`` of a weight-basis fit: (values, covariance,
    identifiable)."""
    k = len(fit.regs)
    t = np.eye(k)
    t[0, 1:] = -1.0
    w = t @ fit.coef
    w[0] += 1.0
    ident = fit.identifiable.copy()
    ident[0] = bool(np.all(fit.identifiable))
    return w, t @ fit.cov @ t.T, ident
