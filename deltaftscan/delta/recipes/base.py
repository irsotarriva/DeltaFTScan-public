"""Shared types of the recipe detectors: ``RecipeFit`` and the residual model.

The detectors never see full tensors. After the fingerprint pass each tensor is held
as a ``TensorState``:

    residual  =  U @ core @ V^T   +   tail

``U`` / ``V`` are the cached top singular vectors of the delta (the "head", at most
``HEAD_RANK`` columns), ``core`` starts as the diagonal of their singular values, and
the tail is everything below, known only through its singular values and its energy.
A recipe subtracts its explained component by changing ``core`` (a k x k matrix), so
"fit, subtract, refit" costs no further pass over the files. The one thing that needs
the files again is the abliteration fit, which reads ``W_base^T r`` from the base
(``ResidualModel.project_base``): the second streaming pass.

Consequence, stated once: a recipe can only be credited with energy that lies in the
cached head. Components below the noise edge of a tensor are never attributed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from deltaftscan.delta import linalg
from deltaftscan.delta.fingerprint import TensorFingerprint, effective_rank
from deltaftscan.delta.stream import iter_rows
from deltaftscan.delta.thresholds import (
    EDGE_SAFETY,
    FACTOR_DUST,
    FLOOR_SIGMAS,
    GRAM_REL_FLOOR,
    RESIDUAL_RATIO_MAX,
    ROUNDING_COUPLED_EDGE,
)
from deltaftscan.io.source import RESIDUAL_WRITERS, Role, TensorSource

#: roles of the linear maps inside a block
LINEAR_ROLES = (
    Role.ATTN_Q,
    Role.ATTN_K,
    Role.ATTN_V,
    Role.ATTN_O,
    Role.MLP_GATE,
    Role.MLP_UP,
    Role.MLP_DOWN,
)


@dataclass
class RecipeFit:
    """Result of one detector on the current residual."""

    name: str
    #: "yes", "partial" or "no"
    fit: str
    parameters: dict[str, Any] = field(default_factory=dict)
    #: energy (squared Frobenius norm) this recipe explains, per tensor
    explained_energy: dict[str, float] = field(default_factory=dict)
    #: what the recipe leaves unexplained, or why it does not fit
    residual: str = ""
    #: limits of this fit (what it cannot tell)
    notes: list[str] = field(default_factory=list)
    #: detector-private data for ``subtract`` (not serialised)
    ops: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def total_explained(self) -> float:
        return float(sum(self.explained_energy.values()))

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "fit": self.fit,
            "parameters": self.parameters,
            "explained_energy": dict(self.explained_energy),
            "residual": self.residual,
            "notes": list(self.notes),
        }


def no_fit(name: str, why: str) -> RecipeFit:
    return RecipeFit(name, "no", residual=why)


class TensorState:
    """Residual of one tensor: a small core in the cached singular bases plus a tail."""

    def __init__(self, fp: TensorFingerprint):
        self.fp = fp
        self.name = fp.name
        head = np.zeros(0) if fp.head_sv is None else np.asarray(fp.head_sv, dtype=np.float64)
        self.core = np.diag(head)
        sv = np.zeros(0) if fp.singular_values is None else fp.singular_values
        total = float((sv * sv).sum()) if fp.is_matrix else fp.delta_energy
        self.tail_sv = sv[head.size :]
        self.tail_energy = max(total - float((head * head).sum()), 0.0)
        self.threshold = fp.sv_threshold
        self.initial_energy = self.energy
        #: set by the dense recipe: the above-floor residual is claimed as dense
        self.dense_claimed = False
        #: a closed-form component has been subtracted from this tensor
        self.fitted = False
        self._svd: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    # ------------------------------------------------------------------- views

    @property
    def is_matrix(self) -> bool:
        return self.fp.is_matrix

    @property
    def min_dim(self) -> int:
        return min(self.fp.shape[0], int(np.prod(self.fp.shape[1:]))) if self.is_matrix else 1

    @property
    def left(self) -> np.ndarray:
        return self.fp.left if self.fp.left is not None else np.zeros((0, 0), dtype=np.float32)

    @property
    def right(self) -> np.ndarray:
        return self.fp.right if self.fp.right is not None else np.zeros((0, 0), dtype=np.float32)

    @property
    def energy(self) -> float:
        return float((self.core * self.core).sum()) + self.tail_energy

    @property
    def noise_energy(self) -> float:
        return self.fp.noise.energy

    @property
    def floor_energy(self) -> float:
        """Residual energy still attributable to rounding plus numerical dust."""
        dust = self.fp.numeric_energy + FACTOR_DUST * self.initial_energy
        scatter = FLOOR_SIGMAS * math.sqrt(0.8 / max(self.fp.noise.elements, 1))
        return (RESIDUAL_RATIO_MAX**2 + scatter) * self.noise_energy + dust

    @property
    def exact_reproduced(self) -> bool:
        """The stored blocks of one side are reproduced bit for bit from the other."""
        return self.fp.exact is not None and self.fp.exact.passed

    def head_svd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._svd is None:
            if self.core.size == 0:
                self._svd = (np.zeros((0, 0)), np.zeros(0), np.zeros((0, 0)))
            else:
                self._svd = np.linalg.svd(self.core)
        return self._svd

    def head_values(self) -> np.ndarray:
        return self.head_svd()[1]

    def spectrum(self) -> np.ndarray:
        """Singular values of the residual, descending (head exact, tail as cached)."""
        return np.sort(np.concatenate([self.head_values(), self.tail_sv]))[::-1]

    def rank_above(self) -> int:
        """Residual singular values above the tensor's detection threshold."""
        return int((self.head_values() > self.threshold).sum() + (self.tail_sv > self.threshold).sum())

    def top_value(self) -> float:
        head = self.head_values()
        best = float(head[0]) if head.size else 0.0
        return max(best, float(self.tail_sv[0]) if self.tail_sv.size else 0.0)

    def energy_without_top(self, k: int) -> float:
        head = self.head_values()
        return max(self.energy - float((head[:k] ** 2).sum()), 0.0)

    def at_floor(self) -> bool:
        """Nothing left beyond rounding noise.

        The rounding of a tensor from which a component was fitted is not independent
        of that component: where the change of an element is smaller than half its
        rounding step, the stored value does not move and the "error" is the change
        itself. What is left after the fit then carries a faint, structured copy of
        the component: singular values up to about twice the noise edge on real
        matrices, at a total energy below the predicted noise. In such a tensor the
        residual counts as rounding up to ``ROUNDING_COUPLED_EDGE`` thresholds.
        """
        if self.energy <= 0 or self.exact_reproduced:
            return True
        if self.energy > self.floor_energy:
            return False
        if self.rank_above() == 0:
            return True
        return self.fitted and self.top_value() <= ROUNDING_COUPLED_EDGE * self.threshold

    def noise_ratio(self) -> float:
        """Residual norm / predicted rounding-noise norm."""
        if self.noise_energy > 0:
            return float(np.sqrt(self.energy / self.noise_energy))
        return 0.0 if self.energy <= 0 else float("inf")

    def effective_rank_ratio(self) -> float:
        return effective_rank(self.spectrum()) / self.min_dim if self.is_matrix else 1.0

    # --------------------------------------------------------------- mutations

    def subtract_top(self, k: int) -> float:
        """Remove the top ``k`` singular components of the head. Returns their energy."""
        p, s, qt = self.head_svd()
        k = min(k, s.size)
        if k <= 0:
            return 0.0
        removed = float((s[:k] ** 2).sum())
        self.core = (p[:, k:] * s[k:]) @ qt[k:]
        self._svd = None
        self.fitted = True
        return removed

    def add_to_core(self, update: np.ndarray, off_span_energy: float = 0.0) -> None:
        """Add ``update`` to the core; ``off_span_energy`` is the energy of the part of
        the subtracted component that lies outside the cached bases (it stays in the
        residual, with the tail)."""
        self.core = self.core + update
        self.tail_energy += max(off_span_energy, 0.0)
        self._svd = None
        self.fitted = True


class WriterPool:
    """Running sum of the output covariance tails of the residual-writing matrices.

    ``analyze_delta`` feeds every fingerprint through ``add`` right after it is made,
    which also drops the d x d matrix from the fingerprint: only the sum is kept.
    """

    def __init__(self) -> None:
        self.d_model: int | None = None
        self.tail: np.ndarray | None = None
        self.writers: list[str] = []

    @staticmethod
    def residual_dim(fp: TensorFingerprint) -> int:
        return fp.shape[-1] if fp.role == Role.EMBED else fp.shape[0]

    def add(self, fp: TensorFingerprint) -> None:
        tail, fp.writer_gram_tail = fp.writer_gram_tail, None
        if fp.status != "ok" or fp.role not in RESIDUAL_WRITERS or len(fp.shape) != 2:
            return
        d = self.residual_dim(fp)
        if self.d_model is None:
            self.d_model = d
            self.tail = np.zeros((d, d), dtype=np.float64)
        if d != self.d_model:
            return
        if tail is not None:
            self.tail += tail
        elif fp.delta_energy > 0:
            return  # spectrum taken from the other side (chunked): cannot be pooled
        self.writers.append(fp.name)


class ResidualModel:
    """All tensor states plus what the pooled (cross-tensor) detectors need."""

    def __init__(
        self,
        fingerprints: list[TensorFingerprint],
        base: TensorSource | None = None,
        pool: WriterPool | None = None,
    ):
        self.base = base
        self.states: dict[str, TensorState] = {
            fp.name: TensorState(fp) for fp in fingerprints if fp.status == "ok"
        }
        self.total_energy = float(sum(s.initial_energy for s in self.states.values()))
        if pool is None:
            pool = WriterPool()
            for fp in fingerprints:
                pool.add(fp)
        self._pool_tail = pool.tail
        self.writers = list(pool.writers)
        self.d_model = pool.d_model
        self.pool_scale = 0.0
        if self.writers:
            self.pool_scale = float(linalg.eigenvalues_desc(self.pooled())[0])

    # -- pooled output covariance of the residual-writing matrices -------------

    def residual_side(self, state: TensorState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(X, Y, C)`` with residual = ``X @ C @ Y^T`` and ``X`` on the residual-stream
        side (left singular vectors, or right ones for the embedding)."""
        if state.fp.role == Role.EMBED:
            return state.right, state.left, state.core.T
        return state.left, state.right, state.core

    def pooled(self) -> np.ndarray:
        """Sum over residual-writing tensors of the residual's output covariance."""
        assert self._pool_tail is not None
        m = self._pool_tail.copy()
        for name in self.writers:
            x, _, c = self.residual_side(self.states[name])
            if c.size:
                x64 = x.astype(np.float64)
                m += x64 @ (c @ c.T) @ x64.T
        return m

    def pooled_threshold(self) -> float:
        """Eigenvalue of the pooled covariance above which a direction is signal: the
        squared noise edge of the concatenated noise matrices (with the safety factor),
        or the numerical floor."""
        res_sum = 0.0
        other_max = 0.0
        for name in self.writers:
            fp = self.states[name].fp
            res, other = fp.noise.row_var_max, fp.noise.col_var_max
            if fp.role == Role.EMBED:
                res, other = other, res
            res_sum += res
            other_max = max(other_max, other)
        edge = np.sqrt(res_sum) + np.sqrt(other_max)
        return max(float(EDGE_SAFETY * edge) ** 2, GRAM_REL_FLOOR**2 * self.pool_scale)

    def project_base(self, directions: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
        """``W_base^T @ directions`` for each named residual-writing matrix (for the
        embedding ``E_base @ directions``): what each matrix writes along the
        directions. Streams the base once, one tensor (or chunk) at a time."""
        if self.base is None:
            raise ValueError("the base source is needed for this fit")
        r32 = np.ascontiguousarray(directions, dtype=np.float32)
        out: dict[str, np.ndarray] = {}
        for name in names:
            if self.states[name].fp.role == Role.EMBED:
                parts = [rows.values @ r32 for rows in iter_rows(self.base, name)]
                out[name] = np.concatenate(parts, axis=0).astype(np.float64)
            else:
                total = None
                for rows in iter_rows(self.base, name):
                    part = rows.values.T @ r32[rows.start : rows.stop]
                    total = part if total is None else total + part
                out[name] = total.astype(np.float64)
        return out

    def base_products(self, vectors: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """For each named matrix ``W`` of the base and its pair ``(U, V)`` (columns in
        the row space and in the column space of the stored matrix), return
        ``(W^T U, W V)``. Streams the base once, one tensor (or chunk) at a time."""
        if self.base is None:
            raise ValueError("the base source is needed for this fit")
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, (u, v) in vectors.items():
            u32 = np.ascontiguousarray(u, dtype=np.float32)
            v32 = np.ascontiguousarray(v, dtype=np.float32)
            wtu = np.zeros((v32.shape[0], u32.shape[1]), dtype=np.float64)
            parts = []
            for rows in iter_rows(self.base, name):
                wtu += rows.values.T @ u32[rows.start : rows.stop]
                parts.append(rows.values @ v32)
            out[name] = (wtu, np.concatenate(parts, axis=0).astype(np.float64))
        return out

    # -- conveniences ----------------------------------------------------------

    def matrices(self) -> list[TensorState]:
        return [s for s in self.states.values() if s.is_matrix]

    def above_floor(self) -> list[TensorState]:
        return [s for s in self.states.values() if not s.at_floor()]

    def residual_energy(self) -> float:
        return float(sum(s.energy for s in self.states.values()))
