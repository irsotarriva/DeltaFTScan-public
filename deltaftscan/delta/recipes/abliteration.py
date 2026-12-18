"""Abliteration: one output direction projected out of every matrix that writes to the
residual stream.

    W' = (I - alpha r r^T) W        =>        dW = -alpha r (r^T W)

Search. The output covariance ``dW dW^T`` (d_model x d_model) is summed over the
residual-writing matrices (``attn_o``, ``mlp_down``; the embedding's rows live in the
residual stream, so it enters with ``dW^T dW``). A shared direction adds up coherently
there, per-tensor directions do not. The top eigenvectors above the pooled noise edge
are the candidates for ``r`` (at most ``ABL_CANDIDATES``); the number of eigenvalues
above the edge and the leading eigenvalues are reported, which is the k > 1 extension:
only one direction is fitted and subtracted per stack step.

Fit, per matrix. With ``a = dW^T r`` (what the delta writes along r) and
``b = W_base^T r`` (read from the base, one streaming pass), least squares gives

    alpha = -(a . b) / |b|^2,   explained energy = (a . b)^2 / |b|^2,
    explained fraction of the energy along r = cos^2(a, b).

A LoRA or an edit that happens to write along r has an ``a`` unrelated to ``b`` and
scores about 1 / n. The candidate with the largest explained energy is kept. The fit
is "yes" when the energy-weighted explained fraction is at least ``ABL_FORM_YES`` and
the direction is detectable in at least half of the matrices; "partial" down to
``ABL_FORM_PARTIAL`` (real tools vary the strength per layer, skip layers or use
several directions).

Everything is evaluated in the cached singular bases of each tensor, so a matrix in
which the direction is below the noise edge contributes nothing and is listed as not
detectable.

Per-matrix form (``form: "per_matrix_directions"``). Tools in use do not all project
one direction out of every matrix: the direction may differ from layer to layer, the
strength may vary (values above 1 occur: the component along the direction is
reversed, not removed), several directions may be removed, and some tools project on
the input side of the attention output matrix. When the shared direction does not fit
"yes", each residual-writing matrix is therefore fitted on its own with a projection
of rank k (k at most ``ABL_MATRIX_MAX_K``), on either side:

    output side   dW = -U A (U^T W)        U: k orthonormal directions in the output space
    input side    dW = -(W V) A V^T        V: k orthonormal directions in the input space

``U`` (``V``) are the top left (right) singular vectors of the matrix's residual, ``A``
(k x k) is fitted by least squares against ``W_base^T U`` (``W_base V``), and the
explained fraction is the share of the energy of those k components that the form
reproduces. A low-rank change unrelated to the base weights (a LoRA, an edit) scores
about k / n. Per matrix the side and the k that explain the most energy at a fraction
of at least ``ABL_FORM_YES`` are kept (a matrix whose top components hold less than
``ABL_MATRIX_HEAD_SHARE`` of its energy above the rounding noise is not tried). Reported: k and side per matrix, the strengths
(eigenvalues of the symmetric part of ``A``), and how alike the directions of
neighbouring layers are (1: the same direction, 0: orthogonal). For the embedding the
"input side" of the stored matrix is the residual stream. The same thresholds decide
"yes" / "partial" as for the shared direction. Limit: when another low-rank change
sits in the same matrix (a LoRA on ``attn_o``), the singular vectors mix the two and
this form does not separate them; the shared-direction form does, because it pools
over matrices.
"""

from __future__ import annotations

import numpy as np

from deltaftscan.delta import linalg
from deltaftscan.delta.recipes.base import RecipeFit, ResidualModel, no_fit
from deltaftscan.delta.thresholds import (
    ABL_CANDIDATES,
    ABL_FORM_PARTIAL,
    ABL_FORM_YES,
    ABL_MATRIX_HEAD_SHARE,
    ABL_MATRIX_MAX_K,
    ABL_MAX_DIRECTIONS,
    ABL_MIN_COVERAGE,
    ABL_MIN_MATRICES,
    ABL_SPECTRUM_REPORTED,
    GRAM_REL_FLOOR,
)
from deltaftscan.io.source import Role

NAME = "abliteration"
FORM_SHARED = "shared_direction"
FORM_PER_MATRIX = "per_matrix_directions"
_RANK = {"yes": 2, "partial": 1, "no": 0}


def _evaluate(model: ResidualModel, r: np.ndarray, b_all: dict[str, np.ndarray], column: int) -> dict:
    """Fit ``-alpha r b^T`` in every writer for one candidate direction."""
    per: dict[str, dict] = {}
    for name in model.writers:
        state = model.states[name]
        x, y, c = model.residual_side(state)
        if c.size == 0:
            continue
        b = b_all[name][:, column]
        b2 = float(b @ b)
        if b2 <= 0:
            continue
        p = x.astype(np.float64).T @ r
        q = y.astype(np.float64).T @ b
        along = c.T @ p  # coefficients of a = dW^T r in the Y basis
        along2 = float(along @ along)
        if np.sqrt(along2) <= state.threshold:
            continue  # the direction is not detectable in this matrix
        num = float(along @ q)
        alpha = -num / b2
        per[name] = {
            "alpha": alpha,
            "explained": num * num / b2,
            "along": along2,
            "p": p,
            "q": q,
            "off_span": alpha * alpha * max(b2 - float(p @ p) * float(q @ q), 0.0),
        }
    return per


def _shared_subspace_direction(model: ResidualModel) -> np.ndarray | None:
    """The direction common to the output subspaces of the writers: top eigenvector of
    the sum of the projectors onto each tensor's residual head. A direction present in
    N tensors has eigenvalue N there, whatever its energy, so other components in the
    same tensors (a LoRA) do not tilt it the way they tilt the energy-weighted
    eigenvector. None unless at least two tensors share a direction."""
    assert model.d_model is not None
    total = np.zeros((model.d_model, model.d_model))
    for name in model.writers:
        state = model.states[name]
        x, _, c = model.residual_side(state)
        if c.size == 0:
            continue
        p, s, _ = np.linalg.svd(c)
        basis = x.astype(np.float64) @ p[:, s > state.threshold]
        total += basis @ basis.T
    values = linalg.eigenvalues_desc(total)
    if values.size == 0 or values[0] < 1.5:
        return None
    vector, _, _ = linalg.top_eigenvectors(total, 1)
    return vector[:, 0]


def detect(model: ResidualModel) -> RecipeFit:
    """The shared-direction fit; when it is not a full fit, the per-matrix fit, and
    the better of the two (a full fit before a partial one, then the larger
    explained energy)."""
    shared = _detect_shared(model)
    if shared.fit == "yes":
        return shared
    own = _detect_per_matrix(model, shared)
    if own is None:
        return shared
    if (_RANK[own.fit], own.total_explained) > (_RANK[shared.fit], shared.total_explained):
        return own
    return shared


def _detect_shared(model: ResidualModel) -> RecipeFit:
    matrices = [n for n in model.writers if model.states[n].fp.role != Role.EMBED]
    if len(model.writers) < ABL_MIN_MATRICES or model.d_model is None:
        return no_fit(NAME, "fewer than two residual-writing matrices to compare")
    pooled = model.pooled()
    eigenvalues = linalg.eigenvalues_desc(pooled)
    threshold = model.pooled_threshold()
    n_above = int((eigenvalues > threshold).sum())
    dust = GRAM_REL_FLOOR**2 * model.pool_scale  # below this an eigenvalue is solver noise
    spectrum = [float(v) if v > dust else 0.0 for v in eigenvalues[:ABL_SPECTRUM_REPORTED]]
    base_parameters = {
        "pooled_eigenvalues": spectrum,
        "pooled_threshold": threshold,
        "directions_above_edge": n_above,
    }
    if n_above == 0:
        fit = no_fit(NAME, "no shared output direction above the pooled noise edge")
        fit.parameters = base_parameters
        return fit

    k = min(n_above, ABL_CANDIDATES)
    vectors, _, _ = linalg.top_eigenvectors(pooled, k)
    shared = _shared_subspace_direction(model)
    if shared is not None:
        vectors = np.concatenate([vectors, shared[:, None]], axis=1)
    linalg.fix_signs(vectors)
    b_all = model.project_base(vectors, model.writers)

    best: tuple[float, int, dict] | None = None
    fitting = 0
    for j in range(vectors.shape[1]):
        per = _evaluate(model, vectors[:, j], b_all, j)
        score = sum(v["explained"] for v in per.values())
        along = sum(v["along"] for v in per.values())
        fitting += along > 0 and score >= ABL_FORM_YES * along
        # Energy the candidate would push outside the cached bases counts against it:
        # a direction tilted by other components in the same tensors explains a
        # little more energy but leaves a new rank-1 residue in every matrix.
        merit = score - sum(v["off_span"] for v in per.values())
        if best is None or merit > best[0]:
            best = (merit, j, per)
    assert best is not None
    if n_above > ABL_MAX_DIRECTIONS and fitting == vectors.shape[1]:
        fit = no_fit(
            NAME,
            f"{n_above} output directions are above the edge and each one tried fits the closed form: "
            "a rescaling of the weights, not a projection",
        )
        fit.parameters = base_parameters
        return fit
    _, j, per = best
    score = sum(v["explained"] for v in per.values())
    along_total = sum(v["along"] for v in per.values())
    form = score / along_total if along_total > 0 else 0.0
    detected = [n for n in per if n in matrices]
    coverage = len(detected) / len(matrices) if matrices else 0.0
    signal = float(eigenvalues[:n_above].sum())
    parameters = {
        **base_parameters,
        "form": FORM_SHARED,
        "candidate": "shared_subspace" if j >= k else f"pooled_eigenvector_{j}",
        "direction_dominance": float(vectors[:, j] @ pooled @ vectors[:, j] / signal) if signal > 0 else 0.0,
        "alpha": {n: v["alpha"] for n, v in per.items()},
        "explained_fraction_per_matrix": {n: v["explained"] / v["along"] for n, v in per.items()},
        "explained_fraction": form,
        "matrices_detected": len(detected),
        "matrices_total": len(matrices),
        "coverage": coverage,
        "embedding_detected": any(model.states[n].fp.role == Role.EMBED for n in per),
        "not_detectable": [n for n in model.writers if n not in per],
    }
    if per:
        alphas = np.array([v["alpha"] for v in per.values()])
        weights = np.array([v["along"] for v in per.values()])
        parameters["alpha_mean"] = float((alphas * weights).sum() / weights.sum())
        parameters["alpha_min"] = float(alphas.min())
        parameters["alpha_max"] = float(alphas.max())

    notes = [
        "weight-level evidence only: the direction is not identified as a refusal direction here",
        "alpha > 0 removes the direction, alpha < 0 amplifies it",
    ]
    if n_above > 1:
        notes.append(f"{n_above} pooled directions are above the edge; one is fitted per step")
    enough = len(detected) >= ABL_MIN_MATRICES
    if enough and form >= ABL_FORM_YES and coverage >= ABL_MIN_COVERAGE:
        fit, residual = "yes", f"{1 - form:.2%} of the energy along the direction is outside the closed form"
    elif enough and form >= ABL_FORM_PARTIAL:
        fit = "partial"
        residual = (
            f"closed form explains {form:.1%} of the energy along the direction, "
            f"detectable in {len(detected)} of {len(matrices)} matrices"
        )
    else:
        fit = "no"
        residual = (
            f"shared direction found, but the closed form explains {form:.1%} of the energy along it "
            f"({len(detected)} of {len(matrices)} matrices)"
        )
    explained = {n: float(v["explained"]) for n, v in per.items()} if fit != "no" else {}
    ops = {n: (v["alpha"], v["p"], v["q"], v["off_span"]) for n, v in per.items()} if fit != "no" else {}
    return RecipeFit(NAME, fit, parameters, explained, residual, notes, ops)


# ------------------------------------------------------------------ per-matrix form


def _fits_for(state, u_all: np.ndarray, v_all: np.ndarray, wtu: np.ndarray, wv: np.ndarray, p: np.ndarray, s: np.ndarray, q: np.ndarray) -> dict | None:
    """Best projection fit of one matrix: ``{"side", "k", "explained", "along",
    "strengths", "update", "off_span", "directions"}`` or None.

    ``p``, ``s``, ``q``: SVD of the core (residual = X p diag(s) q^T Y^T); ``u_all`` /
    ``v_all``: the K candidate left / right singular vectors of the residual in full
    length; ``wtu`` = ``W_base^T u_all``, ``wv`` = ``W_base v_all``.
    """
    x = state.left.astype(np.float64)
    y = state.right.astype(np.float64)
    kmax = u_all.shape[1]
    best: dict | None = None
    best_partial: dict | None = None
    for k in range(1, kmax + 1):
        along = float((s[:k] ** 2).sum())
        for side in ("left", "right"):
            if side == "left":
                # rows s_j q_j^T (in Y coordinates) against B = W^T U_k
                b = wtu[:, :k]
                b_in = y.T @ b  # h x k
                gram = b.T @ b
                cross = (s[:k, None] * q[:, :k].T) @ b_in  # k x k : R B
            else:
                # columns p_j s_j (in X coordinates) against B = W V_k
                b = wv[:, :k]
                b_in = x.T @ b
                gram = b.T @ b
                cross = (s[:k, None] * p[:, :k].T) @ b_in  # k x k : (dW V)^T B
            try:
                c_fit = np.linalg.solve(gram, cross.T).T  # cross @ inv(gram)
            except np.linalg.LinAlgError:
                continue
            explained = float(np.trace(cross @ c_fit.T))
            if not np.isfinite(explained) or explained <= 0:
                continue
            fraction = explained / along if along > 0 else 0.0
            off = float(np.trace(c_fit @ (gram - b_in.T @ b_in) @ c_fit.T))
            if side == "left":
                update = -(p[:, :k] @ c_fit @ b_in.T)  # core change: X-coords x Y-coords
                directions = u_all[:, :k]
            else:
                update = -(b_in @ c_fit.T @ q[:, :k].T)
                directions = v_all[:, :k]
            strengths = np.sort(np.linalg.eigvalsh(-(c_fit + c_fit.T) / 2.0))[::-1]
            item = {
                "side": side,
                "k": k,
                "explained": explained,
                "along": along,
                "fraction": fraction,
                "strengths": [float(v) for v in strengths],
                "update": update,
                "off_span": max(off, 0.0),
                "directions": directions,
            }
            merit = explained - item["off_span"]
            # a larger k (or the other side) must add energy, not just ride along
            if fraction >= ABL_FORM_YES and (best is None or merit > 1.01 * (best["explained"] - best["off_span"])):
                best = item
            if best_partial is None or fraction > best_partial["fraction"]:
                best_partial = item
    if best is not None:
        return best
    if best_partial is not None and best_partial["fraction"] >= ABL_FORM_PARTIAL:
        return best_partial
    return None


def _residual_side(role: Role, side: str) -> str:
    """Name of a fitted side in terms of the model: the residual stream is the output
    of ``attn_o`` / ``mlp_down`` and the row space ("input side") of the embedding."""
    if role == Role.EMBED:
        return "residual" if side == "right" else "vocabulary"
    return "output" if side == "left" else "input"


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared cosine of the principal angles between two sets of orthonormal
    directions (1: same subspace, 0: orthogonal). |cos| squared for single vectors."""
    m = a.T @ b
    return float((m * m).sum() / min(a.shape[1], b.shape[1]))


def _similarity(model: ResidualModel, per: dict[str, dict]) -> dict:
    """How alike the fitted directions of different matrices are."""
    by_role: dict[str, dict[int, np.ndarray]] = {}
    for name, item in per.items():
        fp = model.states[name].fp
        if fp.layer is None or item["directions"].shape[0] != model.d_model:
            continue
        by_role.setdefault(fp.role.value, {})[fp.layer] = item["directions"]
    adjacent: list[float] = []
    for layers in by_role.values():
        for layer in sorted(layers):
            if layer + 1 in layers:
                adjacent.append(_overlap(layers[layer], layers[layer + 1]))
    same_layer: list[float] = []
    roles = sorted(by_role)
    for i, first in enumerate(roles):
        for second in roles[i + 1 :]:
            for layer in sorted(set(by_role[first]) & set(by_role[second])):
                same_layer.append(_overlap(by_role[first][layer], by_role[second][layer]))
    out: dict = {"adjacent_layers": None, "same_layer_other_role": None, "common_share": None}
    if adjacent:
        out["adjacent_layers"] = {"median": float(np.median(adjacent)), "min": float(min(adjacent)), "max": float(max(adjacent)), "pairs": len(adjacent)}
    if same_layer:
        out["same_layer_other_role"] = {"median": float(np.median(same_layer)), "min": float(min(same_layer)), "pairs": len(same_layer)}
    stacked = [d for layers in by_role.values() for d in layers.values()]
    if stacked and model.d_model is not None:
        total = np.zeros((model.d_model, model.d_model))
        for d in stacked:
            total += d @ d.T
        # 1.0: every matrix has the same direction(s); 1 / N: all different
        out["common_share"] = float(linalg.eigenvalues_desc(total)[0] / len(stacked))
    return out


def _detect_per_matrix(model: ResidualModel, shared: RecipeFit) -> RecipeFit | None:
    """Fit every residual-writing matrix with its own rank-k projection. None when no
    matrix has a low-rank residual to try."""
    if model.base is None:
        return None
    matrices = [n for n in model.writers if model.states[n].fp.role != Role.EMBED]
    candidates: dict[str, tuple] = {}
    for name in model.writers:
        state = model.states[name]
        if state.core.size == 0 or state.at_floor():
            continue
        p, s, qt = state.head_svd()
        rank = int((s > state.threshold).sum())
        if rank < 1:
            continue
        k = min(rank, ABL_MATRIX_MAX_K)
        # A projection is a few strong components. A dense change or a rescaling has
        # many of similar size: its top k hold a small share of what is above the
        # rounding noise, and it is not tried. Components just above the threshold
        # beside one strong component (seen on real files) do not count against it.
        above_noise = state.energy - min(state.noise_energy, state.energy)
        if float((s[:k] ** 2).sum()) < ABL_MATRIX_HEAD_SHARE * above_noise:
            continue
        u_all = state.left.astype(np.float64) @ p[:, :k]
        v_all = state.right.astype(np.float64) @ qt[:k].T
        candidates[name] = (p, s, qt.T, u_all, v_all)
    if len(candidates) < ABL_MIN_MATRICES:
        return None
    products = model.base_products({n: (c[3], c[4]) for n, c in candidates.items()})

    per: dict[str, dict] = {}
    for name, (p, s, q, u_all, v_all) in candidates.items():
        wtu, wv = products[name]
        item = _fits_for(model.states[name], u_all, v_all, wtu, wv, p, s, q)
        if item is not None:
            per[name] = item
    detected = [n for n in per if n in matrices]
    score = sum(v["explained"] for v in per.values())
    along_total = sum(v["along"] for v in per.values())
    form = score / along_total if along_total > 0 else 0.0
    coverage = len(detected) / len(matrices) if matrices else 0.0
    enough = len(detected) >= ABL_MIN_MATRICES
    if enough and form >= ABL_FORM_YES and coverage >= ABL_MIN_COVERAGE:
        fit, residual = "yes", f"{1 - form:.2%} of the energy along the directions is outside the projection form"
    elif enough and form >= ABL_FORM_PARTIAL:
        fit = "partial"
        residual = (
            f"projection form explains {form:.1%} of the energy along the directions, "
            f"fitted in {len(detected)} of {len(matrices)} matrices"
        )
    else:
        return None

    sides: dict[str, int] = {}
    ranks: dict[str, int] = {}
    for name, item in per.items():
        label = _residual_side(model.states[name].fp.role, item["side"])
        sides[label] = sides.get(label, 0) + 1
        ranks[str(item["k"])] = ranks.get(str(item["k"]), 0) + 1
    top = np.array([v["strengths"][0] for v in per.values()])
    weights = np.array([v["along"] for v in per.values()])
    every = np.array([x for v in per.values() for x in v["strengths"]])
    parameters = {
        **{k: shared.parameters[k] for k in ("pooled_eigenvalues", "pooled_threshold", "directions_above_edge") if k in shared.parameters},
        "form": FORM_PER_MATRIX,
        "directions_per_matrix": {n: v["k"] for n, v in per.items()},
        "directions_per_matrix_counts": dict(sorted(ranks.items())),
        "side": {n: _residual_side(model.states[n].fp.role, v["side"]) for n, v in per.items()},
        "side_counts": dict(sorted(sides.items())),
        "direction_similarity": _similarity(model, per),
        "strengths": {n: v["strengths"] for n, v in per.items()},
        "alpha": {n: v["strengths"][0] for n, v in per.items()},
        "alpha_mean": float((top * weights).sum() / weights.sum()),
        "alpha_min": float(every.min()),
        "alpha_max": float(every.max()),
        "explained_fraction_per_matrix": {n: v["fraction"] for n, v in per.items()},
        "explained_fraction": form,
        "matrices_detected": len(detected),
        "matrices_total": len(matrices),
        "coverage": coverage,
        "embedding_detected": any(model.states[n].fp.role == Role.EMBED for n in per),
        "not_detectable": [n for n in model.writers if n not in per],
    }
    notes = [
        "weight-level evidence only: the directions are not identified as refusal directions here",
        "strength 1 removes a direction from what the matrix writes (or reads), a strength above 1 reverses it, a negative one amplifies it",
        "fitted per matrix: the directions may differ between matrices; their mutual similarity is reported",
    ]
    if sides.get("input"):
        notes.append(
            f"{sides['input']} matrices are fitted on their input side: the direction is removed from what the matrix reads, "
            "not from what it writes to the residual stream"
        )
    explained = {n: float(v["explained"]) for n, v in per.items()}
    ops = {n: ("core", v["update"], v["off_span"]) for n, v in per.items()}
    return RecipeFit(NAME, fit, parameters, explained, residual, notes, ops)


def subtract(model: ResidualModel, fit: RecipeFit) -> None:
    for name, op in fit.ops.items():
        state = model.states[name]
        if op[0] == "core":
            _, update, off_span = op
            state.add_to_core(update, off_span)
            continue
        alpha, p, q, off_span = op
        update = alpha * np.outer(p, q)  # in (X, Y) coordinates
        if state.fp.role == Role.EMBED:
            update = update.T
        state.add_to_core(update, off_span)
