"""Every tunable number of the delta stage, in one place.

These are first values chosen on toy models and on random matrices (the reasoning is
beside each constant). Broader calibration is planned. Keep tuning constants in this module.
"""

from __future__ import annotations

# ------------------------------------------------------------------ streaming / SVD

#: Largest number of elements of one tensor held as one float32 array (64 MB). Larger
#: tensors (the embedding) are processed in row chunks of at most this many elements.
CHUNK_ELEMENTS = 1 << 24

#: Most singular triplets cached per tensor for the detectors. A LoRA of rank 64 is the
#: largest rank covered by the current detector cache; components beyond this stay in the (unattributed) tail.
HEAD_RANK = 64

#: Extra block columns used by the subspace iteration beyond the wanted vectors.
SUBSPACE_OVERSAMPLE = 8
#: Iteration cap of the subspace iteration. Separated directions converge in a handful
#: of steps (a component 1.3x above the bulk gains a factor 1.7 per step); a
#: continuous spectrum without a gap never converges and is cut off here.
SUBSPACE_MAX_ITER = 24
#: Rayleigh-Ritz step and convergence test every this many iterations.
SUBSPACE_CHECK_EVERY = 4
#: Convergence test of an eigenpair: ``|G q - theta q| <= tol * theta_max``.
SUBSPACE_TOL = 1e-9

#: Singular values come from the eigenvalues of a float64 Gram matrix, so a value below
#: about sqrt(machine epsilon * n) of the largest one is numerical dust. Chosen an order
#: of magnitude above the worst error seen (6e-7 for n = 2048); the rank of an exact
#: (noise-free) delta is counted above this relative floor.
GRAM_REL_FLOOR = 1e-5

#: The cached singular vectors are float32, so a component subtracted through them
#: leaves about 1e-8 of its energy behind. Residual energy up to this share of a
#: tensor's delta energy is treated as dust (a residual singular value above the
#: detection threshold still counts, whatever its energy).
FACTOR_DUST = 1e-7

# ---------------------------------------------------------------------- noise floor

#: A float32 tensor produced by float32 arithmetic (W + B @ A, a projection, ...) is
#: off from the exact result by a few units in the last place, not by one rounding.
#: The float32 side of a pair is therefore given a rounding step of this many ulps.
FLOAT32_ARITH_ULPS = 4.0

#: The rounding of a float base in a coarser float dtype than the derivative counts as
#: noise only when the derivative, re-rounded to the base dtype, reproduces at least
#: this share of the base's stored values (then both are roundings of one source).
#: Otherwise the derivative was computed from the stored base and that term is absent.
#: Any value well between 0 and 1 works: the share is close to 1 or close to 0.
REROUND_SHARE_MIN = 0.5

#: Safety factor on the noise edge ``sqrt(max row variance) + sqrt(max column
#: variance)`` (the top singular value of a pure-noise matrix). Random Gaussian, uniform
#: and Q8_0-noise matrices from 32 x 64 to 2048 x 2048 stayed below 1.03 x the edge;
#: 1.15 leaves room for small matrices, where the fluctuation is largest.
EDGE_SAFETY = 1.15

#: A residual counts as "at the noise floor" when its norm is at most this multiple of
#: the predicted rounding-noise norm (and no singular value is above the edge).
#: Measured / predicted was 0.97 to 1.01 for Q8_0 and 16-bit float rounding; small toy
#: tensors (32 x 64) scatter by a few percent, hence 1.25.
RESIDUAL_RATIO_MAX = 1.25

#: After a closed-form component is subtracted from a tensor, residual singular values
#: up to this multiple of the tensor's threshold still count as rounding, provided the
#: residual energy is within the floor (see ``TensorState.at_floor``). Measured after
#: subtracting a projection: up to 1.9 thresholds on a BF16 projection fixture, up
#: to 2.4 on a public abliterated model (bf16 values), in 39 to 52 of 56 matrices,
#: 6e-5 of the delta energy. Cost: a second, unrelated component in a tensor that
#: also carries a fitted one is only seen above this multiple.
ROUNDING_COUPLED_EDGE = 3.0

#: Small tensors scatter more: the energy of N uniform rounding errors has a relative
#: standard deviation of sqrt(4/5) / sqrt(N) (22 % for a 16-element norm vector). The
#: floor is widened by this many of those standard deviations.
FLOOR_SIGMAS = 4.0

#: Share of re-encoded blocks that must match bit for bit to call a tensor "exactly
#: reproduced". Q8_0 and the float casts are deterministic, so this is 1: every block.
#: It was 0.9999 during initial calibration: on the 9.7 million blocks of
#: the 151,936 x 2,048 embedding that tolerance is 972 blocks, i.e. 15 whole rows, and
#: three embedding rows moved by half their norm (192 blocks) still passed as "exactly
#: reproduced", which hid them from the residual (the row flag was raised).
EXACT_SHARE_MIN = 1.0

# ------------------------------------------------------------------- embedding rows

#: A row is listed as a row outlier when its delta norm, in units of its
#: own predicted noise norm, is this many robust standard deviations (1.4826 * MAD)
#: above the median row. The largest of 150k half-normal values (the row profile an
#: abliteration leaves) reaches about 6.5, so 10 keeps that case clean.
ROW_Z_MIN = 10.0
#: ... and the row moved by at least this multiple of its own predicted noise norm.
ROW_NOISE_RATIO_MIN = 3.0
#: Rows written to the report (the count of all outliers is always given).
MAX_ROWS_LISTED = 64

# ----------------------------------------------------------------------------- LoRA

#: A LoRA needs at least two touched tensors (one low-rank tensor is an edit or noise).
LORA_MIN_TENSORS = 2
#: Rank above the edge may be at most this share of min(m, n) to count as low rank.
LORA_MAX_RANK_FRACTION = 0.5
#: Share of touched tensors that must have the modal rank of their role for a full fit
#: (adapters may use one rank per module type, so consistency is judged per role).
LORA_CONSISTENT_YES = 0.8

# --------------------------------------------------------------------- abliteration

#: Top eigenvectors of the pooled output covariance tried as the shared direction.
ABL_CANDIDATES = 4
#: Share of the energy written along the direction that the closed form
#: ``-alpha r r^T W`` must explain (energy-weighted over matrices) for a full fit.
#: A LoRA's write along r is unrelated to ``r^T W`` and scores about 1 / n.
ABL_FORM_YES = 0.9
ABL_FORM_PARTIAL = 0.5
#: Matrices in which the direction must be detectable, and their share of all
#: residual-writing matrices (without the embedding) for a full fit.
ABL_MIN_MATRICES = 2
ABL_MIN_COVERAGE = 0.5
#: If more pooled directions than this are above the edge and every candidate tried
#: fits the closed form, the delta is a rescaling of the weights (dW = c W satisfies
#: the form for every direction), not a projection: no abliteration fit.
ABL_MAX_DIRECTIONS = 8
#: Per-matrix form (directions that differ between matrices): most directions fitted
#: in one matrix. Published projection tools use one direction, a few use two or
#: three.
ABL_MATRIX_MAX_K = 4
#: ... and those directions must hold at least this share of the matrix's residual
#: energy above the predicted rounding noise. One projected direction held 99.9 % in
#: the public model this form was built on; the top 4 of a dense change hold a few
#: percent, the top 4 of a rank-16 LoRA a quarter.
ABL_MATRIX_HEAD_SHARE = 0.5
#: Eigenvalues of the pooled covariance written to the report.
ABL_SPECTRUM_REPORTED = 8

# ------------------------------------------------------------------- localised edit

#: The top singular value must carry this share of the above-edge energy of the tensor.
EDIT_RANK1_DOMINANCE = 0.9
#: ... or the top singular value is this many times the second one. In white noise
#: and in dense deltas neighbouring singular values differ by a few percent; the one
#: real case seen so far (one changed neuron under a dense change) had a ratio of 37.
EDIT_GAP = 4.0
#: At most this share of the layers of one role (and at least one) may be edited for
#: the change to count as localised; ROME / MEMIT touch one to a handful of layers.
EDIT_MAX_LAYER_FRACTION = 0.25
#: The edited tensor's top singular value (relative to the norm of its base tensor)
#: must exceed the median of the other layers of the same role by this factor. Other
#: layers at the floor sit at about 0.8 noise edges, so an edit must reach about 2.5
#: edges; weaker rank-1 residue is still reported, as unexplained residual.
EDIT_OUTLIER_FACTOR = 3.0

# ---------------------------------------------------------------------------- dense

#: Share of layers / of linear roles that must carry above-floor residual.
DENSE_MIN_LAYER_SHARE = 0.5
DENSE_MIN_ROLE_SHARE = 0.5
#: Energy-weighted mean of (entropy effective rank / min(m, n)) over those tensors.
#: White noise gives about 0.75; a rank-16 component in a 2048-wide matrix 0.008.
DENSE_MIN_ERANK_RATIO = 0.25

# ---------------------------------------------------------------------------- stack

MAX_STACK_STEPS = 8
#: The rounding step is listed in the stack when it carries at least this share of
#: the delta energy (or when it is the only step).
ROUNDING_STEP_MIN_FRACTION = 1e-6
#: Unexplained energy below this share of the total is not flagged (numerical dust
#: of the factor arithmetic, which works with float32 singular vectors).
UNEXPLAINED_MIN_FRACTION = 1e-9

# --------------------------------------------------------------------------- report

#: Significant digits kept by ``rounded()`` views (the hashed, comparable output).
ROUND_SIG_DIGITS = 6
#: Singular values per tensor written to the report.
TOP_SV_REPORTED = 8
