"""Every tolerance and threshold of the merge check, in one place.

Each constant says how it was chosen. "Energy" always means a sum of squares.
"""

from __future__ import annotations

METHOD_ID = "merge-check@1"

# ------------------------------------------------------------------------ streaming

#: Tensors with more elements than this are read in row chunks (the 151936 x 2048
#: embedding of a 1.7B model is 311M elements; the largest block matrix, 2048 x 6144,
#: is 12.6M and stays whole). Chosen so one chunk of k+2 sources in float64 stays
#: under about 1 GB for k = 3.
CHUNK_ELEMENTS = 1 << 24

#: Values sampled per tensor (evenly spaced over the flattened tensor) for the layer
#: map. 4096 samples estimate a relative squared distance to about 2%.
SKETCH_SIZE = 4096

# ---------------------------------------------------------------------- noise model

#: Rounding noise of a float-stored merged model, as a standard deviation in units
#: of the last place of the stored type. One rounding is 0.29 (= 1/sqrt(12)); merge
#: tools do their arithmetic in the output type, which adds one rounding per term,
#: so 0.5 (three roundings) is used. Float-stored parents and base are taken as the
#: exact inputs of the merge and carry no noise. For quantized storage the exact
#: ``step**2 / 12`` is used for every file.
FLOAT_NOISE_ULP_SD = 0.5

#: A residual counts as "above noise" when its energy exceeds this multiple of the
#: predicted noise energy. Q8_0 rounding noise matches ``step**2/12`` to a few
#: percent on the toy files; 1.5 leaves room for correlated rounding.
NOISE_FACTOR = 1.5

#: ... plus this fraction of the merged delta energy (of the merged weight energy
#: when no base is given). Covers float arithmetic of the merge tool that the
#: per-element noise model does not see. 1e-9 in energy is 3e-5 in amplitude.
RESIDUAL_FLOOR = 1e-9

#: A tensor is fitted only when its merged delta has at least this many times the
#: energy of the storage noise of the merged file and the base (delta RMS above
#: 4 noise standard deviations: about 2 units in the last place for float storage,
#: about 1.2 quantization steps for Q8_0). Below that, rounding follows the signal
#: (a delta of 0.6 step rounds to a whole step) and coefficients come out biased;
#: the bf16 norm vectors of the toy model fitted 1.0 for a true weight of 0.6.
RESOLUTION_SNR_MIN = 16.0

# ------------------------------------------------------------------ identifiability

#: Largest condition number of the parents' correlation matrix for which separate
#: coefficients are printed. 1e4 corresponds to two parents whose deltas correlate
#: above 0.9998: their coefficients then trade off against each other.
COND_MAX = 1e4

#: A parent takes part in an unidentifiable combination when at least this share of
#: it lies in the dropped directions.
UNIDENTIFIABLE_LOADING = 0.01

# -------------------------------------------------------------------- claim results

#: Number of standard errors used for "consistent with zero" and for tolerances.
SIGMA = 3.0

#: A parent is "not found in the weights" when ``|alpha| + SIGMA * stderr`` is below
#: this. Smaller contributions are not separated from an unused parent.
PARENT_ABSENT_MAX = 0.02

#: A parent is "confirmed" when ``alpha - SIGMA * stderr`` is above this.
PARENT_PRESENT_MIN = 0.02

#: Declared and fitted proportions agree when they differ by at most this (plus
#: SIGMA standard errors). Cards usually give one or two decimals.
PROPORTION_TOL = 0.05

#: Declared and estimated density agree within this. The estimate is exact for float
#: files; 0.05 allows for the rounding of ``int(density * n)`` on small tensors and
#: for sampling error of random dropping.
DENSITY_TOL = 0.05

# ----------------------------------------------------------------- method signatures

#: |sum of coefficients - 1| below this reads as "weights sum to 1" (linear merge of
#: full weights); above, as task arithmetic with weights not summing to 1.
ALPHA_SUM_TOL = 0.01

#: Per-layer coefficients that range over more than this are reported as varying.
LAYER_VARIATION_MIN = 0.02

#: mergekit interpolates linearly instead of spherically above this cosine; tensors
#: above it carry no SLERP signature and are left out of the SLERP score.
SLERP_DOT_THRESHOLD = 0.9995

#: The SLERP score is measured norm excess over predicted norm excess (1 for SLERP,
#: 0 for linear interpolation). Accepted range for "SLERP".
SLERP_SCORE_MIN = 0.8
SLERP_SCORE_MAX = 1.2

#: Element-wise statistics are computed on tensors with at least this many elements
#: (ratio histograms need a few hundred elements per pattern).
MIN_ELEMENTWISE_N = 1024

#: Element patterns (exact zeros, exact single-parent multiples) are only counted
#: when the per-element tolerance is below this fraction of the delta's RMS;
#: otherwise the storage is too coarse and only noise-robust statistics are used.
EXACT_RESOLUTION_MAX = 1e-3

#: Tolerance for "equal" element patterns, in units of the last place of the
#: coarsest stored type involved.
EXACT_ULPS = 8.0

#: Ratio histogram: range and bin width for the mode of ``dW_M / dW_i``.
RATIO_RANGE = 64.0
RATIO_BIN = 0.01

#: A ratio mode must hold at least this share of the elements used.
MODE_MIN_FRACTION = 0.02

#: Subset patterns are enumerated for at most this many parents (2^k subsets).
MAX_SUBSET_PARENTS = 4

#: Exact zeros needed in a tensor before trim thresholds are read from them.
MIN_ZERO_ELEMENTS = 32

#: Share of exactly unchanged elements above which dropping is considered present.
ZERO_FRACTION_MIN = 1e-3

#: "Box fill": zeros found / zeros predicted by per-parent magnitude thresholds.
#: Magnitude trimming (TIES) gives 1; random dropping (DARE) gives prod(1-density).
BOX_FILL_TIES = 0.98

#: Among elements equal to a sum over several parents, share with mixed signs above
#: which the sum is read as plain (DARE-linear) rather than sign-elected.
MIXED_SIGN_MIN = 0.05

#: Share of elements a pattern family must reproduce to name the method.
SUBSET_EXPLAINED_MIN = 0.9

#: Energy share in non-reproduced elements above which a residual is reported for a
#: masked merge.
ELEMENT_UNEXPLAINED_MAX = 0.02

#: Magnitude bins for the slope curve ``<dW_M, dW_i> / <dW_i, dW_i>`` by rank of
#: ``|dW_i|``. 50 bins resolve a density to 0.02.
SLOPE_BINS = 50

#: A step in the slope curve reads as trimming when the low level is below this
#: fraction of the high level.
SLOPE_STEP_RATIO = 0.2

#: Correlation between squared residual and squared parent deltas above which the
#: residual is read as produced by masking the parents (noise-robust DARE hint).
RESIDUAL_SCALING_CORR_MIN = 0.2

# ----------------------------------------------------------------------- layer map

#: Sketch distance within this multiple of the predicted noise is "near-exact".
LAYER_NOISE_FACTOR = 2.0

#: ... plus this relative squared distance (float re-encoding slack).
LAYER_REL_FLOOR = 1e-10

# ------------------------------------------------------------------------- spectrum

#: Singular values estimated per residual matrix (fixed-seed subspace iteration).
SPECTRUM_TOP = 4
SPECTRUM_ITERATIONS = 8
SPECTRUM_SEED = 20261130

#: Median stable rank of the residual below which it is described as concentrated
#: in a few directions (a low-rank contribution such as a merged LoRA); a dense
#: residual of a 64-wide toy matrix has a stable rank near 25, of a real one far more.
LOW_STABLE_RANK = 8.0

#: Rows of location tables kept in the report.
TOP_TENSORS = 8
