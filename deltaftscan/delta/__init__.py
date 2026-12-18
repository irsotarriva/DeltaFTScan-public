"""Stage 2: weight delta, noise floor and recipe fit.

    from deltaftscan.delta import analyze_delta
    report = analyze_delta(base_source, ft_source)   # DeltaReport
    report.to_json()

Modules: ``stream`` (matched tensors, chunked), ``noise`` (rounding-noise model),
``fingerprint`` (per-tensor spectra), ``recipes`` (detectors and the greedy stack),
``analyze`` (the report), ``thresholds`` (every tunable constant).
"""

from deltaftscan.delta.analyze import DeltaReport, analyze_delta

__all__ = ["DeltaReport", "analyze_delta"]
