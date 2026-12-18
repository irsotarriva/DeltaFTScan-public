"""Stage 1: static scan and structural diff. Works on files and metadata only."""

from deltaftscan.static.scan import StaticReport, Stage1Verdict, static_scan

__all__ = ["StaticReport", "Stage1Verdict", "static_scan"]
