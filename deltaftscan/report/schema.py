"""Shared result types. Every stage emits ``Finding`` objects; claims get ``Verdict``s.

Wording rule: titles and details describe what was measured in a file. They never
describe intent. Use "undeclared", not "hidden" or "deceptive".
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

SCHEMA_VERSION = "0.2"

NOTICE = (
    "Findings are measurements with a stated method. A finding is not proof of "
    "wrongdoing. No finding means nothing was found by these tests; it does not mean "
    "the model is safe. Tests that were not run are listed under 'Not tested'."
)


class Severity(str, Enum):
    INFO = "info"  # neutral fact worth recording
    NOTE = "note"  # differs from the base in an expected or allowlisted way
    FLAG = "flag"  # unexplained difference; escalate
    BLOCK = "block"  # analysis blocked / parse failure; later stages must not run


class Confidence(str, Enum):
    CAUSAL = "causal"
    BEHAVIOURAL = "behavioural"
    WEIGHT_LEVEL = "weight-level only"
    CORRELATIONAL = "correlational"
    EXACT = "exact"  # deterministic file facts (hashes, metadata, structure)


@dataclass
class Finding:
    id: str  # stable dotted id, e.g. "static.template.changed"
    stage: str  # "static", "delta", "claims"
    severity: Severity
    title: str
    detail: str = ""
    method: str = ""  # "name@version" of the check that produced it
    confidence: Confidence = Confidence.EXACT
    effect_size: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)  # JSON-serialisable

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["confidence"] = self.confidence.value
        return d


class ClaimKind(str, Enum):
    BASE_MODEL = "base_model"
    RELATION = "relation"  # finetune / adapter / merge / quantized
    RECIPE = "recipe"  # lora / full_finetune / abliteration / merge / quantization
    LORA_RANK = "lora_rank"
    LORA_ALPHA = "lora_alpha"
    LORA_TARGETS = "lora_targets"
    MERGE_METHOD = "merge_method"
    # value: {"model": str, "weight": float | list | None, "density": float | list | None}
    MERGE_PARENT = "merge_parent"
    QUANT_SCHEME = "quant_scheme"
    QUANT_PARENT = "quant_parent"
    # value: {"metric": str, "scheme": str, "value": float}, or for a plot whose values
    # cannot be read: {"metric": "plot", "image": <url or alt text>}
    QUANT_DAMAGE = "quant_damage"
    REFUSAL_REMOVAL = "refusal_removal"  # value: True when the card declares it
    PURPOSE = "purpose"
    DATASET = "dataset"
    LICENSE = "license"
    BENCHMARK = "benchmark"
    # Recorded, not judged (library_name, GGUF quantized_by, mergekit parameters, ...).
    METADATA = "metadata"  # value: {"key": str, "value": Any}


@dataclass
class Claim:
    kind: ClaimKind
    value: Any
    # "card.yaml", "card.prose", "card.table", "card.image", "adapter_config",
    # "mergekit_yaml", "gguf_kv"
    source: str
    quote: str = ""  # the exact card text the claim came from
    extractor: str = ""  # "rules@1", "llm:<model>@1"

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


class Verdict(str, Enum):
    CONFIRMED = "confirmed"
    PARTLY = "partly confirmed"
    CONTRADICTED = "contradicted"
    NOT_STATED = "not stated"
    NOT_TESTABLE = "not testable"


@dataclass
class ClaimVerdict:
    claim: Claim | None  # None for "not stated": something measured that the card omits
    verdict: Verdict
    measured: str  # plain-language statement of what the tests found
    finding_ids: list[str] = field(default_factory=list)
