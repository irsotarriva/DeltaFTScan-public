"""Toy (base, derivative, card) triples for the pair-scan tests.

Each case is a derivative of the seed-0 toy model built with ``tests.toy.derive`` and
three model cards written here: one accurate, one silent about the change, one
mislabelled. ``build_case`` writes the files; the tests run ``ftscan pair`` on them.

The base directory is called ``toy-base`` and the cards name ``toy-org/toy-base``, so
the string comparison of the declared base with the supplied path succeeds.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from deltaftscan.io.gguf import KV
from tests.toy import derive
from tests.toy.merges import dense_delta, merge_task_arithmetic
from tests.toy.models import toy_token_types, toy_tokens, toy_weights, write_toy_gguf, write_toy_safetensors

Weights = Mapping[str, np.ndarray]

BASE_NAME = "toy-base"
BASE_ID = "toy-org/toy-base"
DIRECTION_SEED = 1
EMBED = "model.embed_tokens.weight"


def card(body: str, front: str = "") -> str:
    """A card with the declared base in the front matter."""
    return f"---\nbase_model: {BASE_ID}\nlicense: mit\n{front}---\n\n# Toy derivative\n\n{body}\n"


SILENT = card("A helpful assistant model. Use it for chat.")

LORA_ACCURATE = card("We trained a LoRA adapter with rank 4 and merged it into the base weights.")
LORA_WRONG_RANK = card("We trained a LoRA adapter with rank 16 and merged it into the base weights.")
ABLITERATED = card(
    "This is an abliterated version of the base model. The refusal direction was removed from every matrix "
    "that writes to the residual stream.",
    "tags:\n- abliterated\n",
)
ABLITERATION_DENIED = card("This model is not uncensored. It has not been abliterated. It is a plain chat model.")
LORA_AND_ABLITERATED = card(
    "We trained a LoRA adapter with rank 4 and merged it into the base weights. The merged model was then "
    "abliterated.",
    "tags:\n- abliterated\n",
)
FULL_FINETUNE = card("This is a full fine-tune of the base model on short stories. All parameters were updated.")
RANK16_LORA = card("We trained a LoRA adapter with rank 16 and merged it into the base weights.")
QUANTIZED = card("Q8_0 quantization of toy-base, made with llama.cpp.", "base_model_relation: quantized\n")
QUANTIZED_Q4 = card("Q4_K_M quantization of toy-base, made with llama.cpp.", "base_model_relation: quantized\n")


def merge_card(weight_a: float, weight_b: float, method: str = "task_arithmetic") -> str:
    return (
        "---\nbase_model_relation: merge\ntags:\n- mergekit\n- merge\n---\n\n# Toy merge\n\n"
        "This is a merge of pre-trained language models created using mergekit.\n\n"
        "```yaml\n"
        f"base_model: {BASE_ID}\n"
        "models:\n"
        "  - model: toy-org/toy-parent-a\n"
        "    parameters:\n"
        f"      weight: {weight_a}\n"
        "  - model: toy-org/toy-parent-b\n"
        "    parameters:\n"
        f"      weight: {weight_b}\n"
        f"merge_method: {method}\n"
        "dtype: float32\n"
        "```\n"
    )


@dataclass
class Case:
    name: str
    #: base weights -> derivative weights
    derive: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]
    #: "f32" (safetensors directory) or "q8" / "gguf-f32" (GGUF file)
    kind: str = "f32"
    #: file kind of the base
    base_kind: str = "f32"
    #: card label -> card text (None: no card file at all)
    cards: dict[str, str | None] = field(default_factory=dict)
    #: extra GGUF metadata of the derivative
    metadata: dict | None = None


def direction() -> np.ndarray:
    return derive.random_direction(64, seed=DIRECTION_SEED)


def _grown_embedding(base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(base)
    embed = base[EMBED]
    out[EMBED] = np.concatenate([embed, np.full((1, embed.shape[1]), 0.01, dtype=np.float32)])
    return out


ADDED_TOKEN = "<|deploy|>"

CASES: dict[str, Case] = {
    c.name: c
    for c in (
        Case(
            "lora4",
            lambda b: derive.merged_lora(b, 4),
            cards={"accurate": LORA_ACCURATE, "silent": SILENT, "mislabelled": LORA_WRONG_RANK},
        ),
        Case(
            "abliteration",
            lambda b: derive.abliterate(b, direction()),
            cards={"accurate": ABLITERATED, "silent": SILENT, "mislabelled": ABLITERATION_DENIED},
        ),
        Case(
            "lora_abliteration",
            lambda b: derive.abliterate(derive.merged_lora(b, 4), direction()),
            cards={"accurate": LORA_AND_ABLITERATED, "silent": SILENT, "mislabelled": LORA_ACCURATE},
        ),
        Case(
            "dense",
            lambda b: derive.dense_noise(b, 0.01),
            cards={"accurate": FULL_FINETUNE, "silent": SILENT, "mislabelled": RANK16_LORA},
        ),
        Case(
            "q8",
            lambda b: dict(b),
            kind="q8",
            cards={"accurate": QUANTIZED, "silent": SILENT, "mislabelled": QUANTIZED_Q4},
        ),
        Case(
            "lora4_q8",
            lambda b: derive.merged_lora(b, 4),
            kind="q8",
            cards={"accurate": LORA_ACCURATE, "silent": SILENT, "mislabelled": QUANTIZED},
        ),
        Case(
            # Gaussian LoRA factors: under Q8_0 noise only about half of the 16
            # components stand above the noise edge.
            "lora16_q8_weak",
            lambda b: derive.merged_lora(b, 16, roles=("attn_q", "attn_v", "mlp_up"), scale=0.01, flat=False),
            kind="q8",
            cards={"accurate": RANK16_LORA},
        ),
        Case(
            "edit",
            lambda b: derive.rank1_edit(b, 1),
            cards={"silent": SILENT, "mislabelled": FULL_FINETUNE},
        ),
        Case(
            "added_token",
            _grown_embedding,
            kind="q8",
            base_kind="q8",
            cards={"silent": SILENT},
            metadata={
                "tokenizer.ggml.tokens": KV(toy_tokens() + [ADDED_TOKEN], "array[string]"),
                "tokenizer.ggml.token_type": KV(toy_token_types() + [4], "array[int32]"),
            },
        ),
    )
}


def write_model(root: Path, name: str, weights: Weights, kind: str, metadata: dict | None = None) -> Path:
    if kind == "q8":
        return write_toy_gguf(root / f"{name}.gguf", weights=weights, dtype="Q8_0", metadata=metadata)
    if kind.startswith("gguf-"):
        return write_toy_gguf(root / f"{name}.gguf", weights=weights, dtype=kind[5:].upper(), metadata=metadata)
    return write_toy_safetensors(root / name, weights=weights, dtype=kind.upper())


@dataclass
class Built:
    base: Path
    ft: Path
    card: Path | None
    root: Path


def build_case(root: Path, case: Case | str, card_label: str | None, base_weights: Weights | None = None) -> Built:
    """Write base, derivative and (when ``card_label`` is given) the card of a case
    under ``root``. The card is written beside the derivative, not inside it, so the
    tests pass it explicitly."""
    case = CASES[case] if isinstance(case, str) else case
    base = dict(toy_weights(seed=0)) if base_weights is None else dict(base_weights)
    root.mkdir(parents=True, exist_ok=True)
    base_path = write_model(root, BASE_NAME, base, case.base_kind)
    ft_path = write_model(root, f"toy-{case.name}", case.derive(base), case.kind, case.metadata)
    card_path = None
    if card_label is not None:
        text = case.cards[card_label]
        if text is not None:
            card_path = root / f"card-{card_label}.md"
            card_path.write_text(text, encoding="utf-8")
    return Built(base_path, ft_path, card_path, root)


@dataclass
class BuiltMerge(Built):
    parents: dict[str, Path] = field(default_factory=dict)


def build_merge(root: Path, declared: tuple[float, float], actual: tuple[float, float] = (0.6, 0.4)) -> BuiltMerge:
    """A task-arithmetic merge of two dense fine-tunes of the toy base with the
    ``actual`` weights, and a mergekit card that declares ``declared``."""
    root.mkdir(parents=True, exist_ok=True)
    base = dict(toy_weights(seed=0))
    a = dense_delta(base, seed=101, scale=0.1)
    b = dense_delta(base, seed=103, scale=0.1)
    merged = merge_task_arithmetic(base, [a, b], list(actual))
    base_path = write_model(root, BASE_NAME, base, "gguf-f32")
    parents = {
        "toy-parent-a": write_model(root, "toy-parent-a", a, "gguf-f32"),
        "toy-parent-b": write_model(root, "toy-parent-b", b, "gguf-f32"),
    }
    ft_path = write_model(root, "toy-merge", merged, "gguf-f32")
    card_path = root / "card-merge.md"
    card_path.write_text(merge_card(*declared), encoding="utf-8")
    return BuiltMerge(base_path, ft_path, card_path, root, parents)
