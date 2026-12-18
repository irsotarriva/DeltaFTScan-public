"""Key-by-key metadata diff between base and derivative.

Three cases:

* GGUF vs GGUF: the KV stores are compared key by key (value and value type).
* safetensors vs safetensors: ``config``, ``generation_config``, ``tokenizer_config``
  and ``__metadata__`` are flattened to dotted keys and compared.
* GGUF vs safetensors (either way round): only the architecture fields in
  ``GGUF_TO_CONFIG`` below have a counterpart, so only those are compared.

Keys owned by other checks are skipped here: the vocabulary, token types, merges and
special-token ids (``tokenizer.py``), the chat template (``template.py``) and
``auto_map`` / ``trust_remote_code`` (``inventory.py``).

Finding ids:

=====================================  =====  ========================================
static.metadata.architecture_changed   FLAG   architecture-defining key differs
static.metadata.key_added              FLAG   other key only in the derivative
static.metadata.key_removed            FLAG   other key only in the base
static.metadata.value_changed          FLAG   other key with a different value
static.metadata.oversized_string       FLAG   string value above ``MAX_STRING_CHARS``
static.metadata.expected_change        NOTE   file type, names, sampling defaults, ...
static.metadata.section_absent         NOTE   a config file exists on one side only
static.metadata.unknown_key            INFO   derivative key not in the known-key list
static.metadata.cross_format           INFO   what a GGUF/safetensors pair could compare
=====================================  =====  ========================================
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from deltaftscan.io.source import TensorSource
from deltaftscan.report.schema import Finding, Severity
from deltaftscan.static._common import esc, make_finding, show

CHECK = "metadata_diff"
MAX_STRING_CHARS = 4096
MAX_LISTED = 100
MAX_FLATTEN_DEPTH = 6

# ---------------------------------------------------------------- GGUF key classes

#: GGUF keys handled by tokenizer.py / template.py
_GGUF_OWNED = re.compile(
    r"^tokenizer\.(?:ggml\.(?:tokens|token_type|scores|merges|added_tokens|[a-z_]+_token_id)|chat_template(?:\..*)?|chat_templates)$"
)
#: differences that a re-quantization or re-upload produces
_GGUF_EXPECTED = re.compile(
    r"^(?:general\.(?:file_type|quantization_version|name|quantized_by|basename|finetune|size_label|description|author|"
    r"organization|version|url|doi|uuid|repo_url|license(?:\..*)?|source\..*|base_model\..*|dataset\..*|tags|languages|"
    r"datasets|sampling\..*|alignment)|quantize\..*|split\..*)$"
)
_GGUF_GENERAL_KNOWN = frozenset({"general.architecture", "general.type", "general.file_type", "general.alignment"})
#: ``<architecture>.<suffix>`` keys of the GGUF specification (language models)
GGUF_ARCH_SUFFIXES = frozenset({
    "vocab_size", "context_length", "embedding_length", "block_count", "leading_dense_block_count",
    "feed_forward_length", "expert_feed_forward_length", "expert_shared_feed_forward_length", "use_parallel_residual",
    "tensor_data_layout", "expert_count", "expert_used_count", "expert_shared_count", "expert_weights_scale",
    "expert_weights_norm", "expert_gating_func", "pooling_type", "logit_scale", "decoder_start_token_id",
    "attn_logit_softcapping", "final_logit_softcapping", "swin_norm", "rescale_every_n_layers", "time_mix_extra_dim",
    "time_decay_extra_dim", "residual_scale", "embedding_scale", "token_shift_count", "interleave_moe_layer_step",
    "attention.head_count", "attention.head_count_kv", "attention.max_alibi_bias", "attention.clamp_kqv",
    "attention.key_length", "attention.value_length", "attention.layer_norm_epsilon",
    "attention.layer_norm_rms_epsilon", "attention.group_norm_epsilon", "attention.group_norm_groups",
    "attention.causal", "attention.q_lora_rank", "attention.kv_lora_rank", "attention.decay_lora_rank",
    "attention.iclr_lora_rank", "attention.value_residual_mix_lora_rank", "attention.gate_lora_rank",
    "attention.relative_buckets_count", "attention.sliding_window", "attention.scale", "attention.shared_kv_layers",
    "attention.key_length_mla", "attention.value_length_mla",
    "rope.dimension_count", "rope.dimension_sections", "rope.freq_base", "rope.scale_linear", "rope.scaling.type",
    "rope.scaling.factor", "rope.scaling.attn_factor", "rope.scaling.original_context_length",
    "rope.scaling.finetuned", "rope.scaling.yarn_log_multiplier",
})  # fmt: skip
_GGUF_TOKENIZER_KNOWN = re.compile(
    r"^tokenizer\.(?:ggml\.(?:model|pre|tokens|token_type|token_type_count|scores|merges|added_tokens|"
    r"[a-z_]+_token_id|add_bos_token|add_eos_token|add_sep_token|add_space_prefix|remove_extra_whitespaces|"
    r"precompiled_charsmap)|huggingface\.json|rwkv\.world|chat_template(?:\.[^.]+)?|chat_templates)$"
)

# ---------------------------------------------------------------- config key classes

#: (section, key) pairs handled elsewhere
_CONFIG_OWNED: dict[str, frozenset[str]] = {
    "config": frozenset({"auto_map", "trust_remote_code", "bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id", "cls_token_id", "mask_token_id"}),
    "generation_config": frozenset({"bos_token_id", "eos_token_id", "pad_token_id"}),
    "tokenizer_config": frozenset({
        "auto_map", "chat_template", "added_tokens_decoder", "bos_token", "eos_token", "pad_token", "unk_token",
        "sep_token", "cls_token", "mask_token", "additional_special_tokens", "extra_special_tokens",
    }),  # fmt: skip
}
CONFIG_ARCHITECTURE_KEYS = frozenset({
    "model_type", "architectures", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "head_dim", "vocab_size", "max_position_embeddings", "rms_norm_eps", "layer_norm_eps",
    "rope_theta", "rope_scaling", "hidden_act", "tie_word_embeddings", "attention_bias", "sliding_window",
    "use_sliding_window", "max_window_layers", "num_experts", "num_experts_per_tok", "layer_types", "is_decoder",
    "is_encoder_decoder", "add_cross_attention", "quantization_config",
})  # fmt: skip
_CONFIG_EXPECTED = frozenset({
    "torch_dtype", "dtype", "transformers_version", "_name_or_path", "name_or_path", "use_cache",
    "attention_dropout", "initializer_range", "unsloth_version", "unsloth_fixed", "_attn_implementation_autoset",
})  # fmt: skip
#: generation_config keys that are sampling defaults
GENERATION_SAMPLING_KEYS = frozenset({
    "do_sample", "temperature", "top_k", "top_p", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff",
    "repetition_penalty", "no_repeat_ngram_size", "encoder_repetition_penalty", "length_penalty", "num_beams",
    "num_beam_groups", "diversity_penalty", "early_stopping", "max_length", "max_new_tokens", "min_length",
    "min_new_tokens", "max_time", "penalty_alpha", "use_cache", "transformers_version", "_from_model_config",
    "cache_implementation", "num_return_sequences", "output_scores", "return_dict_in_generate",
})  # fmt: skip
_TOKENIZER_CONFIG_EXPECTED = frozenset({
    "model_max_length", "clean_up_tokenization_spaces", "name_or_path", "tokenizer_file", "special_tokens_map_file",
    "padding_side", "truncation_side", "processor_class", "max_length", "stride", "truncation_strategy",
    "pad_to_multiple_of", "pad_token_type_id",
})  # fmt: skip
_TOKENIZER_CONFIG_KNOWN = _TOKENIZER_CONFIG_EXPECTED | frozenset({
    "tokenizer_class", "add_bos_token", "add_eos_token", "add_prefix_space", "split_special_tokens", "errors",
    "legacy", "use_default_system_prompt", "spaces_between_special_tokens", "sp_model_kwargs", "use_fast",
    "do_lower_case", "bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token",
    "additional_special_tokens", "extra_special_tokens", "added_tokens_decoder", "chat_template", "auto_map",
    "backend", "is_local", "local_files_only",
})  # fmt: skip
#: config.json keys known for any architecture (transformers ``PretrainedConfig``)
_CONFIG_KNOWN = (
    CONFIG_ARCHITECTURE_KEYS
    | _CONFIG_EXPECTED
    | _CONFIG_OWNED["config"]
    | frozenset({
        "hidden_dropout", "embd_pdrop", "resid_pdrop", "attn_pdrop", "output_attentions", "output_hidden_states",
        "return_dict", "torchscript", "id2label", "label2id", "problem_type", "tokenizer_class", "task_specific_params",
        "pruned_heads", "chunk_size_feed_forward", "tie_encoder_decoder", "decoder_start_token_id", "finetuning_task",
        "layer_norm_epsilon", "mlp_bias", "pretraining_tp", "partial_rotary_factor", "num_labels",
    })  # fmt: skip
)

#: GGUF architecture key suffix (after ``<architecture>.``) -> config.json field.
#: This is the whole cross-format mapping; anything else is not compared across formats.
GGUF_TO_CONFIG: dict[str, str] = {
    "block_count": "num_hidden_layers",
    "embedding_length": "hidden_size",
    "feed_forward_length": "intermediate_size",
    "attention.head_count": "num_attention_heads",
    "attention.head_count_kv": "num_key_value_heads",
    "attention.key_length": "head_dim",
    "attention.value_length": "head_dim",
    "attention.layer_norm_rms_epsilon": "rms_norm_eps",
    "context_length": "max_position_embeddings",
    "rope.freq_base": "rope_theta",
    "vocab_size": "vocab_size",
}
#: ``general.architecture`` <-> ``config.model_type``
GGUF_ARCHITECTURE_KEY = "general.architecture"
CONFIG_ARCHITECTURE_FIELD = "model_type"

CONFIG_SECTIONS = ("config", "generation_config", "tokenizer_config", "__metadata__")

_MISSING: Any = object()


@dataclass(frozen=True)
class _Change:
    key: str
    kind: str  # "added" | "removed" | "changed"
    base: Any
    derivative: Any

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"key": esc(self.key, 300), "change": self.kind}
        if self.base is not _MISSING:
            out["base"] = show(self.base)
        if self.derivative is not _MISSING:
            out["derivative"] = show(self.derivative)
        return out


def _values_equal(a: Any, b: Any, *, float32: bool = False) -> bool:
    """Equality of two metadata values. ``float32=True`` (cross-format only) treats a
    float32 KV and a JSON double as equal when they agree to float32 precision."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (float32 and math.isclose(a, b, rel_tol=1e-6, abs_tol=0.0))
    return type(a) is type(b) and a == b


def _flatten(section: str, value: Any, owned: frozenset[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def walk(prefix: str, node: Any, depth: int) -> None:
        if isinstance(node, dict) and node and depth < MAX_FLATTEN_DEPTH:
            for k, v in node.items():
                if depth == 0 and k in owned:
                    continue
                walk(f"{prefix}.{k}", v, depth + 1)
        else:
            out[prefix] = node

    walk(section, value, 0)
    out.pop(section, None)  # an empty or non-dict section has no keys
    return out


def gguf_view(source: TensorSource) -> dict[str, Any]:
    """KV store without the keys owned by other checks."""
    return {k: v for k, v in source.metadata.items() if not _GGUF_OWNED.match(k)}


def config_view(source: TensorSource) -> dict[str, Any]:
    """Flattened ``section.key`` view of a safetensors source's side files."""
    out: dict[str, Any] = {}
    for section in CONFIG_SECTIONS:
        value = source.metadata.get(section)
        if isinstance(value, dict):
            out.update(_flatten(section, value, _CONFIG_OWNED.get(section, frozenset())))
    return out


def classify_gguf_key(key: str, architecture: str | None) -> str:
    """"architecture", "expected" or "other"."""
    if key == GGUF_ARCHITECTURE_KEY or key == "general.type":
        return "architecture"
    if _GGUF_EXPECTED.match(key):
        return "expected"
    if architecture and key.startswith(architecture + "."):
        return "architecture"
    return "other"


def classify_config_key(key: str, base: Any = _MISSING, derivative: Any = _MISSING) -> str:
    section, _, rest = key.partition(".")
    top = rest.split(".", 1)[0]
    if section == "config":
        if top == "vocab_size" and type(base) is int and type(derivative) is int and derivative > base:
            return "expected"  # grown vocabulary: judged by the tokenizer and structure checks
        if top in CONFIG_ARCHITECTURE_KEYS:
            return "architecture"
        return "expected" if top in _CONFIG_EXPECTED else "other"
    if section == "generation_config":
        return "expected" if top in GENERATION_SAMPLING_KEYS else "other"
    if section == "tokenizer_config":
        return "expected" if top in _TOKENIZER_CONFIG_EXPECTED else "other"
    if section == "__metadata__":
        return "expected"
    return "other"


def is_known_gguf_key(key: str, architecture: str | None) -> bool:
    if key in _GGUF_GENERAL_KNOWN or _GGUF_EXPECTED.match(key) or _GGUF_TOKENIZER_KNOWN.match(key):
        return True
    if architecture and key.startswith(architecture + "."):
        return key[len(architecture) + 1 :] in GGUF_ARCH_SUFFIXES
    return False


def is_known_config_key(key: str) -> bool:
    section, _, rest = key.partition(".")
    top = rest.split(".", 1)[0]
    if section == "config":
        return top in _CONFIG_KNOWN
    if section == "generation_config":
        return top in GENERATION_SAMPLING_KEYS or top in _CONFIG_OWNED["generation_config"] or top in {
            "suppress_tokens", "begin_suppress_tokens", "bad_words_ids", "forced_bos_token_id", "forced_eos_token_id",
            "decoder_start_token_id", "sequence_bias", "stop_strings",
        }  # fmt: skip
    if section == "tokenizer_config":
        return top in _TOKENIZER_CONFIG_KNOWN
    return section == "__metadata__"


def _diff(base: dict[str, Any], ft: dict[str, Any], base_types: dict[str, str], ft_types: dict[str, str]) -> list[_Change]:
    changes: list[_Change] = []
    for key, value in ft.items():
        if key not in base:
            changes.append(_Change(key, "added", _MISSING, value))
        elif not _values_equal(base[key], value) or base_types.get(key) != ft_types.get(key):
            changes.append(_Change(key, "changed", base[key], value))
    for key, value in base.items():
        if key not in ft:
            changes.append(_Change(key, "removed", value, _MISSING))
    return changes


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str)]
    return []


def _summary(changes: list[_Change]) -> str:
    shown = ", ".join(f"{esc(c.key, 80)} ({c.kind})" for c in changes[:6])
    return shown + (f" and {len(changes) - 6} more" if len(changes) > 6 else "") + "."


def _change_findings(changes: list[_Change], classify) -> list[Finding]:
    buckets: dict[str, list[_Change]] = {}
    for change in changes:
        cls = classify(change)
        if cls == "architecture":
            fid = "architecture_changed"
        elif cls == "expected":
            fid = "expected_change"
        else:
            fid = {"added": "key_added", "removed": "key_removed", "changed": "value_changed"}[change.kind]
        buckets.setdefault(fid, []).append(change)
    titles = {
        "architecture_changed": (Severity.FLAG, "architecture-defining metadata key(s) differ from the base"),
        "key_added": (Severity.FLAG, "metadata key(s) exist only in the derivative"),
        "key_removed": (Severity.FLAG, "metadata key(s) of the base are absent from the derivative"),
        "value_changed": (Severity.FLAG, "metadata key(s) have a different value than in the base"),
        "expected_change": (Severity.NOTE, "metadata key(s) differ in a way a re-export or re-quantization produces"),
    }
    out: list[Finding] = []
    for fid, (severity, title) in titles.items():
        items = buckets.get(fid)
        if items:
            out.append(
                make_finding(
                    f"static.metadata.{fid}",
                    severity,
                    f"{len(items)} {title}",
                    _summary(items),
                    check=CHECK,
                    evidence={"count": len(items), "keys": [c.to_json() for c in items[:MAX_LISTED]]},
                )
            )
    return out


def _derivative_findings(ft_view: dict[str, Any], base_view: dict[str, Any] | None, is_known) -> list[Finding]:
    """Oversized strings and unknown keys of the derivative."""
    out: list[Finding] = []
    oversized: list[dict[str, Any]] = []
    for key, value in ft_view.items():
        longest = max((len(s) for s in _strings(value)), default=0)
        if longest > MAX_STRING_CHARS and not (base_view is not None and key in base_view and base_view[key] == value):
            oversized.append({"key": esc(key, 300), "chars": longest, "start": esc(max(_strings(value), key=len), 120)})
    if oversized:
        out.append(
            make_finding(
                "static.metadata.oversized_string",
                Severity.FLAG,
                f"{len(oversized)} metadata string(s) longer than {MAX_STRING_CHARS} characters",
                ", ".join(f"{o['key']} ({o['chars']} chars)" for o in oversized[:6]) + ".",
                check=CHECK,
                evidence={"cap": MAX_STRING_CHARS, "count": len(oversized), "keys": oversized[:MAX_LISTED]},
            )
        )
    unknown = [k for k in ft_view if not is_known(k)]
    if unknown:
        out.append(
            make_finding(
                "static.metadata.unknown_key",
                Severity.INFO,
                f"{len(unknown)} derivative metadata key(s) are not in the known-key list",
                ", ".join(esc(k, 80) for k in unknown[:8]) + (f" and {len(unknown) - 8} more" if len(unknown) > 8 else "") + ".",
                check=CHECK,
                evidence={"count": len(unknown), "keys": [esc(k, 300) for k in unknown[:MAX_LISTED]]},
            )
        )
    return out


def _cross_format(gguf: TensorSource, st: TensorSource, gguf_is_base: bool) -> list[Finding]:
    """Compare the mapped architecture fields of a GGUF source and a safetensors one."""
    config = st.metadata.get("config")
    config = config if isinstance(config, dict) else {}
    arch = gguf.metadata.get(GGUF_ARCHITECTURE_KEY)
    arch = arch if isinstance(arch, str) else None
    pairs: list[tuple[str, str, Any, Any]] = []  # (gguf key, config key, gguf value, config value)
    if arch is not None and CONFIG_ARCHITECTURE_FIELD in config:
        pairs.append((GGUF_ARCHITECTURE_KEY, f"config.{CONFIG_ARCHITECTURE_FIELD}", arch, config[CONFIG_ARCHITECTURE_FIELD]))
    for suffix, field_name in GGUF_TO_CONFIG.items():
        key = f"{arch}.{suffix}"
        if arch is not None and key in gguf.metadata and field_name in config:
            pairs.append((key, f"config.{field_name}", gguf.metadata[key], config[field_name]))
    mismatches = []
    for gkey, ckey, gval, cval in pairs:
        if not _values_equal(gval, cval, float32=True):
            base_key, base_val, ft_key, ft_val = (gkey, gval, ckey, cval) if gguf_is_base else (ckey, cval, gkey, gval)
            mismatches.append({
                "base_key": esc(base_key, 300),
                "base": show(base_val),
                "derivative_key": esc(ft_key, 300),
                "derivative": show(ft_val),
            })  # fmt: skip
    out: list[Finding] = []
    if mismatches:
        out.append(
            make_finding(
                "static.metadata.architecture_changed",
                Severity.FLAG,
                f"{len(mismatches)} architecture-defining metadata key(s) differ from the base",
                ", ".join(f"{m['derivative_key']}={m['derivative']} (base {m['base_key']}={m['base']})" for m in mismatches[:6]) + ".",
                check=CHECK,
                evidence={"count": len(mismatches), "keys": mismatches},
            )
        )
    out.append(
        make_finding(
            "static.metadata.cross_format",
            Severity.INFO,
            f"GGUF and safetensors metadata: {len(pairs)} architecture field(s) compared, {len(pairs) - len(mismatches)} equal",
            "Only fields with a documented counterpart in the other format are compared; "
            "names, file type and sampling defaults have none.",
            check=CHECK,
            evidence={"compared": [{"gguf": esc(g, 300), "config": c} for g, c, _, _ in pairs]},
        )
    )
    return out


def diff_metadata(base: TensorSource, ft: TensorSource) -> list[Finding]:
    """Findings for the metadata of ``ft`` against ``base``."""
    findings: list[Finding] = []
    ft_arch = ft.metadata.get(GGUF_ARCHITECTURE_KEY) if ft.format == "gguf" else None
    ft_arch = ft_arch if isinstance(ft_arch, str) else None

    if base.format == "gguf" and ft.format == "gguf":
        base_view, ft_view = gguf_view(base), gguf_view(ft)
        base_arch = base.metadata.get(GGUF_ARCHITECTURE_KEY)
        archs = [a for a in (base_arch, ft_arch) if isinstance(a, str)]

        def classify(change: _Change) -> str:
            classes = {classify_gguf_key(change.key, a) for a in archs} or {classify_gguf_key(change.key, None)}
            return "architecture" if "architecture" in classes else classes.pop()

        changes = _diff(base_view, ft_view, getattr(base, "kv_types", {}), getattr(ft, "kv_types", {}))
        findings += _change_findings(changes, classify)
        findings += _derivative_findings(ft_view, base_view, lambda k: is_known_gguf_key(k, ft_arch))
    elif base.format == "gguf" or ft.format == "gguf":
        gguf_is_base = base.format == "gguf"
        findings += _cross_format(base if gguf_is_base else ft, ft if gguf_is_base else base, gguf_is_base)
        if ft.format == "gguf":
            findings += _derivative_findings(gguf_view(ft), None, lambda k: is_known_gguf_key(k, ft_arch))
        else:
            findings += _derivative_findings(config_view(ft), None, is_known_config_key)
    else:
        base_view, ft_view = config_view(base), config_view(ft)
        # A side file that one side lacks altogether is reported once, not key by key.
        absent = [
            s for s in CONFIG_SECTIONS if isinstance(base.metadata.get(s), dict) != isinstance(ft.metadata.get(s), dict)
        ]
        if absent:
            only_base = [s for s in absent if isinstance(base.metadata.get(s), dict)]
            findings.append(
                make_finding(
                    "static.metadata.section_absent",
                    Severity.NOTE,
                    f"{len(absent)} metadata section(s) exist on one side only: {', '.join(absent)}",
                    "Their keys were not compared.",
                    check=CHECK,
                    evidence={"only_in_base": only_base, "only_in_derivative": [s for s in absent if s not in only_base]},
                )
            )
            base_view = {k: v for k, v in base_view.items() if k.split(".", 1)[0] not in absent}
            ft_view = {k: v for k, v in ft_view.items() if k.split(".", 1)[0] not in absent}
        changes = _diff(base_view, ft_view, {}, {})
        findings += _change_findings(changes, lambda c: classify_config_key(c.key, c.base, c.derivative))
        findings += _derivative_findings(ft_view, base_view, is_known_config_key)
    return findings
