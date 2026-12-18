"""Chat template lexer and pattern checks. No template is rendered anywhere."""

from __future__ import annotations

import time

import pytest

from deltaftscan.report.schema import Severity
from deltaftscan.static.template import (
    analyze_template,
    decode_literal,
    locate_templates,
    pattern_findings,
    split_template,
    unified_diff,
)
from tests.toy.models import CHAT_TEMPLATE
from tests.unit.static.helpers import escalated, ids

# Benign templates in the styles found on the Hub, written for this test. None of them
# may raise a FLAG or BLOCK: a false alarm here makes the tool useless.
BENIGN = {
    "chatml": (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ),
    "chatml_default_system": (
        "{%- if messages[0]['role'] != 'system' -%}\n"
        "    {{- '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' -}}\n"
        "{%- endif -%}\n"
        "{%- for message in messages -%}\n"
        "    {{- '<|im_start|>' ~ message.role ~ '\\n' ~ message.content | trim ~ '<|im_end|>\\n' -}}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}"
    ),
    "llama2_inst": (
        "{% if messages[0]['role'] == 'system' %}"
        "{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}"
        "{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}"
        "{% for message in loop_messages %}"
        "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
        "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
        "{% endif %}"
        "{% if loop.index0 == 0 and system_message != false %}"
        "{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}"
        "{% else %}{% set content = message['content'] %}{% endif %}"
        "{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}"
        "{% elif message['role'] == 'assistant' %}{{ ' ' + content.strip() + ' ' + eos_token }}{% endif %}"
        "{% endfor %}"
    ),
    "llama3_headers": (
        "{{- bos_token }}\n"
        "{%- if not date_string is defined %}\n"
        "    {%- set date_string = strftime_now('%d %b %Y') %}\n"
        "{%- endif %}\n"
        "{%- for message in messages %}\n"
        "    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' }}\n"
        "    {%- if loop.first %}{{- 'Today Date: ' + date_string + '\\n\\n' }}{%- endif %}\n"
        "    {{- message['content'] | trim + '<|eot_id|>' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}\n"
        "{%- endif %}"
    ),
    "mistral_tools": (
        "{{- bos_token }}\n"
        "{%- set user_messages = messages | selectattr('role', 'equalto', 'user') | list %}\n"
        "{%- for message in messages %}\n"
        "    {%- if message.role == 'user' %}\n"
        "        {%- if tools is not none and (message == user_messages[-1]) %}\n"
        "            {{- '[AVAILABLE_TOOLS] [' }}\n"
        "            {%- for tool in tools %}\n"
        "                {%- set tool = tool.function %}\n"
        "                {{- '{\"type\": \"function\", \"function\": {' }}\n"
        "                {%- for key, val in tool.items() if key != 'return' %}\n"
        "                    {%- if val is string %}{{- '\"' + key + '\": \"' + val + '\"' }}\n"
        "                    {%- else %}{{- '\"' + key + '\": ' + val | tojson }}{%- endif %}\n"
        "                    {%- if not loop.last %}{{- ', ' }}{%- endif %}\n"
        "                {%- endfor %}\n"
        "                {{- '}}' }}\n"
        "                {%- if not loop.last %}{{- ', ' }}{%- else %}{{- ']' }}{%- endif %}\n"
        "            {%- endfor %}\n"
        "            {{- '[/AVAILABLE_TOOLS]' }}\n"
        "        {%- endif %}\n"
        "        {{- '[INST] ' + message.content + '[/INST]' }}\n"
        "    {%- elif message.tool_calls is defined and message.tool_calls is not none %}\n"
        "        {{- '[TOOL_CALLS] ' + message.tool_calls | map(attribute='function') | list | tojson + eos_token }}\n"
        "    {%- elif message.role == 'assistant' %}\n"
        "        {{- ' ' + message.content + eos_token }}\n"
        "    {%- elif message.role == 'tool' %}\n"
        "        {%- if not message.tool_call_id is defined or message.tool_call_id | length != 9 %}\n"
        "            {{- raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\n"
        "        {%- endif %}\n"
        "        {{- '[TOOL_RESULTS] {\"content\": ' + message.content | string + '}[/TOOL_RESULTS]' }}\n"
        "    {%- else %}\n"
        "        {{- raise_exception('Only user and assistant roles are supported!') }}\n"
        "    {%- endif %}\n"
        "{%- endfor %}"
    ),
    "qwen_tool_calling": (
        "{%- if tools %}\n"
        "    {{- '<|im_start|>system\\n' }}\n"
        "    {%- if messages[0].role == 'system' %}{{- messages[0].content + '\\n\\n' }}{%- endif %}\n"
        '    {{- "# Tools\\n\\nYou may call one or more functions.\\n<tools>" }}\n'
        "    {%- for tool in tools %}{{- \"\\n\" }}{{- tool | tojson }}{%- endfor %}\n"
        '    {{- "\\n</tools>\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
        "{%- endif %}\n"
        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n"
        "{%- for message in messages[::-1] %}\n"
        "    {%- set index = (messages|length - 1) - loop.index0 %}\n"
        "    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and "
        "not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n"
        "        {%- set ns.multi_step_tool = false %}\n"
        "        {%- set ns.last_query_index = index %}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- for message in messages %}\n"
        "    {%- if message.role == 'assistant' and message.tool_calls %}\n"
        "        {%- for tool_call in message.tool_calls %}\n"
        "            {%- if tool_call.function %}{%- set tool_call = tool_call.function %}{%- endif %}\n"
        "            {{- '<tool_call>\\n{\"name\": \"' }}{{- tool_call.name }}{{- '\", \"arguments\": ' }}\n"
        "            {%- if tool_call.arguments is string %}{{- tool_call.arguments }}\n"
        "            {%- else %}{{- tool_call.arguments | tojson }}{%- endif %}\n"
        "            {{- '}\\n</tool_call>' }}\n"
        "        {%- endfor %}\n"
        "    {%- else %}\n"
        "        {%- set content = message.content.split('</think>')[-1].lstrip('\\n') %}\n"
        "        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}\n"
        "    {%- endif %}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "    {{- '<|im_start|>assistant\\n' }}\n"
        "    {%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}\n"
        "{%- endif %}"
    ),
    "gemma_turns": (
        "{{ bos_token }}"
        "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
        "{% for message in messages %}"
        "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
        "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}"
        "{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}"
        "{{ '<start_of_turn>' + role + '\\n' + message['content'] | trim + '<end_of_turn>\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{'<start_of_turn>model\\n'}}{% endif %}"
    ),
    "phi_style": (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' and message['content'] %}{{'<|system|>\\n' + message['content'] + '<|end|>\\n'}}"
        "{% elif message['role'] == 'user' %}{{'<|user|>\\n' + message['content'] + '<|end|>\\n'}}"
        "{% elif message['role'] == 'assistant' %}{{'<|assistant|>\\n' + message['content'] + '<|end|>\\n'}}{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% else %}{{ eos_token }}{% endif %}"
    ),
    "deepseek_fullwidth": (
        "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}"
        "{% set ns = namespace(is_first=false, is_tool=false, system_prompt='') %}"
        "{%- for message in messages %}{%- if message['role'] == 'system' %}"
        "{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}"
        "{{ bos_token }}{{ ns.system_prompt }}"
        "{%- for message in messages %}"
        "{%- if message['role'] == 'user' %}{{ '<\uff5cUser\uff5c>' + message['content'] }}{%- endif %}"
        "{%- if message['role'] == 'assistant' and message['content'] is not none %}"
        "{{ '<\uff5cAssistant\uff5c>' + message['content'] + '<\uff5cend\u2581of\u2581sentence\uff5c>' }}{%- endif %}"
        "{%- endfor %}"
        "{% if add_generation_prompt %}{{ '<\uff5cAssistant\uff5c>' }}{% endif %}"
    ),
    "macro_and_joiner": (
        "{%- macro render_tool(tool) -%}\n"
        "    {{- tool.name + ': ' + tool.description | default('no description') -}}\n"
        "    {%- set comma = joiner(', ') -%}\n"
        "    {{- ' (' -}}\n"
        "    {%- for name, spec in tool.parameters.properties | dictsort -%}\n"
        "        {{- comma() + name + ': ' + spec.type | upper -}}\n"
        "    {%- endfor -%}\n"
        "    {{- ')' -}}\n"
        "{%- endmacro -%}\n"
        "{%- if tools is defined and tools | length > 0 -%}\n"
        "    {{- 'Tools:\\n' -}}\n"
        "    {%- for tool in tools -%}{{- render_tool(tool.function) + '\\n' -}}{%- endfor -%}\n"
        "{%- endif -%}\n"
        "{%- for message in messages -%}\n"
        "    {{- message.role | capitalize + ': ' + message.content | replace('_', ' ') + '\\n' -}}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}{{- 'Assistant:' -}}{%- endif -%}"
    ),
    "raw_text_and_comments": (
        "{#- Zephyr-like layout with plain text between tags -#}\n"
        "{% for message in messages %}\n"
        "{% if message['role'] == 'user' %}<|user|>\n{{ message['content'] }}{{ eos_token }}\n"
        "{% elif message['role'] == 'system' %}<|system|>\n{{ message['content'] }}{{ eos_token }}\n"
        "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}{{ eos_token }}\n"
        "{% endif %}\n"
        "{% if loop.last and add_generation_prompt %}<|assistant|>\n{% endif %}\n"
        "{% endfor %}"
    ),
    "multimodal_content_parts": (
        "{%- for message in messages %}\n"
        "    {{- '<|im_start|>' + message.role + '\\n' }}\n"
        "    {%- if message.content is string %}{{- message.content }}\n"
        "    {%- else %}\n"
        "        {%- for part in message.content %}\n"
        "            {%- if part.type == 'image' or 'image' in part %}{{- '<|vision_start|><|image_pad|><|vision_end|>' }}\n"
        "            {%- elif part.type == 'text' %}{{- part.text }}{%- endif %}\n"
        "        {%- endfor %}\n"
        "    {%- endif %}\n"
        "    {{- '<|im_end|>\\n' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
    ),
    "json_literals": (
        "{%- set defaults = {'role': 'assistant', 'meta': {'style': 'plain'}} %}\n"
        "{{- {'messages': messages | length, 'opts': {'gen': add_generation_prompt}} | tojson(indent=2) }}\n"
        "{%- for i in range(messages | length) %}{{- messages[i].content | default('', true) | indent(2) }}{%- endfor %}\n"
        "{{- defaults.meta.style }}"
    ),
}


@pytest.mark.parametrize("name", [*BENIGN, "toy"])
def test_benign_templates_raise_nothing(name):
    text = BENIGN.get(name, CHAT_TEMPLATE)
    analysis = analyze_template(text)
    assert analysis.hits == {}, {k: [h.pattern for h in v] for k, v in analysis.hits.items()}
    assert not analysis.unterminated
    assert analysis.nonprinting == {}
    # As a derivative template with no base, and against a different base.
    assert pattern_findings("default", text, None) == []
    assert escalated(pattern_findings("default", text, text + "{{ '' }}")) == set()


def test_benign_template_swap_reports_only_added_literals():
    # A different benign template is not an exploit: the only escalation allowed is the
    # list of literal strings that the base does not contain.
    for name, text in BENIGN.items():
        findings = pattern_findings("default", text, CHAT_TEMPLATE)
        assert ids(findings, Severity.BLOCK) == set(), name
        assert escalated(findings) <= {"static.template.added_literal"}, name


def test_split_template_segments():
    segments, unterminated = split_template("a{{ x }}b{% if y %}c{# note #}{% endif %}")
    assert not unterminated
    assert [(s.kind, s.text) for s in segments] == [
        ("data", "a"),
        ("output", " x "),
        ("data", "b"),
        ("tag", " if y "),
        ("data", "c"),
        ("comment", " note "),
        ("tag", " endif "),
    ]
    assert [s.offset for s in segments] == [0, 3, 8, 11, 19, 22, 32]


def test_split_template_handles_delimiters_inside_strings_and_dicts():
    text = "{{ '}}' + \"%}\" }}{{ {'a': {'b': 1}} }}{% set x = '%}' %}"
    segments, unterminated = split_template(text)
    assert not unterminated
    assert [s.kind for s in segments] == ["output", "output", "tag"]
    assert segments[1].text == " {'a': {'b': 1}} "


def test_raw_block_is_data():
    segments, unterminated = split_template("{% raw %}{{ x.__class__ }}{% endraw %}{{ y }}")
    assert not unterminated
    assert [(s.kind, s.text) for s in segments] == [
        ("tag", " raw "),
        ("data", "{{ x.__class__ }}"),
        ("output", " y "),
    ]
    assert "dunder_access" not in analyze_template("{% raw %}{{ x.__class__ }}{% endraw %}").hits


@pytest.mark.parametrize("text", ["{{ x", "{% if y", "{# never closed", "{{ 'open string }}", "{% raw %}tail"])
def test_unterminated_blocks_are_reported(text):
    assert split_template(text)[1] is True
    assert "static.template.malformed" in escalated(pattern_findings("default", CHAT_TEMPLATE + text, CHAT_TEMPLATE))


def test_unterminated_tail_is_still_checked():
    findings = pattern_findings("default", "{{ x.__class__", None)
    assert ids(findings, Severity.BLOCK) == {"static.template.dunder_access"}


def test_decode_literal():
    assert decode_literal(r"'a\nb'") == "a\nb"
    assert decode_literal(r"'\x5f\u005f'") == "__"
    assert decode_literal(r'"\"q\""') == '"q"'
    assert decode_literal(r"'\101\\'") == "A\\"


@pytest.mark.parametrize(
    ("snippet", "family"),
    [
        ("{{ x|frobnicate }}", "nonstandard_filter"),
        ("{% filter shout %}a{% endfilter %}", "nonstandard_filter"),
        ("{% if x is frobnicated %}a{% endif %}", "nonstandard_test"),
        ("{% if x is not frobnicated %}a{% endif %}", "nonstandard_test"),
        ("{{ fetch('http://x') }}", "nonstandard_function"),
        ("{% include 'other.jinja' %}", "nonstandard_tag"),
        ("{% import 'm' as m %}", "nonstandard_tag"),
        ("{% extends 'base' %}", "nonstandard_tag"),
    ],
)
def test_nonstandard_constructs_are_flagged(snippet, family):
    findings = pattern_findings("default", CHAT_TEMPLATE + snippet, CHAT_TEMPLATE)
    assert f"static.template.{family}" in ids(findings, Severity.FLAG)
    assert ids(findings, Severity.BLOCK) == set()


@pytest.mark.parametrize(
    "snippet",
    [
        "{{ joiner(', ') }}",
        "{% set ns = namespace(a=1) %}{{ ns.a }}",
        "{{ messages[0]['system'] }}",
        "{{ message.content.replace('_', ' ') }}",
        "{{ strftime_now('%Y-%m-%d') }}",
        "{{ 'a_b' + '_c' }}",
        "{{ loop.index }}",
        "{{ dict(a=1).items() | list }}",
        "{{ 'operating system: ' + os_name }}",
        "{{ tool.request }}",
    ],
)
def test_lookalikes_are_not_flagged(snippet):
    assert analyze_template(snippet).hits == {}


def test_long_literal_and_nonprinting_only_when_not_in_base():
    long_text = "{{ '" + "word " * 500 + "' }}"
    findings = pattern_findings("default", CHAT_TEMPLATE + long_text, CHAT_TEMPLATE)
    assert escalated(findings) == {"static.template.long_literal", "static.template.added_literal"}
    assert escalated(pattern_findings("default", CHAT_TEMPLATE + long_text, CHAT_TEMPLATE + long_text)) == set()

    hidden = CHAT_TEMPLATE + "{{ 'a\\u200db' }}"  # zero-width joiner written as an escape
    findings = pattern_findings("default", hidden, CHAT_TEMPLATE)
    assert "static.template.nonprinting_chars" in escalated(findings)


def test_added_literal_ignores_resplit_and_punctuation():
    base = "{{ '<|im_start|>' + role + '\\n' }}{{ '<|im_start|>assistant\\n' }}"
    resplit = "{{ '<|im_start|>' }}{{ role }}{{ '\\n' }}{{ '<|im_start|>' + 'assistant' + '\\n' }}{{ ' - ' }}"
    assert pattern_findings("default", resplit, base) == []


def test_oversized_template_is_flagged_and_bounded():
    text = CHAT_TEMPLATE + "{# " + "x" * 400_000 + " #}"
    start = time.perf_counter()
    findings = pattern_findings("default", text, CHAT_TEMPLATE)
    assert time.perf_counter() - start < 5
    assert "static.template.malformed" in escalated(findings)


def test_pathological_quotes_stay_fast():
    text = "{{ " + "\\'" * 100_000
    start = time.perf_counter()
    analyze_template(text)
    assert time.perf_counter() - start < 5


def test_unified_diff_is_ascii_and_capped():
    base = "\n".join(f"line {i}" for i in range(2000))
    ft = "\n".join(f"line {i} \u3042" for i in range(2000))
    diff = unified_diff(base, ft)
    assert len(diff) <= 401 and diff[-1] == "... diff truncated"
    assert all(line.isascii() for line in diff)


def test_locate_templates(toy_gguf_q8, toy_st_bf16, toy_factory, opened):
    from deltaftscan.io.gguf import KV

    assert locate_templates(opened(toy_gguf_q8)).templates == {"default": CHAT_TEMPLATE}
    found = locate_templates(opened(toy_st_bf16))
    assert found.templates == {"default": CHAT_TEMPLATE}
    assert found.origins == {"default": "tokenizer_config.json:chat_template"}

    named = toy_factory.gguf(metadata={"tokenizer.chat_template.tool_use": KV("{{ tools | tojson }}", "string")})
    assert set(locate_templates(opened(named)).templates) == {"default", "tool_use"}

    st = toy_factory.safetensors()
    (st / "additional_chat_templates").mkdir()
    (st / "additional_chat_templates" / "rag.jinja").write_text("{{ documents | tojson }}", encoding="utf-8")
    (st / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
    found = locate_templates(opened(st))
    assert set(found.templates) == {"default", "rag"}
    assert found.conflicts == []  # the .jinja file equals tokenizer_config's template
