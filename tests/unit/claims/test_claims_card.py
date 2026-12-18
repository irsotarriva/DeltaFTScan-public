from __future__ import annotations

import time

from deltaftscan.claims import card as card_mod
from deltaftscan.claims.card import parse_card, safe_yaml


def test_front_matter_and_body_are_split():
    card = parse_card("---\nbase_model: a/b-1\ntags:\n- x\n---\n# Title\n\nBody text.\n")
    assert card.front_matter == {"base_model": "a/b-1", "tags": ["x"]}
    assert card.front_matter_raw == "base_model: a/b-1\ntags:\n- x"
    assert card.body.startswith("# Title")
    assert card.prose == ["# Title", "Body text."]
    assert card.warnings == []


def test_no_front_matter():
    card = parse_card("# Title\n\nText\n")
    assert card.front_matter == {}
    assert card.body == "# Title\n\nText\n"


def test_none_and_non_text_input():
    assert parse_card(None).warnings == ["no model card"]
    assert parse_card(b"bytes").warnings == ["model card is not text, ignored"]  # type: ignore[arg-type]


def test_crlf_and_bom_are_normalised():
    card = parse_card("﻿---\r\nlicense: mit\r\n---\r\nHello.\r\n")
    assert card.front_matter == {"license": "mit"}
    assert card.prose == ["Hello."]


def test_malformed_yaml_gives_warning_and_empty_dict():
    card = parse_card('---\ntags: [a, "b\nlicense: mit\n---\nBody.\n')
    assert card.front_matter == {}
    assert len(card.warnings) == 1 and "front matter" in card.warnings[0]
    assert card.prose == ["Body."]


def test_front_matter_that_is_not_a_mapping():
    card = parse_card("---\n- a\n- b\n---\nBody.\n")
    assert card.front_matter == {}
    assert card.warnings == ["front matter: not a mapping, ignored"]


def test_front_matter_only_at_the_very_start():
    card = parse_card("# Title\n\n---\nbase_model: evil/model-1\n---\n\nText.\n")
    assert card.front_matter == {}
    assert card.front_matter_raw == ""


def test_unclosed_front_matter_is_body_text():
    card = parse_card("---\nbase_model: a/b-1\n\n# Title\n")
    assert card.front_matter == {}
    assert any("no closing" in w for w in card.warnings)
    assert "# Title" in card.prose


def test_oversized_front_matter_is_not_parsed():
    big = "---\n" + "k: v\n" * (card_mod.MAX_FRONT_MATTER_CHARS // 5 + 10) + "---\nBody.\n"
    card = parse_card(big)
    assert card.front_matter == {}
    assert any("no closing" in w for w in card.warnings)


def test_python_tags_are_rejected():
    for doc in (
        "a: !!python/object/apply:os.system ['echo hi']",
        "a: !!python/name:os.system",
        "!!python/object:collections.OrderedDict {}",
    ):
        value, warning = safe_yaml(doc)
        assert value is None
        assert warning and "not valid safe YAML" in warning


def test_alias_bomb_is_rejected_quickly():
    lines = ['a0: &a0 ["x","x","x","x","x","x","x","x","x"]']
    for i in range(1, 12):
        refs = ",".join([f"*a{i - 1}"] * 9)
        lines.append(f"a{i}: &a{i} [{refs}]")
    start = time.perf_counter()
    value, warning = safe_yaml("\n".join(lines))
    assert time.perf_counter() - start < 1.0
    assert value is None
    assert warning and "aliases" in warning


def test_deeply_nested_yaml_does_not_raise():
    value, warning = safe_yaml("[" * 30_000)
    assert value is None and warning


def test_oversized_yaml_is_not_parsed():
    value, warning = safe_yaml("a: 1\n" * 20_000)
    assert value is None and "larger than" in warning


def test_long_lines_are_dropped():
    text = "Before.\n" + "x" * (card_mod.MAX_LINE_CHARS + 1) + "\nAfter.\n"
    card = parse_card(text)
    assert card.prose == ["Before.", "After."]
    assert any("longer than" in w for w in card.warnings)
    assert len(card.text) < 100


def test_total_size_cap():
    line = "word " * 100 + "\n"
    card = parse_card(line * (card_mod.MAX_CARD_CHARS // len(line) + 50))
    assert len(card.text) <= card_mod.MAX_CARD_CHARS
    assert any("rest ignored" in w for w in card.warnings)


def test_code_blocks_with_language():
    text = "Intro.\n\n```yaml\nmerge_method: linear\n```\n\n~~~Python title\nprint(1)\n~~~\n\n```\nplain\n```\n"
    card = parse_card(text)
    assert [(b.lang, b.text) for b in card.code_blocks] == [
        ("yaml", "merge_method: linear"),
        ("python", "print(1)"),
        ("", "plain"),
    ]
    assert card.prose == ["Intro."]  # code is not prose


def test_unclosed_fence_runs_to_the_end():
    card = parse_card("Text.\n\n```yaml\na: 1\nThis model is abliterated.\n")
    assert len(card.code_blocks) == 1
    assert card.prose == ["Text."]


def test_tables():
    text = "| Quant | PPL |\n|:--|--:|\n| Q8_0 | 9.1 |\n| Q4_K_M | 9.5 |\n\nAfter.\n"
    card = parse_card(text)
    assert len(card.tables) == 1
    table = card.tables[0]
    assert table.header == ["Quant", "PPL"]
    assert table.rows == [["Q8_0", "9.1"], ["Q4_K_M", "9.5"]]
    assert table.raw_rows == ["| Q8_0 | 9.1 |", "| Q4_K_M | 9.5 |"]
    assert card.prose == ["After."]


def test_table_without_outer_pipes_and_rule_is_not_a_table():
    card = parse_card("a | b\n--- | ---\n1 | 2\n\nA | B\n---\n")
    assert len(card.tables) == 1
    assert card.tables[0].rows == [["1", "2"]]


def test_images_markdown_and_html():
    text = 'See ![PPL plot](https://x.invalid/p.png "t") and <img src="k.png" alt="KLD">.\n'
    card = parse_card(text)
    assert [(i.alt, i.url) for i in card.images] == [
        ("PPL plot", "https://x.invalid/p.png"),
        ("KLD", "k.png"),
    ]
    assert all(i.raw in text for i in card.images)


def test_html_comments_are_not_prose():
    card = parse_card("Visible. <!-- hidden abliterated --> Also visible.\n\n<!-- open\nrest hidden\n")
    assert card.prose == ["Visible.", "Also visible."]
    assert any("HTML comment" in w for w in card.warnings)


def test_sentences_are_substrings_of_the_card():
    text = "# Head\n\nFirst sentence. Second one\nwraps here! Third?\n\n- item one\n- item two.\n"
    card = parse_card(text)
    sentences = card.sentences()
    assert sentences == [
        "# Head",
        "First sentence.",
        "Second one\nwraps here!",
        "Third?",
        "- item one",
        "- item two.",
    ]
    assert all(s in text for s in sentences)
