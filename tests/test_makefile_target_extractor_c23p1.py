"""Tests for the Makefile target and prerequisite extractor."""

from __future__ import annotations

import pytest

from repo_ready.makefile_target_extractor_c23p1 import (
    MakefileTarget,
    extract_makefile_targets,
    extractMakefileTargets,
)


def _pairs(text: str) -> list[tuple[str, tuple[str, ...]]]:
    return [(t.name, t.prerequisites) for t in extract_makefile_targets(text)]


def test_simple_rule_with_prerequisites() -> None:
    assert _pairs("build: src lib\n") == [("build", ("src", "lib"))]


def test_rule_without_prerequisites() -> None:
    assert _pairs("clean:\n\trm -f x\n") == [("clean", ())]


def test_record_fields_and_line_numbers() -> None:
    text = "# header\n\nall: build\nbuild:\n"
    assert extract_makefile_targets(text) == [
        MakefileTarget("all", ("build",), 3),
        MakefileTarget("build", (), 4),
    ]


def test_multiple_targets_share_prerequisites() -> None:
    assert _pairs("a b: c\n") == [("a", ("c",)), ("b", ("c",))]


def test_double_colon_rule() -> None:
    assert _pairs("dup:: one\ndup:: two\n") == [
        ("dup", ("one",)),
        ("dup", ("two",)),
    ]


def test_pattern_rule_and_file_targets() -> None:
    assert _pairs("%.o: %.c\nbin/app: obj/main.o\n") == [
        ("%.o", ("%.c",)),
        ("bin/app", ("obj/main.o",)),
    ]


def test_special_target_is_reported() -> None:
    assert _pairs(".PHONY: test lint\n") == [(".PHONY", ("test", "lint"))]


def test_comments_are_skipped() -> None:
    text = "# whole line comment\n   # indented comment\nbuild: dep # trailing\n"
    assert _pairs(text) == [("build", ("dep",))]


def test_escaped_hash_is_not_a_comment() -> None:
    assert _pairs("out\\#x: dep # real comment\n") == [("out\\#x", ("dep",))]


def test_recipe_lines_are_skipped() -> None:
    text = "test: build\n\tpytest -q\n\techo a: b\n"
    assert _pairs(text) == [("test", ("build",))]


def test_recipe_line_that_looks_like_rule_is_skipped() -> None:
    assert _pairs("\tnotatarget: x\n") == []


def test_continued_recipe_is_skipped() -> None:
    text = "run:\n\techo one \\\nfake: nope\nnext: x\n"
    assert _pairs(text) == [("run", ()), ("next", ("x",))]


def test_variable_assignments_are_skipped() -> None:
    text = (
        "CC = gcc\n"
        "CFLAGS := -O2\n"
        "LDFLAGS ::= -s\n"
        "OPT ?= 1\n"
        "LIST += a\n"
        "BIN != which sh\n"
        "export PATH = /bin\n"
        "override DEBUG = 0\n"
        "private SECRET := x\n"
        "all: $(CC)\n"
    )
    assert _pairs(text) == [("all", ("$(CC)",))]


def test_target_specific_assignment_is_skipped() -> None:
    text = "app: CFLAGS = -g\napp2: X := 1\nreal: dep\n"
    assert _pairs(text) == [("real", ("dep",))]


def test_inline_recipe_after_semicolon_is_dropped() -> None:
    assert _pairs("hi: a b; echo x=1\n") == [("hi", ("a", "b"))]


def test_semicolon_before_assignment_text_is_not_assignment() -> None:
    assert _pairs("hi: ;x=1\n") == [("hi", ())]


def test_order_only_prerequisites_are_included_in_order() -> None:
    assert _pairs("out: a | dir b\n") == [("out", ("a", "dir", "b"))]


def test_line_continuation_joins_prerequisites() -> None:
    text = "all: one \\\n  two \\\n  three\n"
    assert extract_makefile_targets(text) == [
        MakefileTarget("all", ("one", "two", "three"), 1)
    ]


def test_define_block_is_skipped() -> None:
    text = "define BODY\nfake: nope\nendef\nreal: dep\n"
    assert _pairs(text) == [("real", ("dep",))]


def test_conditionals_and_includes_are_skipped() -> None:
    text = (
        "include common.mk\n"
        "-include local.mk\n"
        "ifeq ($(X),1)\n"
        "on: a\n"
        "else\n"
        "off: b\n"
        "endif\n"
    )
    assert _pairs(text) == [("on", ("a",)), ("off", ("b",))]


def test_directive_word_followed_by_colon_is_a_target() -> None:
    assert _pairs("include: a\n") == [("include", ("a",))]


def test_empty_and_blank_input() -> None:
    assert extract_makefile_targets("") == []
    assert extract_makefile_targets("\n\n   \n") == []


def test_only_comments_and_assignments() -> None:
    assert extract_makefile_targets("# nothing\nX = 1\n") == []


def test_leading_colon_line_without_name_is_skipped() -> None:
    assert _pairs(": dep\n") == []


def test_crlf_line_endings() -> None:
    assert _pairs("a: b\r\n\tcmd\r\nc:\r\n") == [("a", ("b",)), ("c", ())]


def test_output_is_deterministic() -> None:
    text = "b: x\na: y\nb: z\n"
    assert extract_makefile_targets(text) == extract_makefile_targets(text)
    assert [t.name for t in extract_makefile_targets(text)] == ["b", "a", "b"]


def test_camel_case_alias_matches() -> None:
    text = "all: x\n"
    assert extractMakefileTargets(text) == extract_makefile_targets(text)


def test_dataclass_is_frozen() -> None:
    target = MakefileTarget("a", (), 1)
    with pytest.raises(AttributeError):
        target.name = "b"  # type: ignore[misc]


@pytest.mark.parametrize("bad", [None, 1, b"a: b", ["a: b"], object()])
def test_non_string_input_raises_type_error(bad: object) -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        extract_makefile_targets(bad)  # type: ignore[arg-type]
