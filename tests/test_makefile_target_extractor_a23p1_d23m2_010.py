"""Unit tests for repo_ready.makefile_target_extractor_a23p1_d23m2_010."""

from __future__ import annotations

import unittest

from repo_ready.makefile_target_extractor_a23p1_d23m2_010 import (
    MakefileTarget,
    extract_makefile_targets,
    extractMakefileTargets,
)


def pairs(text: str) -> list[tuple[str, tuple[str, ...]]]:
    return [(t.name, t.prerequisites) for t in extract_makefile_targets(text)]


class TestHappyPaths(unittest.TestCase):
    def test_empty_text_has_no_targets(self) -> None:
        self.assertEqual(extract_makefile_targets(""), [])
        self.assertEqual(extract_makefile_targets("\n\n"), [])

    def test_simple_rule_with_prerequisites(self) -> None:
        self.assertEqual(
            extract_makefile_targets("all: build test\n"),
            [MakefileTarget("all", ("build", "test"), 1)],
        )

    def test_rule_without_prerequisites(self) -> None:
        self.assertEqual(
            extract_makefile_targets("clean:\n"),
            [MakefileTarget("clean", (), 1)],
        )

    def test_declaration_order_and_line_numbers_are_kept(self) -> None:
        text = "\n\nfirst: a\n\nsecond:\n"
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget("first", ("a",), 3),
                MakefileTarget("second", (), 5),
            ],
        )

    def test_multiple_targets_on_one_line_share_prerequisites(self) -> None:
        self.assertEqual(
            pairs("a b: c\n"),
            [("a", ("c",)), ("b", ("c",))],
        )
        self.assertEqual(extract_makefile_targets("a b: c\n")[0].line, 1)
        self.assertEqual(extract_makefile_targets("a b: c\n")[1].line, 1)

    def test_double_colon_rule(self) -> None:
        self.assertEqual(pairs("a:: b\n"), [("a", ("b",))])

    def test_order_only_marker_is_dropped(self) -> None:
        self.assertEqual(pairs("out: src | dir\n"), [("out", ("src", "dir"))])

    def test_inline_recipe_after_semicolon_is_dropped(self) -> None:
        self.assertEqual(pairs("all: dep ; echo hi\n"), [("all", ("dep",))])

    def test_pattern_rule_is_a_target(self) -> None:
        self.assertEqual(pairs("%.o: %.c\n"), [("%.o", ("%.c",))])

    def test_special_target_is_returned(self) -> None:
        self.assertEqual(
            pairs(".PHONY: all clean\n"),
            [(".PHONY", ("all", "clean"))],
        )

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(pairs("a: b\r\nc:\r\n"), [("a", ("b",)), ("c", ())])

    def test_last_line_without_newline(self) -> None:
        self.assertEqual(pairs("a: b"), [("a", ("b",))])

    def test_camel_case_alias_is_same_function(self) -> None:
        self.assertIs(extractMakefileTargets, extract_makefile_targets)

    def test_to_dict_is_json_ready(self) -> None:
        target = extract_makefile_targets("all: a b\n")[0]
        self.assertEqual(
            target.to_dict(),
            {"name": "all", "prerequisites": ["a", "b"], "line": 1},
        )


class TestSkipping(unittest.TestCase):
    def test_comment_lines_are_skipped(self) -> None:
        self.assertEqual(pairs("# just a note: here\n"), [])

    def test_trailing_comment_is_removed_from_prerequisites(self) -> None:
        self.assertEqual(pairs("all: dep # trailing: words\n"), [("all", ("dep",))])

    def test_escaped_hash_is_kept_as_literal(self) -> None:
        self.assertEqual(pairs("all: a\\#b\n"), [("all", ("a#b",))])

    def test_recipe_lines_are_skipped(self) -> None:
        text = "all:\n\techo build: step\n\tgcc -o x y\n"
        self.assertEqual(pairs(text), [("all", ())])

    def test_recipe_continuation_is_skipped(self) -> None:
        text = "all:\n\tgcc \\\n\t  -o x: y\nnext: dep\n"
        self.assertEqual(pairs(text), [("all", ()), ("next", ("dep",))])

    def test_plain_assignments_are_skipped(self) -> None:
        text = (
            "CC = gcc\n"
            "CFLAGS := -O2\n"
            "X ::= y\n"
            "Y ?= z\n"
            "Z += w\n"
            "W != date\n"
            "export FOO=1\n"
            "override BAR = 2\n"
        )
        self.assertEqual(extract_makefile_targets(text), [])

    def test_assignment_value_containing_colon_is_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets("URL = http://x\n"), [])

    def test_target_specific_variable_keeps_target_without_prerequisites(self) -> None:
        self.assertEqual(
            pairs("debug: CFLAGS = -g\n"),
            [("debug", ())],
        )

    def test_directives_are_skipped(self) -> None:
        text = (
            "include common.mk\n"
            "-include local.mk\n"
            "ifeq ($(A),b:c)\n"
            "endif\n"
            "vpath %.c src\n"
        )
        self.assertEqual(extract_makefile_targets(text), [])

    def test_line_without_colon_is_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets("just words\n"), [])

    def test_blank_and_whitespace_lines_are_skipped(self) -> None:
        self.assertEqual(pairs("   \n\na:\n  \n"), [("a", ())])

    def test_rule_split_across_lines_by_backslash(self) -> None:
        self.assertEqual(
            extract_makefile_targets("all: a \\\n  b\n"),
            [MakefileTarget("all", ("a", "b"), 1)],
        )


class TestEdgeCases(unittest.TestCase):
    def test_comment_only_at_start_of_line(self) -> None:
        self.assertEqual(pairs("#all: x\n"), [])

    def test_extra_whitespace_around_colon(self) -> None:
        self.assertEqual(pairs("  a   :   b   c  \n"), [("a", ("b", "c"))])

    def test_target_with_dots_and_dashes(self) -> None:
        self.assertEqual(pairs("build-app.v2: src.c\n"), [("build-app.v2", ("src.c",))])

    def test_duplicate_targets_are_both_reported(self) -> None:
        self.assertEqual(pairs("a: x\na: y\n"), [("a", ("x",)), ("a", ("y",))])

    def test_colon_without_target_name_gives_no_targets(self) -> None:
        self.assertEqual(extract_makefile_targets(": dep\n"), [])


class TestErrors(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, b"all: x", 3, ["all: x"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    extract_makefile_targets(bad)  # type: ignore[arg-type]

    def test_nul_character_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            extract_makefile_targets("all: a\x00b\n")

    def test_error_message_does_not_repeat_input(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            extract_makefile_targets(42)  # type: ignore[arg-type]
        self.assertIn("int", str(ctx.exception))
        self.assertNotIn("42", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
