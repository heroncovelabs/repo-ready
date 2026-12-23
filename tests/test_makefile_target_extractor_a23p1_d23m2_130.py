"""Unit tests for repo_ready.makefile_target_extractor_a23p1_d23m2_130."""

from __future__ import annotations

import unittest

from repo_ready.makefile_target_extractor_a23p1_d23m2_130 import (
    MakefileTarget,
    extractMakefileTargets,
    extract_makefile_targets,
)


def pairs(text: str) -> list[tuple[str, tuple[str, ...], int]]:
    return [(t.name, t.prerequisites, t.line) for t in extractMakefileTargets(text)]


class TestHappyPaths(unittest.TestCase):
    def test_empty_text_has_no_targets(self) -> None:
        self.assertEqual(extractMakefileTargets(""), [])

    def test_simple_rule_with_prerequisites(self) -> None:
        text = "all: build test\n"
        self.assertEqual(pairs(text), [("all", ("build", "test"), 1)])

    def test_rule_without_prerequisites(self) -> None:
        self.assertEqual(pairs("clean:\n"), [("clean", (), 1)])

    def test_recipe_lines_are_skipped(self) -> None:
        text = "build: src\n\t$(CC) -o app src\n\techo done\n"
        self.assertEqual(pairs(text), [("build", ("src",), 1)])

    def test_multiple_targets_share_prerequisites(self) -> None:
        text = "a b: c d\n"
        self.assertEqual(
            pairs(text),
            [("a", ("c", "d"), 1), ("b", ("c", "d"), 1)],
        )

    def test_double_colon_rule(self) -> None:
        text = "all:: one\n"
        self.assertEqual(pairs(text), [("all", ("one",), 1)])

    def test_order_only_prerequisites_are_listed_without_pipe(self) -> None:
        text = "out.o: src.c | build\n"
        self.assertEqual(pairs(text), [("out.o", ("src.c", "build"), 1)])

    def test_inline_recipe_after_semicolon_is_ignored(self) -> None:
        text = "hello: world; echo hi\n"
        self.assertEqual(pairs(text), [("hello", ("world",), 1)])

    def test_targets_keep_file_order_and_line_numbers(self) -> None:
        text = "first:\n\techo 1\n\nsecond: first\n\techo 2\nthird:\n"
        self.assertEqual(
            pairs(text),
            [("first", (), 1), ("second", ("first",), 4), ("third", (), 6)],
        )

    def test_snake_case_alias_is_same_function(self) -> None:
        self.assertIs(extract_makefile_targets, extractMakefileTargets)

    def test_to_dict_is_json_ready(self) -> None:
        target = MakefileTarget("build", ("src", "lib"), 7)
        self.assertEqual(
            target.to_dict(),
            {"name": "build", "prerequisites": ["src", "lib"], "line": 7},
        )

    def test_result_is_list_of_makefile_targets(self) -> None:
        result = extractMakefileTargets("x: y\n")
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], MakefileTarget)


class TestSkipping(unittest.TestCase):
    def test_comment_lines_are_skipped(self) -> None:
        text = "# top comment\nall: build # trailing comment\n# another\n"
        self.assertEqual(pairs(text), [("all", ("build",), 2)])

    def test_escaped_hash_is_not_a_comment(self) -> None:
        text = "file\\#name: dep\n"
        self.assertEqual(pairs(text), [("file\\#name", ("dep",), 1)])

    def test_variable_assignments_are_skipped(self) -> None:
        text = (
            "CC = gcc\n"
            "CFLAGS := -O2\n"
            "LDFLAGS ::= -s\n"
            "DEBUG ?= 0\n"
            "SRC += extra.c\n"
            "HOST != uname\n"
            "export PATH = /bin\n"
            "override FOO := bar\n"
        )
        self.assertEqual(pairs(text), [])

    def test_target_specific_assignment_is_not_a_rule(self) -> None:
        text = "all: CFLAGS := -g\napp: LDFLAGS = -s\n"
        self.assertEqual(pairs(text), [])

    def test_directives_are_skipped(self) -> None:
        text = (
            "ifeq ($(DEBUG),1)\n"
            "else\n"
            "endif\n"
            "include common.mk\n"
            "-include local.mk\n"
            "vpath %.c src\n"
            "real: dep\n"
        )
        self.assertEqual(pairs(text), [("real", ("dep",), 7)])

    def test_define_body_is_skipped(self) -> None:
        text = (
            "define HELP\n"
            "fake: target\n"
            "endef\n"
            "real: dep\n"
        )
        self.assertEqual(pairs(text), [("real", ("dep",), 4)])

    def test_recipe_colon_line_with_tab_is_skipped(self) -> None:
        text = "run:\n\techo a: b\n"
        self.assertEqual(pairs(text), [("run", (), 1)])

    def test_line_without_colon_is_skipped(self) -> None:
        self.assertEqual(pairs("just some words\n"), [])

    def test_blank_lines_are_skipped(self) -> None:
        self.assertEqual(pairs("\n\n   \n"), [])


class TestLineHandling(unittest.TestCase):
    def test_continuation_joins_prerequisites(self) -> None:
        text = "all: one \\\n  two \\\n  three\n"
        self.assertEqual(pairs(text), [("all", ("one", "two", "three"), 1)])

    def test_continuation_reports_first_physical_line(self) -> None:
        text = "x:\n\techo\nall: a \\\n b\n"
        self.assertEqual(pairs(text), [("x", (), 1), ("all", ("a", "b"), 3)])

    def test_crlf_line_endings(self) -> None:
        text = "first: a\r\n\techo\r\nsecond: b\r\n"
        self.assertEqual(
            pairs(text),
            [("first", ("a",), 1), ("second", ("b",), 3)],
        )

    def test_bare_cr_line_endings(self) -> None:
        self.assertEqual(pairs("a: b\rc:\r"), [("a", ("b",), 1), ("c", (), 2)])


class TestErrors(unittest.TestCase):
    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            extractMakefileTargets(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extractMakefileTargets(["all: x"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extractMakefileTargets(b"all: x")  # type: ignore[arg-type]

    def test_rule_without_target_name_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            extractMakefileTargets("ok: a\n: orphan\n")
        self.assertIn("line 2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
