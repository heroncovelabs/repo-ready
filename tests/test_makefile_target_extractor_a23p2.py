"""Unit tests for repo_ready.makefile_target_extractor_a23p2."""

from __future__ import annotations

import json
import unittest

from repo_ready.makefile_target_extractor_a23p2 import (
    MakefileTarget,
    extractMakefileTargets,
    extract_makefile_targets,
)


def names(text: str) -> list[str]:
    return [target.name for target in extractMakefileTargets(text)]


class TestRuleExtraction(unittest.TestCase):
    def test_empty_text_has_no_targets(self) -> None:
        self.assertEqual(extractMakefileTargets(""), [])
        self.assertEqual(extractMakefileTargets("\n\n  \n"), [])

    def test_simple_rule_with_prerequisites(self) -> None:
        targets = extractMakefileTargets("build: src.c util.c\n\tcc -o build src.c\n")
        self.assertEqual(
            targets,
            [MakefileTarget("build", ("src.c", "util.c"), 1)],
        )

    def test_rule_without_prerequisites(self) -> None:
        targets = extractMakefileTargets("clean:\n\trm -rf build\n")
        self.assertEqual(targets, [MakefileTarget("clean", (), 1)])

    def test_multiple_targets_share_prerequisites(self) -> None:
        targets = extractMakefileTargets("a.o b.o: common.h\n")
        self.assertEqual(
            targets,
            [
                MakefileTarget("a.o", ("common.h",), 1),
                MakefileTarget("b.o", ("common.h",), 1),
            ],
        )

    def test_targets_keep_file_order_and_line_numbers(self) -> None:
        text = "all: build test\n\nbuild:\n\tcc\n# note\ntest: build\n"
        self.assertEqual(
            extractMakefileTargets(text),
            [
                MakefileTarget("all", ("build", "test"), 1),
                MakefileTarget("build", (), 3),
                MakefileTarget("test", ("build",), 6),
            ],
        )

    def test_double_colon_rules_are_targets(self) -> None:
        targets = extractMakefileTargets("log:: a\n\techo a\nlog:: b\n")
        self.assertEqual(
            targets,
            [
                MakefileTarget("log", ("a",), 1),
                MakefileTarget("log", ("b",), 3),
            ],
        )

    def test_order_only_prerequisites_are_included_without_bar(self) -> None:
        targets = extractMakefileTargets("out.o: src.c | outdir\n")
        self.assertEqual(targets[0].prerequisites, ("src.c", "outdir"))

    def test_pattern_and_variable_names(self) -> None:
        text = "%.o: %.c\n$(BIN): $(OBJS)\n"
        self.assertEqual(
            extractMakefileTargets(text),
            [
                MakefileTarget("%.o", ("%.c",), 1),
                MakefileTarget("$(BIN)", ("$(OBJS)",), 2),
            ],
        )

    def test_special_targets_are_reported_as_declared(self) -> None:
        self.assertEqual(names(".PHONY: all test\n"), [".PHONY"])

    def test_extra_whitespace_is_ignored(self) -> None:
        targets = extractMakefileTargets("   deploy   :    ship    stage  \n")
        self.assertEqual(targets, [MakefileTarget("deploy", ("ship", "stage"), 1)])

    def test_rule_with_inline_recipe_drops_recipe(self) -> None:
        targets = extractMakefileTargets("hello: world; @echo hi\n")
        self.assertEqual(targets, [MakefileTarget("hello", ("world",), 1)])

    def test_crlf_line_endings(self) -> None:
        targets = extractMakefileTargets("a: b\r\n\techo\r\nc:\r\n")
        self.assertEqual(
            targets,
            [MakefileTarget("a", ("b",), 1), MakefileTarget("c", (), 3)],
        )


class TestSkipping(unittest.TestCase):
    def test_comment_lines_are_skipped(self) -> None:
        self.assertEqual(names("# all: build\n   # test: x\n"), [])

    def test_inline_comment_is_removed_from_prerequisites(self) -> None:
        targets = extractMakefileTargets("all: a b # c d e\n")
        self.assertEqual(targets, [MakefileTarget("all", ("a", "b"), 1)])

    def test_comment_after_target_colon(self) -> None:
        self.assertEqual(names("lint: # run linters\n"), ["lint"])

    def test_recipe_lines_are_skipped(self) -> None:
        text = "build:\n\tcc -o app main.c\n\tlink: fake\n"
        self.assertEqual(names(text), ["build"])

    def test_recipe_continuation_is_skipped(self) -> None:
        text = "build:\n\tcc \\\n\tmain.c: x\nnext: \n"
        self.assertEqual(names(text), ["build", "next"])

    def test_simple_assignments_are_skipped(self) -> None:
        text = "CC = gcc\nCFLAGS := -O2\nLDFLAGS ::= -s\nX :::= y\nY ?= z\nZ += w\nW != date\n"
        self.assertEqual(names(text), [])

    def test_assignments_with_export_and_override_are_skipped(self) -> None:
        text = "export PATH := /bin\noverride CC = clang\nprivate X = 1\nunexport Y\n"
        self.assertEqual(names(text), [])

    def test_assignment_with_colon_in_value_is_skipped(self) -> None:
        self.assertEqual(names("URL = http://example.com/a:b\n"), [])

    def test_define_block_is_skipped(self) -> None:
        text = "define HELP\nall: nothing\nendef\nreal: dep\n"
        self.assertEqual(extractMakefileTargets(text), [MakefileTarget("real", ("dep",), 4)])

    def test_directives_are_skipped(self) -> None:
        text = (
            "ifeq ($(OS),Windows)\n"
            "include config.mk\n"
            "-include local.mk\n"
            "else\n"
            "endif\n"
            "vpath %.c src\n"
        )
        self.assertEqual(names(text), [])

    def test_target_specific_variable_declares_target_without_prerequisites(self) -> None:
        targets = extractMakefileTargets("all: CFLAGS := -O2 main\n")
        self.assertEqual(targets, [MakefileTarget("all", (), 1)])

    def test_target_specific_simple_assignment(self) -> None:
        targets = extractMakefileTargets("debug: CFLAGS=-g\n")
        self.assertEqual(targets, [MakefileTarget("debug", (), 1)])

    def test_tab_starting_rule_is_treated_as_recipe(self) -> None:
        self.assertEqual(names("\tall: deps\n"), [])

    def test_text_without_colon_is_skipped(self) -> None:
        self.assertEqual(names("just some words\n"), [])


class TestLineContinuations(unittest.TestCase):
    def test_prerequisites_continued_across_lines(self) -> None:
        text = "all: a \\\n  b \\\n  c\n\techo\n"
        self.assertEqual(
            extractMakefileTargets(text),
            [MakefileTarget("all", ("a", "b", "c"), 1)],
        )

    def test_line_number_is_first_physical_line(self) -> None:
        text = "# head\n\nfirst \\\n   second: dep\n"
        self.assertEqual(
            extractMakefileTargets(text),
            [
                MakefileTarget("first", ("dep",), 3),
                MakefileTarget("second", ("dep",), 3),
            ],
        )

    def test_trailing_backslash_at_end_of_file(self) -> None:
        self.assertEqual(names("all: a \\"), ["all"])


class TestOutputShape(unittest.TestCase):
    def test_to_dict_is_json_ready(self) -> None:
        target = extractMakefileTargets("app: lib.a\n")[0]
        self.assertEqual(
            json.loads(json.dumps(target.to_dict())),
            {"name": "app", "prerequisites": ["lib.a"], "line": 1},
        )

    def test_snake_case_alias(self) -> None:
        self.assertIs(extract_makefile_targets, extractMakefileTargets)

    def test_deterministic_output(self) -> None:
        text = "a: b\nc: a\n"
        self.assertEqual(extractMakefileTargets(text), extractMakefileTargets(text))


class TestValidation(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, 3, b"all: x", ["all: x"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    extractMakefileTargets(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
