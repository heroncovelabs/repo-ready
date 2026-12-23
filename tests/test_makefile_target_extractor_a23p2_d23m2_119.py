"""Unit tests for repo_ready.makefile_target_extractor_a23p2_d23m2_119."""

from __future__ import annotations

import unittest

from repo_ready.makefile_target_extractor_a23p2_d23m2_119 import (
    MakefileTarget,
    extract_makefile_targets,
    extractMakefileTargets,
)


def names(targets: list[MakefileTarget]) -> list[str]:
    return [target.name for target in targets]


class TestHappyPaths(unittest.TestCase):
    def test_empty_text_has_no_targets(self) -> None:
        self.assertEqual(extract_makefile_targets(""), [])

    def test_single_rule_without_prerequisites(self) -> None:
        self.assertEqual(
            extract_makefile_targets("clean:\n"),
            [MakefileTarget("clean", (), (), 1)],
        )

    def test_prerequisites_are_listed_in_order(self) -> None:
        result = extract_makefile_targets("all: build test lint\n")
        self.assertEqual(result, [MakefileTarget("all", ("build", "test", "lint"), (), 1)])

    def test_multiple_targets_on_one_line_share_prerequisites(self) -> None:
        result = extract_makefile_targets("a b: c\n")
        self.assertEqual(
            result,
            [
                MakefileTarget("a", ("c",), (), 1),
                MakefileTarget("b", ("c",), (), 1),
            ],
        )

    def test_order_only_prerequisites_after_pipe(self) -> None:
        result = extract_makefile_targets("out: src | dir1 dir2\n")
        self.assertEqual(result, [MakefileTarget("out", ("src",), ("dir1", "dir2"), 1)])

    def test_double_colon_rule(self) -> None:
        result = extract_makefile_targets("all:: x\n")
        self.assertEqual(result, [MakefileTarget("all", ("x",), (), 1)])

    def test_pipe_without_normal_prerequisites(self) -> None:
        result = extract_makefile_targets("out: | dir\n")
        self.assertEqual(result, [MakefileTarget("out", (), ("dir",), 1)])

    def test_targets_keep_file_order_and_line_numbers(self) -> None:
        text = "first: a\nsecond: b\nthird:\n"
        result = extract_makefile_targets(text)
        self.assertEqual(names(result), ["first", "second", "third"])
        self.assertEqual([target.line for target in result], [1, 2, 3])

    def test_path_and_pattern_names_are_verbatim(self) -> None:
        result = extract_makefile_targets("build/app: $(OBJS) src/main.c\n%.o: %.c\n")
        self.assertEqual(
            result,
            [
                MakefileTarget("build/app", ("$(OBJS)", "src/main.c"), (), 1),
                MakefileTarget("%.o", ("%.c",), (), 2),
            ],
        )

    def test_camel_case_alias_is_the_same_function(self) -> None:
        self.assertIs(extractMakefileTargets, extract_makefile_targets)

    def test_to_dict_is_json_ready(self) -> None:
        target = MakefileTarget("out", ("src",), ("dir",), 4)
        self.assertEqual(
            target.to_dict(),
            {"name": "out", "prerequisites": ["src"], "order_only": ["dir"], "line": 4},
        )


class TestSkipping(unittest.TestCase):
    def test_comment_only_lines_are_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets("# just a comment\n# all: x\n"), [])

    def test_trailing_comment_is_removed_from_prerequisites(self) -> None:
        result = extract_makefile_targets("all: build # not a prereq\n")
        self.assertEqual(result, [MakefileTarget("all", ("build",), (), 1)])

    def test_escaped_hash_does_not_start_a_comment(self) -> None:
        result = extract_makefile_targets("all: a\\#b\n")
        self.assertEqual(result, [MakefileTarget("all", ("a\\#b",), (), 1)])

    def test_recipe_lines_are_skipped(self) -> None:
        text = "all: build\n\techo all: not-a-target\n\tcc -o app: x.c\n"
        self.assertEqual(extract_makefile_targets(text), [MakefileTarget("all", ("build",), (), 1)])

    def test_text_after_semicolon_is_a_recipe(self) -> None:
        result = extract_makefile_targets("all: build ; echo done\n")
        self.assertEqual(result, [MakefileTarget("all", ("build",), (), 1)])

    def test_simple_assignments_are_skipped(self) -> None:
        text = "CC = gcc\nCFLAGS := -O2\nLDFLAGS ::= -s\nFLAGS ?= -g\nLIBS += -lm\nSHELL != echo\n"
        self.assertEqual(extract_makefile_targets(text), [])

    def test_assignment_with_colon_in_value_is_not_a_rule(self) -> None:
        self.assertEqual(extract_makefile_targets("URL = http://example.com\n"), [])

    def test_target_specific_variable_is_not_a_target(self) -> None:
        self.assertEqual(extract_makefile_targets("all: CFLAGS = -O2\n"), [])

    def test_target_specific_assignment_keeps_other_rules(self) -> None:
        text = "all: CFLAGS = -O2\nbuild: src\n"
        self.assertEqual(names(extract_makefile_targets(text)), ["build"])

    def test_directives_are_skipped(self) -> None:
        text = (
            "include common.mk\n"
            "-include local.mk\n"
            "ifeq ($(X),1)\n"
            "export PATH\n"
            "endif\n"
            "build: src\n"
        )
        self.assertEqual(names(extract_makefile_targets(text)), ["build"])

    def test_blank_and_whitespace_lines_are_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets("\n   \n\t\n"), [])

    def test_line_without_colon_is_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets("just some words\n"), [])

    def test_line_with_colon_but_no_name_is_skipped(self) -> None:
        self.assertEqual(extract_makefile_targets(": x\n"), [])


class TestContinuationsAndLines(unittest.TestCase):
    def test_backslash_continuation_joins_prerequisites(self) -> None:
        text = "all: a \\\n  b c\n"
        result = extract_makefile_targets(text)
        self.assertEqual(result, [MakefileTarget("all", ("a", "b", "c"), (), 1)])

    def test_continued_line_reports_its_first_line_number(self) -> None:
        text = "x = 1\nall: a \\\n  b\nlast: z\n"
        result = extract_makefile_targets(text)
        self.assertEqual(result, [
            MakefileTarget("all", ("a", "b"), (), 2),
            MakefileTarget("last", ("z",), (), 4),
        ])

    def test_crlf_line_endings(self) -> None:
        result = extract_makefile_targets("one: a\r\ntwo: b\r\n")
        self.assertEqual(names(result), ["one", "two"])
        self.assertEqual([target.line for target in result], [1, 2])

    def test_dangling_continuation_at_end_still_yields_rule(self) -> None:
        result = extract_makefile_targets("all: a \\")
        self.assertEqual(result, [MakefileTarget("all", ("a",), (), 1)])


class TestErrors(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(b"all: x\n")  # type: ignore[arg-type]

    def test_list_of_lines_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(["all: x"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
