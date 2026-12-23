import unittest

from repo_ready.makefile_target_extractor_n23p1 import (
    MakefileTarget,
    extract_makefile_targets,
)


def names(text: str) -> list[str]:
    return [target.name for target in extract_makefile_targets(text)]


class TestHappyPaths(unittest.TestCase):
    def test_single_rule_with_prerequisites(self) -> None:
        result = extract_makefile_targets("build: src lib\n\techo hi\n")
        self.assertEqual(result, (MakefileTarget("build", ("src", "lib"), 1),))

    def test_rule_without_prerequisites(self) -> None:
        result = extract_makefile_targets("clean:\n\trm -rf out\n")
        self.assertEqual(result, (MakefileTarget("clean", (), 1),))

    def test_multiple_rules_in_file_order(self) -> None:
        text = "test: build\n\tpytest\n\nbuild:\n\tmake all\n"
        self.assertEqual(
            extract_makefile_targets(text),
            (
                MakefileTarget("test", ("build",), 1),
                MakefileTarget("build", (), 4),
            ),
        )

    def test_multiple_targets_share_prerequisites(self) -> None:
        result = extract_makefile_targets("a b: c\n")
        self.assertEqual(
            result,
            (MakefileTarget("a", ("c",), 1), MakefileTarget("b", ("c",), 1)),
        )

    def test_double_colon_rule(self) -> None:
        result = extract_makefile_targets("log:: src\n")
        self.assertEqual(result, (MakefileTarget("log", ("src",), 1),))

    def test_order_only_marker_removed_and_later_prereqs_kept(self) -> None:
        result = extract_makefile_targets("out: a | dir1 dir2\n")
        self.assertEqual(result[0].prerequisites, ("a", "dir1", "dir2"))

    def test_inline_recipe_after_semicolon_is_dropped(self) -> None:
        result = extract_makefile_targets("hello: world ; echo hi\n")
        self.assertEqual(result, (MakefileTarget("hello", ("world",), 1),))

    def test_pattern_rule_is_reported(self) -> None:
        result = extract_makefile_targets("%.o: %.c\n\t$(CC) -c $<\n")
        self.assertEqual(result, (MakefileTarget("%.o", ("%.c",), 1),))

    def test_path_style_target_names(self) -> None:
        result = extract_makefile_targets("build/app.bin: build/obj.o\n")
        self.assertEqual(result[0].name, "build/app.bin")
        self.assertEqual(result[0].prerequisites, ("build/obj.o",))

    def test_variable_reference_in_target_name(self) -> None:
        self.assertEqual(names("$(BIN): main.c\n"), ["$(BIN)"])

    def test_leading_whitespace_on_rule_line_is_allowed(self) -> None:
        self.assertEqual(names("   spaced: a\n"), ["spaced"])

    def test_crlf_line_endings(self) -> None:
        text = "one: a\r\n\techo\r\ntwo:\r\n"
        self.assertEqual(names(text), ["one", "two"])

    def test_empty_text_yields_nothing(self) -> None:
        self.assertEqual(extract_makefile_targets(""), ())

    def test_result_is_tuple_of_frozen_records(self) -> None:
        result = extract_makefile_targets("a: b\n")
        self.assertIsInstance(result, tuple)
        with self.assertRaises(AttributeError):
            result[0].name = "x"  # type: ignore[misc]

    def test_deterministic_across_calls(self) -> None:
        text = "x: y\n\nz: x\n"
        self.assertEqual(extract_makefile_targets(text), extract_makefile_targets(text))


class TestSkipping(unittest.TestCase):
    def test_comment_lines_are_ignored(self) -> None:
        self.assertEqual(names("# all: nope\n# build: x\n"), [])

    def test_trailing_comment_removed_from_prerequisites(self) -> None:
        result = extract_makefile_targets("app: lib # link step\n")
        self.assertEqual(result, (MakefileTarget("app", ("lib",), 1),))

    def test_escaped_hash_is_not_a_comment(self) -> None:
        result = extract_makefile_targets("a\\#b: c\n")
        self.assertEqual(result[0].name, "a#b")

    def test_recipe_lines_are_ignored(self) -> None:
        text = "run:\n\techo build: nope\n\t@echo a: b\n"
        self.assertEqual(names(text), ["run"])

    def test_recipe_line_with_colon_and_assignment_ignored(self) -> None:
        text = "run:\n\tFOO=1 make other: x\n"
        self.assertEqual(names(text), ["run"])

    def test_recipe_continuation_not_parsed_as_rule(self) -> None:
        text = "run:\n\tcc -o app \\\n\tlib: x\n"
        self.assertEqual(names(text), ["run"])

    def test_recursive_variable_assignment_skipped(self) -> None:
        self.assertEqual(names("SRC = main.c\n"), [])

    def test_simple_assignment_with_colon_equals_skipped(self) -> None:
        self.assertEqual(names("CC := gcc\n"), [])

    def test_double_colon_assignment_skipped(self) -> None:
        self.assertEqual(names("CC ::= gcc\n"), [])

    def test_conditional_assignment_skipped(self) -> None:
        self.assertEqual(names("DEBUG ?= 0\n"), [])

    def test_append_assignment_skipped(self) -> None:
        self.assertEqual(names("FLAGS += -O2\n"), [])

    def test_shell_assignment_skipped(self) -> None:
        self.assertEqual(names("NOW != date\n"), [])

    def test_export_and_override_assignments_skipped(self) -> None:
        text = "export PATH := /bin\noverride CFLAGS = -g\nexport HOME\n"
        self.assertEqual(names(text), [])

    def test_target_specific_variable_does_not_declare_rule(self) -> None:
        self.assertEqual(names("debug: CFLAGS = -g\n"), [])

    def test_target_specific_colon_assignment_does_not_declare_rule(self) -> None:
        self.assertEqual(names("debug: CFLAGS := -g\n"), [])

    def test_define_block_body_skipped(self) -> None:
        text = "define HELP\nbuild: nope\nendef\nreal: x\n"
        self.assertEqual(names(text), ["real"])

    def test_directives_skipped(self) -> None:
        text = (
            "include common.mk\n"
            "-include local.mk\n"
            "ifeq ($(X),1)\n"
            "fast: a\n"
            "else\n"
            "slow: b\n"
            "endif\n"
            "vpath %.c src\n"
        )
        self.assertEqual(names(text), ["fast", "slow"])

    def test_special_targets_skipped(self) -> None:
        text = ".PHONY: test build\n.DEFAULT_GOAL := all\nall: test\n"
        self.assertEqual(names(text), ["all"])

    def test_lowercase_dot_target_is_kept(self) -> None:
        self.assertEqual(names(".hidden: x\n"), [".hidden"])

    def test_blank_lines_ignored(self) -> None:
        self.assertEqual(names("\n\n   \n"), [])

    def test_line_without_colon_ignored(self) -> None:
        self.assertEqual(names("just some words\n"), [])

    def test_rule_with_no_target_names_ignored(self) -> None:
        self.assertEqual(names(": orphan\n"), [])


class TestContinuationsAndLines(unittest.TestCase):
    def test_backslash_continued_prerequisites(self) -> None:
        text = "app: a \\\n    b \\\n    c\n"
        result = extract_makefile_targets(text)
        self.assertEqual(result, (MakefileTarget("app", ("a", "b", "c"), 1),))

    def test_line_number_is_start_of_logical_line(self) -> None:
        text = "# header\n\nfirst: x\n\nsecond: \\\n  y\n"
        result = extract_makefile_targets(text)
        self.assertEqual(
            result,
            (
                MakefileTarget("first", ("x",), 3),
                MakefileTarget("second", ("y",), 5),
            ),
        )

    def test_trailing_backslash_at_eof_is_dropped(self) -> None:
        self.assertEqual(
            extract_makefile_targets("end: dep \\"),
            (MakefileTarget("end", ("dep",), 1),),
        )

    def test_duplicate_definitions_each_reported(self) -> None:
        text = "x: a\n\nx: b\n"
        self.assertEqual(
            extract_makefile_targets(text),
            (
                MakefileTarget("x", ("a",), 1),
                MakefileTarget("x", ("b",), 3),
            ),
        )

    def test_repeated_prerequisites_preserved(self) -> None:
        self.assertEqual(
            extract_makefile_targets("x: a a\n")[0].prerequisites, ("a", "a")
        )


class TestInvalidInput(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(b"all:\n")  # type: ignore[arg-type]

    def test_list_of_lines_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_targets(["all:"])  # type: ignore[arg-type]

    def test_nul_character_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            extract_makefile_targets("all:\x00 dep\n")


if __name__ == "__main__":
    unittest.main()
