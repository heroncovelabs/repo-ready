"""Unit tests for repo_ready.makefile_target_extractor_s23p1."""

from __future__ import annotations

import unittest

from repo_ready.makefile_target_extractor_s23p1 import (
    MakefileTarget,
    extract_makefile_targets,
)


def summary(text: str) -> dict[str, tuple[str, ...]]:
    return {target.name: target.prerequisites for target in extract_makefile_targets(text)}


class TestHappyPaths(unittest.TestCase):
    def test_empty_text_has_no_targets(self) -> None:
        self.assertEqual(extract_makefile_targets(""), [])
        self.assertEqual(extract_makefile_targets("\n\n   \n"), [])

    def test_simple_makefile(self) -> None:
        text = (
            "# Build everything\n"
            "CC = gcc\n"
            ".PHONY: all clean\n"
            "\n"
            "all: app docs\n"
            "\n"
            "app: main.o util.o\n"
            "\t$(CC) -o $@ $^\n"
            "\n"
            "clean:\n"
            "\trm -f *.o app\n"
        )
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget(".PHONY", ("all", "clean"), (), 3),
                MakefileTarget("all", ("app", "docs"), (), 5),
                MakefileTarget("app", ("main.o", "util.o"), (), 7),
                MakefileTarget("clean", (), (), 10),
            ],
        )

    def test_multiple_targets_share_prerequisites(self) -> None:
        self.assertEqual(
            extract_makefile_targets("a b: c d\n"),
            [
                MakefileTarget("a", ("c", "d"), (), 1),
                MakefileTarget("b", ("c", "d"), (), 1),
            ],
        )

    def test_order_only_prerequisites(self) -> None:
        self.assertEqual(
            extract_makefile_targets("out/app: main.o | out\n"),
            [MakefileTarget("out/app", ("main.o",), ("out",), 1)],
        )

    def test_double_colon_rule(self) -> None:
        self.assertEqual(summary("log:: a\nlog:: b\n"), {"log": ("a", "b")})

    def test_static_pattern_rule_reports_prerequisite_patterns(self) -> None:
        self.assertEqual(summary("foo.o bar.o: %.o: %.c hdr.h\n"), {
            "foo.o": ("%.c", "hdr.h"),
            "bar.o": ("%.c", "hdr.h"),
        })

    def test_inline_recipe_is_ignored(self) -> None:
        self.assertEqual(summary("hello: dep ; echo a=b: c\n"), {"hello": ("dep",)})

    def test_variable_references_kept_whole(self) -> None:
        text = "app: $(OBJS:.c=.o) $(addprefix build/, a b) ${LIBS}\n"
        self.assertEqual(
            summary(text),
            {"app": ("$(OBJS:.c=.o)", "$(addprefix build/, a b)", "${LIBS}")},
        )

    def test_variable_reference_in_target(self) -> None:
        self.assertEqual(summary("$(BIN): $(OBJ)\n"), {"$(BIN)": ("$(OBJ)",)})


class TestSkipping(unittest.TestCase):
    def test_comments_are_stripped(self) -> None:
        text = "# all: nope\n  # indented: nope\nall: a # b c\n"
        self.assertEqual(summary(text), {"all": ("a",)})

    def test_escaped_hash_is_literal(self) -> None:
        self.assertEqual(summary("a\\#b: c\n"), {"a#b": ("c",)})

    def test_recipe_lines_are_skipped(self) -> None:
        text = "build: src\n\tgen: fake\n\tcp a b\n\n\t@echo x: y\n"
        self.assertEqual(summary(text), {"build": ("src",)})

    def test_variable_assignments_are_skipped(self) -> None:
        text = (
            "A = x: y\n"
            "B := c\n"
            "C ::= d\n"
            "D :::= e\n"
            "E ?= f\n"
            "F += g: h\n"
            "G != echo i:j\n"
            "H:=k\n"
            "target: dep\n"
        )
        self.assertEqual(summary(text), {"target": ("dep",)})

    def test_target_specific_variables_are_skipped(self) -> None:
        text = "debug: CFLAGS += -g\nrelease: CFLAGS := -O2\nrelease: app\n"
        self.assertEqual(summary(text), {"release": ("app",)})

    def test_directives_are_skipped(self) -> None:
        text = (
            "include common.mk\n"
            "-include local.mk\n"
            "export PATH\n"
            "export FOO = bar\n"
            "override CFLAGS += -Wall\n"
            "vpath %.c src\n"
            "ifeq ($(OS),Windows_NT)\n"
            "win: a\n"
            "else\n"
            "unix: b\n"
            "endif\n"
        )
        self.assertEqual(summary(text), {"win": ("a",), "unix": ("b",)})

    def test_define_blocks_are_skipped(self) -> None:
        text = (
            "define RULE\n"
            "inner: dep\n"
            "\techo hi\n"
            "endef\n"
            "export define OTHER\n"
            "define NESTED\n"
            "x: y\n"
            "endef\n"
            "z: w\n"
            "endef\n"
            "real: thing\n"
        )
        self.assertEqual(summary(text), {"real": ("thing",)})

    def test_bare_expansion_line_is_skipped(self) -> None:
        self.assertEqual(summary("$(eval $(call RULE,x))\nall: x\n"), {"all": ("x",)})


class TestEdgeCases(unittest.TestCase):
    def test_line_continuations_are_joined(self) -> None:
        text = "all: a \\\n    b \\\n\tc\nnext: d\n"
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget("all", ("a", "b", "c"), (), 1),
                MakefileTarget("next", ("d",), (), 4),
            ],
        )

    def test_continued_recipe_is_skipped(self) -> None:
        text = "all: a\n\techo one \\\nfake: target\nreal: b\n"
        self.assertEqual(summary(text), {"all": ("a",), "real": ("b",)})

    def test_continued_comment_is_skipped(self) -> None:
        self.assertEqual(summary("# note \\\nhidden: x\nshown: y\n"), {"shown": ("y",)})

    def test_trailing_backslash_on_last_line(self) -> None:
        self.assertEqual(summary("all: a \\"), {"all": ("a",)})

    def test_escaped_backslash_does_not_continue(self) -> None:
        self.assertEqual(summary("a: b\\\\\nc: d\n"), {"a": ("b\\\\",), "c": ("d",)})

    def test_repeated_target_merges_prerequisites(self) -> None:
        text = "all: a b\nother: z\nall: b c | d\nall: | d e\n"
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget("all", ("a", "b", "c"), ("d", "e"), 1),
                MakefileTarget("other", ("z",), (), 2),
            ],
        )

    def test_normal_prerequisite_wins_over_order_only(self) -> None:
        self.assertEqual(
            extract_makefile_targets("x: | dir\nx: dir\n"),
            [MakefileTarget("x", ("dir",), (), 1)],
        )

    def test_duplicate_targets_and_prerequisites_collapse(self) -> None:
        self.assertEqual(
            extract_makefile_targets("a a: b b\n"),
            [MakefileTarget("a", ("b",), (), 1)],
        )

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(summary("all: a\r\n\techo\r\nb: c\r\n"), {"all": ("a",), "b": ("c",)})

    def test_directive_names_as_rule_targets(self) -> None:
        self.assertEqual(summary("include: x\n"), {"include": ("x",)})

    def test_output_is_deterministic(self) -> None:
        text = "z: y\na: b\nm: n\n"
        first = extract_makefile_targets(text)
        self.assertEqual(first, extract_makefile_targets(text))
        self.assertEqual([target.name for target in first], ["z", "a", "m"])

    def test_results_are_immutable(self) -> None:
        target = extract_makefile_targets("a: b\n")[0]
        with self.assertRaises(AttributeError):
            target.name = "c"  # type: ignore[misc]


class TestErrors(unittest.TestCase):
    def test_non_string_input_raises_type_error(self) -> None:
        for value in (None, b"all: a\n", 42, ["all: a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    extract_makefile_targets(value)  # type: ignore[arg-type]

    def test_nul_character_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "NUL"):
            extract_makefile_targets("all: a\x00\n")

    def test_rule_without_target_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"line 2: rule has no target"):
            extract_makefile_targets("ok: a\n: orphan\n")

    def test_missing_separator_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"line 3: expected a rule"):
            extract_makefile_targets("ok: a\n\njust some words\n")

    def test_unterminated_define_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"line 2: define block is not closed"):
            extract_makefile_targets("a: b\ndefine BODY\nx: y\n")


if __name__ == "__main__":
    unittest.main()
