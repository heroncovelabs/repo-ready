"""Unit tests for repo_ready.makefile_target_extractor_m23p1."""

from __future__ import annotations

import json
import unittest

from repo_ready.makefile_target_extractor_m23p1 import (
    MakefileTarget,
    extract_makefile_targets,
)


def graph(text: str) -> dict[str, list[str]]:
    return {
        target.name: list(target.prerequisites)
        for target in extract_makefile_targets(text)
    }


class TestRules(unittest.TestCase):
    def test_targets_prerequisites_and_lines(self) -> None:
        text = "all: build test\n\nbuild: main.c\n\tcc main.c\n\ntest:\n"
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget("all", ("build", "test"), (), 1),
                MakefileTarget("build", ("main.c",), (), 3),
                MakefileTarget("test", (), (), 6),
            ],
        )

    def test_empty_input(self) -> None:
        self.assertEqual(extract_makefile_targets(""), [])

    def test_multiple_double_colon_and_grouped_targets(self) -> None:
        self.assertEqual(
            graph("a b: c\nd:: e\nf g &: h\n"),
            {"a": ["c"], "b": ["c"], "d": ["e"], "f": ["h"], "g": ["h"]},
        )

    def test_repeated_rules_are_merged(self) -> None:
        targets = extract_makefile_targets("a: x y\nb:\na: y z\n")
        self.assertEqual([target.name for target in targets], ["a", "b"])
        self.assertEqual(targets[0].prerequisites, ("x", "y", "z"))
        self.assertEqual(targets[0].line, 1)

    def test_order_only_prerequisites(self) -> None:
        (target,) = extract_makefile_targets("out: a|dir b\nout: b\n")
        self.assertEqual(target.prerequisites, ("a", "b"))
        self.assertEqual(target.order_only, ("dir",))

    def test_static_pattern_rule(self) -> None:
        self.assertEqual(
            graph("a.o b.o: %.o: %.c common.h\n"),
            {"a.o": ["%.c", "common.h"], "b.o": ["%.c", "common.h"]},
        )

    def test_pattern_and_suffix_rules(self) -> None:
        self.assertEqual(graph("%.o: %.c\n.c.o:\n"), {"%.o": ["%.c"], ".c.o": []})

    def test_references_are_kept_whole(self) -> None:
        self.assertEqual(
            graph("$(BIN): $(SRC:.c=.o) ${wildcard *.h} $(a $(b):c=d)\n"),
            {"$(BIN)": ["$(SRC:.c=.o)", "${wildcard *.h}", "$(a $(b):c=d)"]},
        )

    def test_special_targets_are_not_reported(self) -> None:
        self.assertEqual(
            graph(".PHONY: all\n.SUFFIXES:\nall: .env\n"), {"all": [".env"]}
        )

    def test_keyword_names_can_be_targets(self) -> None:
        self.assertEqual(
            graph("export: a\ninclude : b\ndefine: c\n"),
            {"export": ["a"], "include": ["b"], "define": ["c"]},
        )


class TestSkippedContent(unittest.TestCase):
    def test_comments(self) -> None:
        text = "# fake: x\na: b # c: d\n  # e: f \\\ng: h\n"
        self.assertEqual(graph(text), {"a": ["b"]})

    def test_escaped_hash_is_not_a_comment(self) -> None:
        self.assertEqual(graph("a: b\\#1 c\n"), {"a": ["b\\#1", "c"]})

    def test_recipes(self) -> None:
        text = (
            "a:\n\techo not: a-target\n\n# note\n\techo x: y \\\nz: w\n"
            "b: c ; echo d: e\n"
        )
        self.assertEqual(graph(text), {"a": [], "b": ["c"]})

    def test_variable_assignments(self) -> None:
        text = (
            "A = x: y\nB := z\nC ::= z\nD :::= z\nE += p:q\n"
            "F ?= 1\nG != date +%H:%M\n$(H) = i:j\n"
        )
        self.assertEqual(graph(text), {})

    def test_target_specific_variables(self) -> None:
        text = "a: CFLAGS += -g\nb: V := x;y\nc: private W = 1\nd: export X=2\n"
        self.assertEqual(graph(text), {})

    def test_define_blocks(self) -> None:
        text = (
            "define T\nfake: x\ndefine U\nendef\nalso: y\nendef\n"
            "override define V =\nz: w\nendef\nreal: dep\n"
        )
        self.assertEqual(graph(text), {"real": ["dep"]})

    def test_directives_and_bare_functions(self) -> None:
        text = (
            "include a.mk\n-include b.mk\nexport P := a:b\nvpath %.c src\n"
            "$(info hello: world)\n"
        )
        self.assertEqual(graph(text), {})


class TestLayout(unittest.TestCase):
    def test_conditionals_report_every_branch(self) -> None:
        text = "ifeq ($(A),1)\na: b\n\techo\nelse\n\techo\na: c\nendif\n"
        self.assertEqual(graph(text), {"a": ["b", "c"]})

    def test_tab_indented_lines_outside_a_rule_are_parsed(self) -> None:
        text = "ifdef A\n\tX = 1\n\tinclude y.mk\nendif\n"
        self.assertEqual(graph(text), {})

    def test_continuations_and_crlf(self) -> None:
        text = "\ufeffa \\\r\nb: c \\\r\n\td\r\ne: f\r\n"
        targets = extract_makefile_targets(text)
        self.assertEqual(
            [(t.name, t.prerequisites, t.line) for t in targets],
            [("a", ("c", "d"), 1), ("b", ("c", "d"), 1), ("e", ("f",), 4)],
        )

    def test_trailing_continuation_at_end_of_input(self) -> None:
        self.assertEqual(graph("a: b \\"), {"a": ["b"]})


class TestApi(unittest.TestCase):
    def test_to_dict_is_json_ready(self) -> None:
        (target,) = extract_makefile_targets("a: b | c\n")
        self.assertEqual(
            json.loads(json.dumps(target.to_dict())),
            {"name": "a", "prerequisites": ["b"], "order_only": ["c"], "line": 1},
        )

    def test_non_string_input_is_rejected(self) -> None:
        for value in (None, b"a: b", ["a: b"]):
            with self.assertRaises(TypeError):
                extract_makefile_targets(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
