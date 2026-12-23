"""Unit tests for repo_ready.makefile_target_extractor_a23p1."""

from __future__ import annotations

import json
import unittest

from repo_ready.makefile_target_extractor_a23p1 import (
    MakefileTarget,
    extract_makefile_targets,
)


def rules(text: str) -> dict[str, list[str]]:
    return {t.name: list(t.prerequisites) for t in extract_makefile_targets(text)}


class TestRules(unittest.TestCase):
    def test_targets_and_prerequisites_in_declaration_order(self) -> None:
        text = "all: build test\n\nbuild: main.c util.h\n\tcc main.c\ntest:\n"
        self.assertEqual(
            extract_makefile_targets(text),
            [
                MakefileTarget("all", ("build", "test"), (), 1),
                MakefileTarget("build", ("main.c", "util.h"), (), 3),
                MakefileTarget("test", (), (), 5),
            ],
        )

    def test_empty_text(self) -> None:
        self.assertEqual(extract_makefile_targets(""), [])

    def test_multiple_double_colon_and_grouped_targets(self) -> None:
        self.assertEqual(rules("a b: c\n"), {"a": ["c"], "b": ["c"]})
        self.assertEqual(rules("log:: d\n"), {"log": ["d"]})
        self.assertEqual(rules("x.h x.c &: x.y\n"), {"x.h": ["x.y"], "x.c": ["x.y"]})

    def test_repeated_declarations_are_merged(self) -> None:
        targets = extract_makefile_targets("a: b c\na: c d | e\n")
        self.assertEqual(targets, [MakefileTarget("a", ("b", "c", "d"), ("e",), 1)])

    def test_order_only_prerequisites(self) -> None:
        (target,) = extract_makefile_targets("out/app: main.o | out\n")
        self.assertEqual(target.prerequisites, ("main.o",))
        self.assertEqual(target.order_only_prerequisites, ("out",))

    def test_pattern_and_static_pattern_rules(self) -> None:
        self.assertEqual(rules("%.o: %.c\n"), {"%.o": ["%.c"]})
        self.assertEqual(rules("$(OBJS): %.o: %.c common.h\n"), {"$(OBJS)": ["%.c", "common.h"]})

    def test_variable_references_are_kept_whole(self) -> None:
        self.assertEqual(
            rules("$(BIN): $(SRC:.c=.o) ${DEPS} $(addprefix d/, a b)\n"),
            {"$(BIN)": ["$(SRC:.c=.o)", "${DEPS}", "$(addprefix d/, a b)"]},
        )

    def test_continuation_lines(self) -> None:
        targets = extract_makefile_targets("all: one \\\n    two \\\n\tthree\nz:\n")
        self.assertEqual(targets[0].prerequisites, ("one", "two", "three"))
        self.assertEqual(targets[1].line, 4)

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(rules("a: b \\\r\n c\r\n\techo\r\n"), {"a": ["b", "c"]})

    def test_escaped_characters(self) -> None:
        self.assertEqual(rules("a\\#1: my\\ file\n"), {"a#1": ["my file"]})

    def test_special_targets_are_not_reported(self) -> None:
        text = ".PHONY: all\n.SUFFIXES:\n.DEFAULT:\n\techo x: y\n.c.o:\nall:\n"
        self.assertEqual(rules(text), {".c.o": [], "all": []})

    def test_directive_name_followed_by_spaced_colon_is_a_rule(self) -> None:
        self.assertEqual(rules("export : dist\n"), {"export": ["dist"]})


class TestSkippedContent(unittest.TestCase):
    def test_comments(self) -> None:
        text = "# fake: dep\nreal: a # b c: d\n  # other: e\n# long \\\nhidden: f\n"
        self.assertEqual(rules(text), {"real": ["a"]})

    def test_recipes(self) -> None:
        text = "a: b\n\techo c: d\n# note\n\n\tscp host:path .\n\tx \\\ny: z\ne:\n"
        self.assertEqual(rules(text), {"a": ["b"], "e": []})

    def test_inline_recipes(self) -> None:
        text = "a: b ; echo x=1 c: d\n\techo e: f\ng: ; @true\n"
        self.assertEqual(rules(text), {"a": ["b"], "g": []})

    def test_variable_assignments(self) -> None:
        text = (
            "A = x: y\nB := z\nC ::= z\nD :::= z\nE ?= u:v\nF += w\nG != date +%H:%M\n"
            "URL=http://example.test\n$(P)_X := 1\noverride H := 2\nexport I = a:b\n"
        )
        self.assertEqual(extract_makefile_targets(text), [])

    def test_target_specific_assignments(self) -> None:
        text = "a: CFLAGS += -g\nb: X := 1;2\n%.o: private Y=3\nc: override Z = 4\n"
        self.assertEqual(extract_makefile_targets(text), [])

    def test_define_blocks(self) -> None:
        text = (
            "define T\nfake: dep\ndefine INNER\nendef\nalso: fake\nendef\n"
            "override define U =\nnope:\nendef\nreal:\n"
        )
        self.assertEqual(rules(text), {"real": []})

    def test_directives_and_function_calls(self) -> None:
        text = "include a.mk\n-include b:c\nvpath %.c src:lib\n$(info x: y)\nexport A B\n"
        self.assertEqual(extract_makefile_targets(text), [])


class TestContext(unittest.TestCase):
    def test_conditionals_read_every_branch_and_keep_recipes(self) -> None:
        text = "a:\nifdef V\n\techo x: y\nelse\n\techo\nendif\nifeq ($(A),b:c)\nb: c\nendif\n"
        self.assertEqual(rules(text), {"a": [], "b": ["c"]})

    def test_tab_indented_line_outside_a_recipe_is_parsed(self) -> None:
        self.assertEqual(rules("ifdef V\n\tX := a:b\n\tt: u\nendif\n"), {"t": ["u"]})


class TestOutput(unittest.TestCase):
    def test_to_dict_is_json_ready(self) -> None:
        (target,) = extract_makefile_targets("a: b | c\n")
        self.assertEqual(
            json.loads(json.dumps(target.to_dict())),
            {"name": "a", "prerequisites": ["b"], "order_only_prerequisites": ["c"], "line": 1},
        )

    def test_non_string_input_is_rejected(self) -> None:
        for value in (None, b"a: b", ["a: b"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                extract_makefile_targets(value)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
