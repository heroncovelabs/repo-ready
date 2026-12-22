import unittest

from repo_ready.makefile_target_extractor import (
    MakefileRule,
    extract_makefile_rules,
    extract_target_names,
)


class TestExtractor(unittest.TestCase):
    def test_basic_rule(self) -> None:
        rules = extract_makefile_rules("all: build test\n\techo hi\n")
        self.assertEqual(
            rules, (MakefileRule(("all",), ("build", "test"), (), 1),)
        )

    def test_multiple_targets_and_order_only(self) -> None:
        r = extract_makefile_rules("a b: c | d e\n")[0]
        self.assertEqual(r.targets, ("a", "b"))
        self.assertEqual(r.prerequisites, ("c",))
        self.assertEqual(r.order_only, ("d", "e"))

    def test_skips_comments_recipes_blank(self) -> None:
        text = "# x: y\n\n\tfoo: bar\nok: dep # trailing\n"
        rules = extract_makefile_rules(text)
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0].prerequisites, ("dep",))
        self.assertEqual(rules[0].line, 4)

    def test_skips_assignments(self) -> None:
        text = "A = 1\nB := 2\nC ::= 3\nD ?= 4\nE += 5\nF != ls\nt: X = 1\nt2: Y := 2\n"
        self.assertEqual(extract_makefile_rules(text), ())

    def test_assignment_with_colon_in_value(self) -> None:
        self.assertEqual(extract_makefile_rules("URL = http://x:80\n"), ())

    def test_directives_and_define(self) -> None:
        text = "include a.mk\nifeq (a,b)\nexport X\nendif\ndefine blk\nfoo: bar\nendef\nreal: x\n"
        self.assertEqual(extract_target_names(text), ("real",))

    def test_continuation(self) -> None:
        rules = extract_makefile_rules("all: a \\\n  b\n")
        self.assertEqual(rules[0].prerequisites, ("a", "b"))

    def test_inline_recipe_and_double_colon(self) -> None:
        rules = extract_makefile_rules("x:: y ; echo z\n")
        self.assertEqual(rules[0].targets, ("x",))
        self.assertEqual(rules[0].prerequisites, ("y",))

    def test_special_targets_skipped_pattern_kept(self) -> None:
        text = ".PHONY: all\n%.o: %.c\n.hidden: a\n"
        self.assertEqual(extract_target_names(text), ("%.o", ".hidden"))

    def test_names_sorted_unique(self) -> None:
        self.assertEqual(extract_target_names("b:\na:\nb: c\n"), ("a", "b"))

    def test_empty(self) -> None:
        self.assertEqual(extract_makefile_rules(""), ())

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            extract_makefile_rules(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            extract_target_names(b"a:")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            extract_makefile_rules("a:\x00b")


if __name__ == "__main__":
    unittest.main()
