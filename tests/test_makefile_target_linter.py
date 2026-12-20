"""Unit tests for repo_ready.makefile_target_linter."""

from __future__ import annotations

import json
import unittest

from repo_ready.makefile_target_linter import (
    MakefileLintFinding,
    lint_makefile_targets,
    lintMakefileTargets,
)


def codes(findings: list[MakefileLintFinding]) -> list[str]:
    return [finding.code for finding in findings]


class TestHappyPaths(unittest.TestCase):
    def test_empty_inventory_has_no_findings(self) -> None:
        self.assertEqual(lintMakefileTargets([]), [])
        self.assertEqual(lintMakefileTargets([], None), [])
        self.assertEqual(lintMakefileTargets(iter(()), {}), [])

    def test_clean_makefile_has_no_findings(self) -> None:
        targets = [
            {"name": ".PHONY", "dependencies": ["all", "test", "clean"]},
            {"name": "all", "dependencies": ["build/app"], "phony": True, "line": 3},
            {
                "name": "build/app",
                "dependencies": ["src/main.c", "$(OBJS)"],
                "recipe": ["\t$(CC) -o $@ $^"],
                "line": 5,
            },
            {"name": "test", "dependencies": ["all"], "recipe": ["\tpytest -q"], "phony": True},
            {"name": "clean", "recipe": ["\trm -rf build", ""], "phony": True},
            {"name": "%.o", "dependencies": ["%.c"], "recipe": ["\t$(CC) -c $<"]},
        ]
        self.assertEqual(lintMakefileTargets(targets, {}), [])

    def test_snake_case_alias(self) -> None:
        self.assertIs(lint_makefile_targets, lintMakefileTargets)


class TestMissingPhony(unittest.TestCase):
    def test_verb_target_without_phony_is_flagged(self) -> None:
        findings = lintMakefileTargets([{"name": "lint", "line": 7}])
        self.assertEqual(
            findings,
            [
                MakefileLintFinding(
                    code="missing-phony",
                    severity="warning",
                    target="lint",
                    message="target does not name a file but is not declared .PHONY",
                    line=7,
                )
            ],
        )

    def test_file_like_targets_are_not_flagged(self) -> None:
        targets = [
            {"name": "main.o"},
            {"name": "build/app"},
            {"name": "%.pdf"},
            {"name": "$(BIN)"},
        ]
        self.assertEqual(lintMakefileTargets(targets), [])

    def test_phony_exempt_option(self) -> None:
        targets = [{"name": "configure"}, {"name": "docs"}]
        findings = lintMakefileTargets(targets, {"phonyExempt": ["configure"]})
        self.assertEqual([f.target for f in findings], ["docs"])

    def test_special_targets_are_not_flagged(self) -> None:
        targets = [{"name": ".DEFAULT"}, {"name": ".SUFFIXES"}]
        self.assertEqual(lintMakefileTargets(targets), [])


class TestDuplicateTargets(unittest.TestCase):
    def test_each_repeat_is_reported_with_first_line(self) -> None:
        targets = [
            {"name": "build", "phony": True, "line": 2},
            {"name": "build", "phony": True, "line": 10},
            {"name": "build", "phony": True, "line": 20},
        ]
        findings = lintMakefileTargets(targets)
        self.assertEqual(codes(findings), ["duplicate-target", "duplicate-target"])
        self.assertEqual([f.line for f in findings], [10, 20])
        self.assertTrue(all(f.message == "target is already defined at line 2" for f in findings))
        self.assertTrue(all(f.severity == "warning" for f in findings))

    def test_message_without_line_numbers(self) -> None:
        findings = lintMakefileTargets([{"name": "a.o"}, {"name": "a.o"}])
        self.assertEqual(findings[0].message, "target is already defined")
        self.assertIsNone(findings[0].line)

    def test_names_are_case_sensitive(self) -> None:
        targets = [{"name": "Build", "phony": True}, {"name": "build", "phony": True}]
        self.assertEqual(lintMakefileTargets(targets), [])

    def test_repeated_special_targets_are_allowed(self) -> None:
        targets = [
            {"name": ".PHONY", "dependencies": ["a"]},
            {"name": ".PHONY", "dependencies": ["b"]},
            {"name": "a", "phony": True},
            {"name": "b", "phony": True},
        ]
        self.assertEqual(lintMakefileTargets(targets), [])


class TestRecipeIndentation(unittest.TestCase):
    def test_space_indented_lines_are_errors(self) -> None:
        targets = [
            {
                "name": "test",
                "phony": True,
                "line": 4,
                "recipe": ["\tpytest", "    flake8", "", "   ", "mypy"],
            }
        ]
        findings = lintMakefileTargets(targets)
        self.assertEqual(codes(findings), ["recipe-not-tab-indented"] * 2)
        self.assertEqual(
            [f.message for f in findings],
            [
                "recipe line 2 is not indented with a tab",
                "recipe line 5 is not indented with a tab",
            ],
        )
        self.assertTrue(all(f.severity == "error" and f.line == 4 for f in findings))

    def test_space_before_tab_is_flagged(self) -> None:
        findings = lintMakefileTargets([{"name": "x.o", "recipe": [" \tcc"]}])
        self.assertEqual(codes(findings), ["recipe-not-tab-indented"])

    def test_special_targets_still_checked(self) -> None:
        findings = lintMakefileTargets([{"name": ".DEFAULT", "recipe": ["  echo"]}])
        self.assertEqual(codes(findings), ["recipe-not-tab-indented"])


class TestUndeclaredDependencies(unittest.TestCase):
    def test_unknown_dependency_is_error(self) -> None:
        targets = [{"name": "all", "phony": True, "dependencies": ["build", "test"]},
                   {"name": "test", "phony": True}]
        findings = lintMakefileTargets(targets)
        self.assertEqual(
            findings,
            [
                MakefileLintFinding(
                    code="undeclared-dependency",
                    severity="error",
                    target="all",
                    message="dependency 'build' is not a declared target",
                )
            ],
        )

    def test_forward_references_are_declared(self) -> None:
        targets = [
            {"name": "all", "phony": True, "dependencies": ["later"]},
            {"name": "later", "phony": True},
        ]
        self.assertEqual(lintMakefileTargets(targets), [])

    def test_file_like_dependencies_are_ignored(self) -> None:
        targets = [
            {"name": "app.bin", "dependencies": ["src/a.c", "b.h", "%.o", "$(SRCS)"]}
        ]
        self.assertEqual(lintMakefileTargets(targets), [])

    def test_known_targets_option(self) -> None:
        targets = [{"name": "all", "phony": True, "dependencies": ["configure", "dist"]}]
        findings = lintMakefileTargets(targets, {"knownTargets": ["configure"]})
        self.assertEqual([f.message for f in findings], ["dependency 'dist' is not a declared target"])

    def test_special_target_dependencies_are_not_checked(self) -> None:
        self.assertEqual(lintMakefileTargets([{"name": ".PHONY", "dependencies": ["ghost"]}]), [])


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_follow_inventory_and_check_order(self) -> None:
        targets = [
            {"name": "deploy", "dependencies": ["ship"], "recipe": ["  ./deploy.sh"], "line": 1},
            {"name": "deploy", "recipe": ["\tok"], "line": 9},
        ]
        findings = lintMakefileTargets(targets)
        self.assertEqual(
            [(f.code, f.line) for f in findings],
            [
                ("missing-phony", 1),
                ("recipe-not-tab-indented", 1),
                ("undeclared-dependency", 1),
                ("missing-phony", 9),
                ("duplicate-target", 9),
            ],
        )
        self.assertEqual(lintMakefileTargets(targets), findings)

    def test_inputs_are_not_mutated(self) -> None:
        targets = [{"name": "a", "dependencies": ["b"], "recipe": ["  x"]}]
        snapshot = json.dumps(targets)
        lintMakefileTargets(targets, {"knownTargets": ("b",)})
        self.assertEqual(json.dumps(targets), snapshot)

    def test_to_dict_is_json_ready(self) -> None:
        finding = lintMakefileTargets([{"name": "a", "line": 3}])[0]
        self.assertEqual(
            json.loads(json.dumps(finding.to_dict())),
            {
                "code": "missing-phony",
                "severity": "warning",
                "target": "a",
                "message": "target does not name a file but is not declared .PHONY",
                "line": 3,
            },
        )


class TestValidation(unittest.TestCase):
    def assert_raises(self, error: type[Exception], targets: object, options: object = None) -> None:
        with self.assertRaises(error):
            lintMakefileTargets(targets, options)  # type: ignore[arg-type]

    def test_targets_must_be_a_non_string_iterable(self) -> None:
        self.assert_raises(TypeError, "all")
        self.assert_raises(TypeError, 42)

    def test_target_entries(self) -> None:
        self.assert_raises(TypeError, ["all"])
        self.assert_raises(ValueError, [{}])
        self.assert_raises(ValueError, [{"name": "a", "deps": []}])
        self.assert_raises(TypeError, [{"name": 1}])
        self.assert_raises(ValueError, [{"name": "  "}])

    def test_field_types(self) -> None:
        self.assert_raises(TypeError, [{"name": "a", "dependencies": "b"}])
        self.assert_raises(TypeError, [{"name": "a", "dependencies": [None]}])
        self.assert_raises(ValueError, [{"name": "a", "dependencies": [""]}])
        self.assert_raises(TypeError, [{"name": "a", "recipe": "\techo"}])
        self.assert_raises(TypeError, [{"name": "a", "recipe": [1]}])
        self.assert_raises(TypeError, [{"name": "a", "phony": "yes"}])
        self.assert_raises(TypeError, [{"name": "a", "line": "3"}])
        self.assert_raises(TypeError, [{"name": "a", "line": True}])
        self.assert_raises(ValueError, [{"name": "a", "line": 0}])

    def test_options(self) -> None:
        self.assert_raises(TypeError, [], ["knownTargets"])
        self.assert_raises(ValueError, [], {"strict": True})
        self.assert_raises(TypeError, [], {"knownTargets": "all"})
        self.assert_raises(TypeError, [], {"phonyExempt": [3]})
        self.assert_raises(ValueError, [], {"phonyExempt": [""]})


if __name__ == "__main__":
    unittest.main()
