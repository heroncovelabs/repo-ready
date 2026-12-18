import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.json_lint import lint_json_files

RESULT_KEYS = {"files_checked", "files", "issues", "ok"}
ISSUE_KEYS = {"path", "kind", "line", "column", "message"}


class JsonLintTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        self.root.mkdir()

    def write(self, rel: str, content: str | bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def lint(self, **kwargs: object) -> dict:
        return lint_json_files(self.root, **kwargs)

    def only_issue(self, result: dict) -> dict:
        self.assertEqual(len(result["issues"]), 1, result["issues"])
        issue = result["issues"][0]
        self.assertEqual(set(issue), ISSUE_KEYS)
        return issue


class TestHappyPath(JsonLintTestCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(
            lint_json_files(str(self.root)),
            {"files_checked": 0, "files": [], "issues": [], "ok": True},
        )

    def test_valid_files_pass(self) -> None:
        self.write("package.json", '{"name": "demo", "version": "1.0.0", "private": true}\n')
        self.write("config/settings.json", '[1, -2.5e3, null, false, "x", {"a": []}]')
        self.write("scalar.json", '  "just a string"  ')

        result = self.lint()

        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["files_checked"], 3)
        self.assertEqual(result["files"], ["config/settings.json", "package.json", "scalar.json"])
        self.assertEqual(result["issues"], [])
        self.assertIs(result["ok"], True)

    def test_same_key_in_different_objects_is_allowed(self) -> None:
        self.write("a.json", '[{"id": 1}, {"id": 2}, {"id": {"id": 3}}]')

        self.assertIs(self.lint()["ok"], True)

    def test_brackets_and_quotes_inside_strings_are_ignored(self) -> None:
        self.write("a.json", '{"a": "{[\\"NaN\\", ]}", "b": "Infinity"}')

        self.assertIs(self.lint(max_depth=1)["ok"], True)

    def test_non_json_files_are_ignored(self) -> None:
        self.write("notes.txt", "{")
        self.write("data.jsonc", "{")
        self.write("UPPER.JSON", "{}")

        result = self.lint()

        self.assertEqual(result["files"], ["UPPER.JSON"])
        self.assertIs(result["ok"], True)

    def test_skipped_directories(self) -> None:
        for name in (".git", ".venv", "venv", "node_modules", "__pycache__"):
            self.write(f"{name}/bad.json", "{")
        self.write("nested/node_modules/bad.json", "{")
        self.write("src/good.json", "{}")

        result = self.lint()

        self.assertEqual(result["files"], ["src/good.json"])
        self.assertIs(result["ok"], True)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_ignored(self) -> None:
        outside = Path(self.root.parent) / "outside"
        outside.mkdir()
        (outside / "bad.json").write_text("{", encoding="utf-8")
        try:
            os.symlink(outside / "bad.json", self.root / "link.json")
            os.symlink(outside, self.root / "linkdir", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlinks")

        result = self.lint()

        self.assertEqual(result["files_checked"], 0)
        self.assertIs(result["ok"], True)


class TestSyntax(JsonLintTestCase):
    def assert_syntax_error(self, content: str | bytes, line: int, column: int) -> dict:
        self.write("bad.json", content)
        result = self.lint()
        issue = self.only_issue(result)
        self.assertEqual(issue["path"], "bad.json")
        self.assertEqual(issue["kind"], "syntax")
        self.assertEqual((issue["line"], issue["column"]), (line, column))
        self.assertIs(result["ok"], False)
        return issue

    def test_trailing_comma(self) -> None:
        self.assert_syntax_error('{\n  "a": 1,\n}', 3, 1)

    def test_single_quotes(self) -> None:
        self.assert_syntax_error("{'a': 1}", 1, 2)

    def test_comments(self) -> None:
        self.assert_syntax_error('{\n  // comment\n  "a": 1\n}', 2, 3)

    def test_empty_file(self) -> None:
        self.assert_syntax_error("", 1, 1)

    def test_extra_data(self) -> None:
        issue = self.assert_syntax_error("{} {}", 1, 4)
        self.assertEqual(issue["message"], "Extra data")

    def test_unquoted_key(self) -> None:
        self.assert_syntax_error("{a: 1}", 1, 2)

    def test_raw_control_character_in_string(self) -> None:
        self.assert_syntax_error('{"a": "x\ty"}', 1, 9)

    def test_nan(self) -> None:
        issue = self.assert_syntax_error('{"a": NaN}', 1, 7)
        self.assertEqual(issue["message"], "non-standard constant NaN")

    def test_negative_infinity(self) -> None:
        issue = self.assert_syntax_error('[1,\n -Infinity]', 2, 2)
        self.assertEqual(issue["message"], "non-standard constant -Infinity")

    def test_infinity(self) -> None:
        issue = self.assert_syntax_error("Infinity", 1, 1)
        self.assertEqual(issue["message"], "non-standard constant Infinity")

    def test_byte_order_mark(self) -> None:
        self.assert_syntax_error(b"\xef\xbb\xbf{}", 1, 1)

    def test_invalid_utf8(self) -> None:
        issue = self.assert_syntax_error(b'{\n "a": "\xff"}', 2, 8)
        self.assertEqual(issue["message"], "invalid UTF-8")

    def test_syntax_error_suppresses_other_checks(self) -> None:
        self.assert_syntax_error('{"a": 1, "a": [[[ }', 1, 19)


class TestDuplicateKeys(JsonLintTestCase):
    def test_duplicate_key_reported_at_second_occurrence(self) -> None:
        self.write("a.json", '{\n  "name": 1,\n  "name": 2\n}')

        issue = self.only_issue(self.lint())

        self.assertEqual(
            issue,
            {
                "path": "a.json",
                "kind": "duplicate_key",
                "line": 3,
                "column": 3,
                "message": 'duplicate key "name"',
            },
        )

    def test_escaped_duplicate_is_detected(self) -> None:
        self.write("a.json", '{"a": 1, "\\u0061": 2}')

        issue = self.only_issue(self.lint())

        self.assertEqual(issue["message"], 'duplicate key "a"')
        self.assertEqual(issue["column"], 10)

    def test_string_value_equal_to_key_is_not_duplicate(self) -> None:
        self.write("a.json", '{"a": "a", "b": ["a", "a"]}')

        self.assertIs(self.lint()["ok"], True)

    def test_nested_and_repeated_duplicates(self) -> None:
        self.write("a.json", '{"o": {"k": 1, "k": 2, "k": 3}, "o": null}')

        issues = self.lint()["issues"]

        self.assertEqual(
            [(issue["column"], issue["message"]) for issue in issues],
            [(16, 'duplicate key "k"'), (24, 'duplicate key "k"'), (33, 'duplicate key "o"')],
        )

    def test_key_after_nested_container_is_tracked(self) -> None:
        self.write("a.json", '{"a": {"x": [1, {"y": 2}]}, "b": 1, "a": 2}')

        issue = self.only_issue(self.lint())

        self.assertEqual(issue["message"], 'duplicate key "a"')


class TestDepth(JsonLintTestCase):
    def test_depth_at_limit_passes(self) -> None:
        self.write("a.json", "[" * 3 + "]" * 3)

        self.assertIs(self.lint(max_depth=3)["ok"], True)

    def test_depth_over_limit_fails(self) -> None:
        self.write("a.json", '{"a": [\n  {"b": []}\n]}')

        issue = self.only_issue(self.lint(max_depth=3))

        self.assertEqual(
            issue,
            {
                "path": "a.json",
                "kind": "depth",
                "line": 2,
                "column": 9,
                "message": "nesting depth 4 exceeds max_depth 3",
            },
        )

    def test_default_limit_is_32(self) -> None:
        self.write("ok.json", "[" * 32 + "]" * 32)
        self.write("deep.json", "[" * 33 + "]" * 33)

        result = self.lint()

        self.assertEqual([issue["path"] for issue in result["issues"]], ["deep.json"])
        self.assertEqual(result["issues"][0]["column"], 33)

    def test_scalar_document_has_depth_zero(self) -> None:
        self.write("a.json", "42")

        self.assertIs(self.lint(max_depth=1)["ok"], True)

    def test_too_deep_to_parse_is_reported_as_depth(self) -> None:
        self.write("a.json", "[" * 100_000 + "]" * 100_000)

        issue = self.only_issue(self.lint())

        self.assertEqual(issue["kind"], "depth")
        self.assertEqual((issue["line"], issue["column"]), (1, 33))
        self.assertIn("nesting depth 100000", issue["message"])

    def test_invalid_max_depth(self) -> None:
        for value in (0, -1):
            with self.assertRaises(ValueError):
                self.lint(max_depth=value)
        for value in (True, 1.5, "3", None):
            with self.assertRaises(TypeError):
                self.lint(max_depth=value)


class TestReporting(JsonLintTestCase):
    def test_issues_are_sorted_and_deterministic(self) -> None:
        self.write("b.json", '{"x": 1, "x": [[]]}')
        self.write("a/z.json", "{")
        self.write("a.json", "[1,]")

        first = self.lint(max_depth=2)
        second = self.lint(max_depth=2)

        self.assertEqual(first, second)
        self.assertEqual(
            [(issue["path"], issue["kind"]) for issue in first["issues"]],
            [
                ("a.json", "syntax"),
                ("a/z.json", "syntax"),
                ("b.json", "duplicate_key"),
                ("b.json", "depth"),
            ],
        )
        self.assertEqual(first["files_checked"], 3)

    def test_missing_root_raises(self) -> None:
        with self.assertRaises(NotADirectoryError):
            lint_json_files(self.root / "missing")

    def test_file_root_raises(self) -> None:
        path = self.write("file.json", "{}")
        with self.assertRaises(NotADirectoryError):
            lint_json_files(path)


if __name__ == "__main__":
    unittest.main()
