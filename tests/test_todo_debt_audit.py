import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.todo_debt_audit import (
    HOTSPOT_LIMIT,
    MAX_TEXT_LENGTH,
    REDACTED_TEXT,
    audit_todo_debt,
)

RESULT_KEYS = {
    "total_files",
    "files_with_debt",
    "total_markers",
    "marker_totals",
    "files",
    "hotspots",
    "redacted_findings",
}
ZERO_TOTALS = {"FIXME": 0, "HACK": 0, "TODO": 0, "XXX": 0}


class TodoDebtAuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def audit(self, **kwargs: object) -> dict:
        return audit_todo_debt(self.root, **kwargs)


class TestHappyPath(TodoDebtAuditTestCase):
    def test_counts_markers_per_file(self) -> None:
        self.write(
            "app.py",
            "# TODO: split this module\nx = 1  # FIXME off by one\n# HACK and XXX here\n",
        )
        self.write("lib.ts", "// TODO: types\nexport const a = 1;\n")
        self.write("clean.go", "package main\n")

        result = self.audit()

        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["total_files"], 3)
        self.assertEqual(result["files_with_debt"], 2)
        self.assertEqual(result["total_markers"], 5)
        self.assertEqual(result["marker_totals"], {"FIXME": 1, "HACK": 1, "TODO": 2, "XXX": 1})
        self.assertEqual(result["redacted_findings"], 0)

        app, lib = result["files"]
        self.assertEqual(app["path"], "app.py")
        self.assertEqual(app["total"], 4)
        self.assertEqual(app["counts"], {"FIXME": 1, "HACK": 1, "TODO": 1, "XXX": 1})
        self.assertEqual(
            app["findings"],
            [
                {"line": 1, "marker": "TODO", "text": "# TODO: split this module", "redacted": False},
                {"line": 2, "marker": "FIXME", "text": "x = 1  # FIXME off by one", "redacted": False},
                {"line": 3, "marker": "HACK", "text": "# HACK and XXX here", "redacted": False},
                {"line": 3, "marker": "XXX", "text": "# HACK and XXX here", "redacted": False},
            ],
        )
        self.assertEqual(lib["path"], "lib.ts")
        self.assertEqual(lib["total"], 1)
        self.assertEqual(
            result["hotspots"], [{"path": "app.py", "total": 4}, {"path": "lib.ts", "total": 1}]
        )

    def test_empty_directory(self) -> None:
        result = audit_todo_debt(str(self.root))

        self.assertEqual(
            result,
            {
                "total_files": 0,
                "files_with_debt": 0,
                "total_markers": 0,
                "marker_totals": ZERO_TOTALS,
                "files": [],
                "hotspots": [],
                "redacted_findings": 0,
            },
        )

    def test_files_without_markers_are_counted_but_not_listed(self) -> None:
        self.write("a.py", "print('ok')\n")
        self.write("b.go", "package b\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["files_with_debt"], 0)
        self.assertEqual(result["files"], [])
        self.assertEqual(result["hotspots"], [])


class TestMarkerMatching(TodoDebtAuditTestCase):
    def test_only_whole_upper_case_words_count(self) -> None:
        self.write(
            "a.py",
            "# todo lower case\n"
            "TODOS = []\n"
            "MY_TODO_LIST = []\n"
            "size = 'XXXL'\n"
            "# Fixme mixed case\n"
            "# TODO(alice): real\n"
            "# FIXME: real\n",
        )

        result = self.audit()

        self.assertEqual(result["total_markers"], 2)
        self.assertEqual(
            [(f["line"], f["marker"]) for f in result["files"][0]["findings"]],
            [(6, "TODO"), (7, "FIXME")],
        )

    def test_repeated_markers_on_one_line_are_all_counted(self) -> None:
        self.write("a.py", "# TODO TODO TODO\n")

        result = self.audit()

        self.assertEqual(result["files"][0]["counts"]["TODO"], 3)
        self.assertEqual(result["total_markers"], 3)

    def test_long_lines_are_truncated(self) -> None:
        self.write("a.py", "# TODO " + "x" * 500 + "\n")

        text = self.audit()["files"][0]["findings"][0]["text"]

        self.assertEqual(len(text), MAX_TEXT_LENGTH)
        self.assertTrue(text.startswith("# TODO x"))


class TestHotspots(TodoDebtAuditTestCase):
    def test_hotspots_ordered_by_total_then_path(self) -> None:
        self.write("b.py", "# TODO\n# TODO\n")
        self.write("a.py", "# TODO\n# TODO\n")
        self.write("c.py", "# TODO\n# TODO\n# FIXME\n")
        self.write("d.py", "# HACK\n")

        result = self.audit()

        self.assertEqual(
            result["hotspots"],
            [
                {"path": "c.py", "total": 3},
                {"path": "a.py", "total": 2},
                {"path": "b.py", "total": 2},
                {"path": "d.py", "total": 1},
            ],
        )
        self.assertEqual([entry["path"] for entry in result["files"]], ["a.py", "b.py", "c.py", "d.py"])

    def test_hotspots_are_limited(self) -> None:
        for index in range(HOTSPOT_LIMIT + 5):
            self.write(f"f{index:02d}.py", "# TODO\n" * (index + 1))

        result = self.audit()

        self.assertEqual(result["files_with_debt"], HOTSPOT_LIMIT + 5)
        self.assertEqual(len(result["hotspots"]), HOTSPOT_LIMIT)
        self.assertEqual(result["hotspots"][0], {"path": f"f{HOTSPOT_LIMIT + 4:02d}.py", "total": HOTSPOT_LIMIT + 5})
        self.assertEqual(result["hotspots"][-1], {"path": "f05.py", "total": 6})


class TestCredentialRedaction(TodoDebtAuditTestCase):
    def test_sensitive_lines_are_never_echoed(self) -> None:
        aws_key = "AKIA" + "ABCD" * 4
        github_token = "ghp" + "_" + "a1B2" * 9
        key_header = "-----BEGIN " + "RSA PRIVATE" + " KEY-----"
        sensitive_lines = [
            "password = 'hunter2'  # TODO move to vault",
            "API_KEY: str = 'hunter2'  # FIXME",
            f"# HACK: hardcoded {aws_key}",
            f"# XXX token {github_token}",
            '"client_secret": "hunter2",  // TODO',
            f"# TODO remove {key_header}",
        ]
        self.write("creds.py", "\n".join(sensitive_lines) + "\n# TODO: harmless note\n")

        result = self.audit()
        serialized = json.dumps(result)

        self.assertEqual(result["total_markers"], 7)
        self.assertEqual(result["redacted_findings"], 6)
        for secret in ("hunter2", aws_key, github_token, "PRIVATE KEY"):
            self.assertNotIn(secret, serialized)
        findings = result["files"][0]["findings"]
        for finding in findings[:6]:
            self.assertEqual(finding["text"], REDACTED_TEXT)
            self.assertIs(finding["redacted"], True)
        self.assertEqual(findings[6]["text"], "# TODO: harmless note")
        self.assertIs(findings[6]["redacted"], False)

    def test_redacted_lines_still_count_markers(self) -> None:
        self.write("a.go", "var token = \"hunter2\" // TODO FIXME rotate\n")

        result = self.audit()

        self.assertEqual(result["files"][0]["counts"], {"FIXME": 1, "HACK": 0, "TODO": 1, "XXX": 0})
        self.assertEqual(result["redacted_findings"], 2)
        self.assertNotIn("hunter2", json.dumps(result))

    def test_mentioning_secrets_without_assignment_is_not_redacted(self) -> None:
        self.write("a.py", "# TODO document the token refresh flow\n")

        finding = self.audit()["files"][0]["findings"][0]

        self.assertIs(finding["redacted"], False)
        self.assertEqual(finding["text"], "# TODO document the token refresh flow")


class TestDiscovery(TodoDebtAuditTestCase):
    def test_nested_paths_are_posix_relative_paths(self) -> None:
        self.write("pkg/deep/mod.go", "// TODO\n")
        self.write("pkg/a.ts", "// FIXME\n")

        result = self.audit()

        self.assertEqual([entry["path"] for entry in result["files"]], ["pkg/a.ts", "pkg/deep/mod.go"])

    def test_non_matching_extensions_are_ignored(self) -> None:
        self.write("main.py", "# TODO\n")
        self.write("lib.rs", "// TODO\n")
        self.write("notes.md", "TODO\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["total_markers"], 1)

    def test_custom_extensions(self) -> None:
        self.write("lib.rs", "// TODO\n")
        self.write("main.py", "# TODO\n")

        for extensions in ((".rs",), ("rs",), ".rs", "rs"):
            with self.subTest(extensions=extensions):
                result = self.audit(extensions=extensions)

                self.assertEqual(result["total_files"], 1)
                self.assertEqual([entry["path"] for entry in result["files"]], ["lib.rs"])

    def test_empty_extensions_scan_nothing(self) -> None:
        self.write("a.py", "# TODO\n")

        result = self.audit(extensions=())

        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["files"], [])

    def test_non_string_extension_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            self.audit(extensions=(".py", 3))

    def test_git_directory_is_skipped(self) -> None:
        self.write("main.py", "print('ok')\n")
        self.write(".git/hooks/hook.py", "# TODO\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["total_markers"], 0)

    def test_symlink_is_skipped(self) -> None:
        outside_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(outside_tmp.cleanup)
        outside = Path(outside_tmp.name) / "outside.py"
        outside.write_text("# TODO outside\n", encoding="utf-8")
        try:
            os.symlink(outside, self.root / "linked.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not supported")

        result = self.audit()

        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["files"], [])

    def test_creation_order_does_not_affect_result(self) -> None:
        other_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(other_tmp.cleanup)
        other_root = Path(other_tmp.name)
        files = {"b.py": "# TODO\n", "a.ts": "// FIXME\n// HACK\n", "n/c.go": "// XXX\n"}
        for rel, text in files.items():
            self.write(rel, text)
        for rel in reversed(list(files)):
            path = other_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(files[rel], encoding="utf-8")

        self.assertEqual(self.audit(), audit_todo_debt(other_root))
        self.assertEqual(self.audit(), self.audit())


class TestRobustnessAndErrors(TodoDebtAuditTestCase):
    def test_invalid_utf8_bytes_are_tolerated(self) -> None:
        (self.root / "bad.py").write_bytes(b"\xff\xfe\n# TODO fix encoding\n")

        result = self.audit()

        self.assertEqual(result["total_markers"], 1)
        self.assertEqual(result["files"][0]["findings"][0]["line"], 2)

    def test_crlf_line_endings(self) -> None:
        (self.root / "win.py").write_bytes(b"x = 1\r\n# FIXME crlf\r\n")

        finding = self.audit()["files"][0]["findings"][0]

        self.assertEqual((finding["line"], finding["text"]), (2, "# FIXME crlf"))

    def test_missing_root_raises_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_todo_debt(self.root / "missing")

    def test_file_root_raises_not_a_directory(self) -> None:
        path = self.write("a.py", "# TODO\n")

        with self.assertRaises(NotADirectoryError):
            audit_todo_debt(path)

    def test_result_is_json_serializable(self) -> None:
        self.write("a.py", "# TODO\n# XXX\n")
        self.write("b.go", "// HACK\n")

        result = self.audit()

        self.assertEqual(json.loads(json.dumps(result, sort_keys=True)), result)


if __name__ == "__main__":
    unittest.main()
