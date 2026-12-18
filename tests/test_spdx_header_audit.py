import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.spdx_header_audit import audit_spdx_headers

RESULT_KEYS = {"total_files", "files_with_header", "coverage", "missing", "mismatched", "ok"}


class SpdxHeaderAuditTestCase(unittest.TestCase):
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
        return audit_spdx_headers(self.root, **kwargs)


class TestHappyPath(SpdxHeaderAuditTestCase):
    def test_all_default_comment_styles_are_compliant(self) -> None:
        self.write("a.py", "# SPDX-License-Identifier: MIT\n")
        self.write("b.ts", "// SPDX-License-Identifier: MIT\n")
        self.write("c.go", "/* SPDX-License-Identifier: MIT */\n")

        result = self.audit()

        self.assertEqual(set(result), RESULT_KEYS)
        self.assertEqual(result["total_files"], 3)
        self.assertEqual(result["files_with_header"], 3)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], True)

    def test_empty_directory(self) -> None:
        result = audit_spdx_headers(str(self.root))

        self.assertEqual(
            result,
            {
                "total_files": 0,
                "files_with_header": 0,
                "coverage": 1.0,
                "missing": [],
                "mismatched": [],
                "ok": True,
            },
        )


class TestMissingAndMismatched(SpdxHeaderAuditTestCase):
    def test_missing_headers_are_sorted(self) -> None:
        self.write("z.py", "print('z')\n")
        self.write("a.ts", "export const a = 1;\n")
        self.write("m.go", "package main\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 3)
        self.assertEqual(result["files_with_header"], 0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(result["missing"], ["a.ts", "m.go", "z.py"])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], False)

    def test_mismatched_headers_still_count_as_present(self) -> None:
        self.write("z.py", "# SPDX-License-Identifier: Apache-2.0\n")
        self.write("a.go", "// SPDX-License-Identifier: Apache-2.0\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["files_with_header"], 2)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], ["a.go", "z.py"])
        self.assertIs(result["ok"], False)

    def test_mixed_missing_mismatched_and_compliant(self) -> None:
        self.write("compliant_b.py", "# SPDX-License-Identifier: MIT\n")
        self.write("compliant_a.ts", "// SPDX-License-Identifier: MIT\n")
        self.write("missing_z.py", "print('missing')\n")
        self.write("missing_b.go", "package main\n")
        self.write("mismatch_m.py", "# SPDX-License-Identifier: Apache-2.0\n")
        self.write("mismatch_a.go", "// SPDX-License-Identifier: Apache-2.0\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 6)
        self.assertEqual(result["files_with_header"], 4)
        self.assertEqual(result["coverage"], 2 / 3)
        self.assertEqual(result["missing"], ["missing_b.go", "missing_z.py"])
        self.assertEqual(result["mismatched"], ["mismatch_a.go", "mismatch_m.py"])
        self.assertIs(result["ok"], False)


class TestDiscoveryAndOrdering(SpdxHeaderAuditTestCase):
    def test_nested_paths_are_posix_relative_paths(self) -> None:
        self.write("top.py", "# SPDX-License-Identifier: MIT\n")
        self.write("pkg/mod.ts", "// SPDX-License-Identifier: MIT\n")
        self.write("pkg/deep/missing.go", "package deep\n")
        self.write("pkg/deep/mismatch.py", "# SPDX-License-Identifier: Apache-2.0\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 4)
        self.assertEqual(result["files_with_header"], 3)
        self.assertEqual(result["coverage"], 3 / 4)
        self.assertEqual(result["missing"], ["pkg/deep/missing.go"])
        self.assertEqual(result["mismatched"], ["pkg/deep/mismatch.py"])

    def test_repeated_calls_are_identical(self) -> None:
        self.write("b.py", "# SPDX-License-Identifier: Apache-2.0\n")
        self.write("a.py", "print('missing')\n")
        self.write("nested/c.go", "/* SPDX-License-Identifier: MIT */\n")

        first = self.audit()
        second = self.audit()

        self.assertEqual(first, second)

    def test_creation_order_does_not_affect_result(self) -> None:
        other_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(other_tmp.cleanup)
        other_root = Path(other_tmp.name)

        files = {
            "b.py": "# SPDX-License-Identifier: MIT\n",
            "a.ts": "// SPDX-License-Identifier: Apache-2.0\n",
            "nested/c.go": "/* SPDX-License-Identifier: MIT */\n",
            "nested/d.py": "print('missing')\n",
        }
        for rel, text in files.items():
            self.write(rel, text)
        for rel in reversed(list(files)):
            path = other_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(files[rel], encoding="utf-8")

        result = self.audit()

        self.assertEqual(result, audit_spdx_headers(other_root))
        self.assertEqual(result["missing"], ["nested/d.py"])
        self.assertEqual(result["mismatched"], ["a.ts"])

    def test_non_matching_extensions_are_ignored(self) -> None:
        self.write("main.py", "# SPDX-License-Identifier: MIT\n")
        self.write("lib.rs", "// SPDX-License-Identifier: Apache-2.0\n")
        self.write("notes.md", "<!-- SPDX-License-Identifier: Apache-2.0 -->\n")
        self.write("data.txt", "# SPDX-License-Identifier: Apache-2.0\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["files_with_header"], 1)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], True)

    def test_git_directory_is_skipped(self) -> None:
        self.write("main.py", "# SPDX-License-Identifier: MIT\n")
        self.write(".git/hidden.py", "print('no header')\n")
        self.write(".git/nested/other.ts", "print('no header')\n")
        self.write("pkg/.git/also_hidden.go", "package hidden\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["files_with_header"], 1)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], True)

    def test_symlink_to_outside_file_is_skipped(self) -> None:
        outside_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(outside_tmp.cleanup)
        outside = Path(outside_tmp.name) / "outside.py"
        outside.write_text("print('outside')\n", encoding="utf-8")

        try:
            os.symlink(outside, self.root / "linked.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not supported")

        result = self.audit()

        self.assertEqual(result["total_files"], 0)
        self.assertEqual(result["files_with_header"], 0)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], True)


class TestExtensions(SpdxHeaderAuditTestCase):
    def test_custom_expected_spdx_and_extensions(self) -> None:
        self.write("lib.rs", "// SPDX-License-Identifier: Apache-2.0\n")
        self.write("main.py", "# SPDX-License-Identifier: MIT\n")

        for extensions in ((".rs",), ("rs",), ".rs", "rs"):
            with self.subTest(extensions=extensions):
                result = audit_spdx_headers(
                    self.root, expected_spdx="Apache-2.0", extensions=extensions
                )

                self.assertEqual(result["total_files"], 1)
                self.assertEqual(result["files_with_header"], 1)
                self.assertEqual(result["coverage"], 1.0)
                self.assertEqual(result["missing"], [])
                self.assertEqual(result["mismatched"], [])
                self.assertIs(result["ok"], True)

    def test_duplicate_and_mixed_form_extensions_are_accepted(self) -> None:
        self.write("a.py", "# SPDX-License-Identifier: MIT\n")

        result = audit_spdx_headers(self.root, extensions=(".py", "py", ".py", "py"))

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["files_with_header"], 1)
        self.assertEqual(result["missing"], [])
        self.assertIs(result["ok"], True)

    def test_non_string_extension_entries_raise_type_error(self) -> None:
        self.write("a.py", "# SPDX-License-Identifier: MIT\n")

        for extensions in ((".py", 3), (None,), (".py", b"py")):
            with self.subTest(extensions=extensions):
                with self.assertRaises(TypeError):
                    audit_spdx_headers(self.root, extensions=extensions)

    def test_empty_extensions_iterable_scans_nothing(self) -> None:
        self.write("a.py", "# SPDX-License-Identifier: MIT\n")

        for extensions in ((), []):
            with self.subTest(extensions=extensions):
                result = audit_spdx_headers(self.root, extensions=extensions)

                self.assertEqual(
                    result,
                    {
                        "total_files": 0,
                        "files_with_header": 0,
                        "coverage": 1.0,
                        "missing": [],
                        "mismatched": [],
                        "ok": True,
                    },
                )


class TestHeaderParsing(SpdxHeaderAuditTestCase):
    def test_header_syntax_variants(self) -> None:
        self.write("extra_whitespace.py", "  #   SPDX-License-Identifier:    MIT   \n")
        self.write("hash_comment.py", "# SPDX-License-Identifier: MIT  # see LICENSE\n")
        self.write("slash_comment.ts", "// SPDX-License-Identifier: MIT  // see LICENSE\n")
        self.write("block.go", "/* SPDX-License-Identifier: MIT */\n")
        self.write("html.py", "<!-- SPDX-License-Identifier: MIT -->\n")
        self.write("trailing_block_marker.py", "# SPDX-License-Identifier: MIT */\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 6)
        self.assertEqual(result["files_with_header"], 6)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], True)

    def test_first_header_wins(self) -> None:
        self.write(
            "apache_first.py",
            "# SPDX-License-Identifier: Apache-2.0\n# SPDX-License-Identifier: MIT\n",
        )
        self.write(
            "mit_first.py",
            "# SPDX-License-Identifier: MIT\n# SPDX-License-Identifier: Apache-2.0\n",
        )

        result = self.audit()

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["files_with_header"], 2)
        self.assertEqual(result["coverage"], 1.0)
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["mismatched"], ["apache_first.py"])
        self.assertIs(result["ok"], False)


class TestRobustnessAndErrors(SpdxHeaderAuditTestCase):
    def test_invalid_utf8_bytes_are_tolerated(self) -> None:
        (self.root / "good.py").write_bytes(b"# SPDX-License-Identifier: MIT\n\xff\xfe")
        (self.root / "bad.py").write_bytes(b"\xff\xfe\nprint('missing')\n")

        result = self.audit()

        self.assertEqual(result["total_files"], 2)
        self.assertEqual(result["files_with_header"], 1)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["missing"], ["bad.py"])
        self.assertEqual(result["mismatched"], [])
        self.assertIs(result["ok"], False)

    def test_missing_root_raises_not_a_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            audit_spdx_headers(self.root / "does-not-exist")

    def test_file_root_raises_not_a_directory(self) -> None:
        path = self.write("a.py", "# SPDX-License-Identifier: MIT\n")

        with self.assertRaises(NotADirectoryError):
            audit_spdx_headers(path)

    def test_string_root_is_accepted(self) -> None:
        self.write("a.py", "# SPDX-License-Identifier: MIT\n")

        result = audit_spdx_headers(str(self.root))

        self.assertEqual(result["total_files"], 1)
        self.assertEqual(result["missing"], [])
        self.assertIs(result["ok"], True)

    def test_result_is_json_serializable(self) -> None:
        self.write("b.py", "# SPDX-License-Identifier: Apache-2.0\n")
        self.write("a.py", "print('missing')\n")
        self.write("nested/c.go", "/* SPDX-License-Identifier: MIT */\n")

        result = self.audit()

        self.assertEqual(json.loads(json.dumps(result, sort_keys=True)), result)


if __name__ == "__main__":
    unittest.main()