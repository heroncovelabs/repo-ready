import ast
import json
import os
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready import license_header_compliance_checker as module
from repo_ready.license_header_compliance_checker import (
    COMMENT_PREFIXES,
    MISMATCHED_HEADER,
    MISSING_HEADER,
    STALE_HEADER,
    VIOLATION_KINDS,
    LicenseSummary,
    LicenseViolation,
    checkLicenseHeaders,
    check_license_headers,
)

# The license header every file in the tests is checked against.
HEADER = "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: MIT\n"
HEADER_TEXT = HEADER.rstrip("\n")
HEADER_LINES = HEADER_TEXT.split("\n")


def kinds(summary: LicenseSummary) -> list[str]:
    return [violation.kind for violation in summary.violations]


def paths(summary: LicenseSummary) -> list[str]:
    return [violation.path for violation in summary.violations]


class TestConstants(unittest.TestCase):
    def test_violation_kinds_are_distinct_and_ordered(self) -> None:
        self.assertEqual(VIOLATION_KINDS, ("missing_header", "mismatched_header", "stale_header"))
        self.assertEqual(
            (MISSING_HEADER, MISMATCHED_HEADER, STALE_HEADER),
            VIOLATION_KINDS,
        )
        self.assertEqual(len(VIOLATION_KINDS), len(set(VIOLATION_KINDS)))

    def test_comment_prefixes_cover_common_source_languages(self) -> None:
        for prefix in ("#", "//", "/*", "*", "--", ";", "%", "<!--"):
            with self.subTest(prefix=prefix):
                self.assertIn(prefix, COMMENT_PREFIXES)
        self.assertEqual(len(COMMENT_PREFIXES), len(set(COMMENT_PREFIXES)))


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        expected = [
            "COMMENT_PREFIXES",
            "MISMATCHED_HEADER",
            "MISSING_HEADER",
            "STALE_HEADER",
            "VIOLATION_KINDS",
            "LicenseSummary",
            "LicenseViolation",
            "checkLicenseHeaders",
            "check_license_headers",
        ]
        self.assertEqual(sorted(module.__all__), sorted(expected))
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_snake_case_alias(self) -> None:
        self.assertIs(module.check_license_headers, checkLicenseHeaders)

    def test_module_uses_only_the_standard_library(self) -> None:
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                imported.add(node.module.split(".")[0])
        allowed = set(sys.stdlib_module_names) | {"__future__", "typing"}
        self.assertTrue(imported <= allowed, imported - allowed)

    def test_module_import_is_side_effect_free(self) -> None:
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        allowed_assign = (
            ast.Constant,
            ast.Tuple,
            ast.Set,
            ast.Dict,
            ast.List,
            ast.DictComp,
            ast.UnaryOp,
        )
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom, ast.AnnAssign)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.Assign):
                value = node.value
                if isinstance(value, allowed_assign):
                    continue
                if isinstance(value, ast.Name) and value.id == "checkLicenseHeaders":
                    continue
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "frozenset":
                    continue
                if isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == "_KIND_ORDER":
                    continue
                self.fail(f"unexpected import-time assignment: {ast.dump(value)[:100]}")
                continue
            self.fail(f"unexpected top-level statement: {type(node).__name__}")


class TestLicenseViolation(unittest.TestCase):
    def test_fields_and_to_dict(self) -> None:
        violation = LicenseViolation("a.py", STALE_HEADER, HEADER_TEXT, "# old header")
        self.assertEqual(
            violation.to_dict(),
            {
                "path": "a.py",
                "kind": STALE_HEADER,
                "expected": HEADER_TEXT,
                "found": "# old header",
            },
        )
        json.dumps(violation.to_dict())
        self.assertEqual(LicenseViolation(**violation.to_dict()), violation)

    def test_is_frozen(self) -> None:
        violation = LicenseViolation("a.py", MISSING_HEADER, HEADER_TEXT, "")
        with self.assertRaises(FrozenInstanceError):
            violation.path = "b.py"  # type: ignore[misc]

    def test_unknown_kind_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            LicenseViolation("a.py", "bogus", HEADER_TEXT, "")

    def test_unknown_kind_raises_even_when_unreported(self) -> None:
        # The kind is validated when the record is built, not when it is checked.
        for kind in ("", "Missing_Header", "missing header", None):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    LicenseViolation("a.py", kind, HEADER_TEXT, "")  # type: ignore[arg-type]

    def test_equality_and_hash(self) -> None:
        first = LicenseViolation("a.py", STALE_HEADER, HEADER_TEXT, "# old")
        second = LicenseViolation("a.py", STALE_HEADER, HEADER_TEXT, "# old")
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))
        self.assertNotEqual(first, LicenseViolation("b.py", STALE_HEADER, HEADER_TEXT, "# old"))

    def test_message_is_deterministic_and_kind_specific(self) -> None:
        messages = {
            kind: LicenseViolation("pkg/a.py", kind, HEADER_TEXT, "").message
            for kind in VIOLATION_KINDS
        }
        self.assertEqual(len(set(messages.values())), 3)
        for kind, message in messages.items():
            with self.subTest(kind=kind):
                self.assertIn("pkg/a.py", message)
                self.assertEqual(message, LicenseViolation("pkg/a.py", kind, HEADER_TEXT, "").message)
        self.assertNotIn("expected header", messages[MISSING_HEADER])


class TestLicenseSummary(unittest.TestCase):
    def test_ok_follows_violations(self) -> None:
        clean = LicenseSummary(1, 1, (), {kind: 0 for kind in VIOLATION_KINDS})
        self.assertTrue(clean.ok)
        messy = checkLicenseHeaders({"a.py": "print('no header')\n"}, HEADER)
        self.assertFalse(messy.ok)

    def test_to_dict_is_json_serialisable_and_lossless(self) -> None:
        summary = checkLicenseHeaders(
            {
                "b.py": "print('missing')\n",
                "a.py": "# Copyright (c) 2026 The Ormas team\n\nx = 1\n",
                "ok.py": HEADER + "\nimport os\n",
                "empty.py": "",
            },
            HEADER,
        )
        data = summary.to_dict()
        self.assertEqual(json.loads(json.dumps(data, sort_keys=True)), data)
        self.assertEqual(
            data,
            {
                "total_files": 3,
                "compliant_files": 1,
                "violations": [violation.to_dict() for violation in summary.violations],
                "counts": {"missing_header": 1, "mismatched_header": 0, "stale_header": 1},
                "skipped_files": ["empty.py"],
                "ok": False,
            },
        )
        self.assertEqual(LicenseViolation(**data["violations"][0]), summary.violations[0])

    def test_is_frozen(self) -> None:
        summary = checkLicenseHeaders({}, HEADER)
        with self.assertRaises(FrozenInstanceError):
            summary.total_files = 5  # type: ignore[misc]


class TestHappyPaths(unittest.TestCase):
    def test_compliant_file_with_blank_line_before_body(self) -> None:
        files = {"pkg/app.py": HEADER + "\nimport os\n\nprint(os.name)\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.violations, ())
        self.assertTrue(summary.ok)
        self.assertEqual(summary.total_files, 1)
        self.assertEqual(summary.compliant_files, 1)
        self.assertEqual(summary.counts, {kind: 0 for kind in VIOLATION_KINDS})
        self.assertEqual(summary.skipped_files, ())

    def test_compliant_file_with_code_directly_after_header(self) -> None:
        for body in ("import os\n", "x = 1\n", "def f():\n    pass\n", "print('hi')\n"):
            with self.subTest(body=body):
                summary = checkLicenseHeaders({"a.py": HEADER + body}, HEADER)
                self.assertTrue(summary.ok, summary.violations)
                self.assertEqual(summary.compliant_files, 1)

    def test_header_only_file_with_or_without_trailing_newline_is_compliant(self) -> None:
        for text in (HEADER, HEADER_TEXT, HEADER.rstrip("\n")):
            with self.subTest(text=text):
                summary = checkLicenseHeaders({"a.py": text}, HEADER)
                self.assertTrue(summary.ok)
                self.assertEqual(summary.compliant_files, 1)

    def test_empty_mapping_is_ok(self) -> None:
        summary = checkLicenseHeaders({}, HEADER)
        self.assertEqual(
            summary.to_dict(),
            {
                "total_files": 0,
                "compliant_files": 0,
                "violations": [],
                "counts": {kind: 0 for kind in VIOLATION_KINDS},
                "skipped_files": [],
                "ok": True,
            },
        )

    def test_blank_lines_before_header_are_ignored(self) -> None:
        for text in (
            "\n\n" + HEADER + "\ncode = 1\n",
            "\n  \n" + HEADER,
            HEADER.replace("\n", "\r\n") + "\r\ncode = 1\r\n",
            "\ufeff" + HEADER + "code = 1\n",
        ):
            with self.subTest(text=text):
                summary = checkLicenseHeaders({"a.py": text}, HEADER)
                self.assertTrue(summary.ok, summary.violations)

    def test_surrounding_whitespace_is_ignored_but_interior_spacing_is_not(self) -> None:
        files = {
            "padded.py": "  # Copyright (c) 2026 The Ormas team   \n\t# SPDX-License-Identifier: MIT\n\nx = 1\n",
            "joyless.py": "#Copyright (c) 2026 The Ormas team\n#SPDX-License-Identifier: MIT\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(paths(summary), ["joyless.py"])
        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
        self.assertEqual(summary.compliant_files, 1)

    def test_expected_header_line_endings_trailing_newlines_and_sequences(self) -> None:
        files = {"a.py": HEADER + "\nbody\n"}
        for expected in (
            HEADER_TEXT,
            [HEADER_LINES[0], HEADER_LINES[1]],
            HEADER.replace("\n", "\r\n").encode("utf-8"),
            "\n" + HEADER + "\n\n",
        ):
            with self.subTest(expected=expected):
                summary = checkLicenseHeaders(files, expected)
                self.assertTrue(summary.ok)

    def test_single_line_header(self) -> None:
        summary = checkLicenseHeaders(
            {"a.py": "# SPDX-License-Identifier: MIT\n\nprint(1)\n"},
            "# SPDX-License-Identifier: MIT",
        )
        self.assertTrue(summary.ok)

    def test_all_compliant_files_are_counted(self) -> None:
        files = {
            "z.py": HEADER + "z = 1\n",
            "a/b.py": HEADER + "b = 2\n",
            "a/c.py": HEADER + "c = 3\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.total_files, 3)
        self.assertEqual(summary.compliant_files, 3)
        self.assertEqual(summary.violations, ())
        self.assertTrue(summary.ok)

    def test_other_comment_marks_are_valid_headers(self) -> None:
        cases = {
            "slash.py": "// Copyright (c) 2026 The Ormas team\n// SPDX-License-Identifier: MIT\n",
            "block.go": "/* Copyright (c) 2026 The Ormas team */\n",
            "sql.sql": "-- Copyright (c) 2026 The Ormas team\n",
            "ini.ini": "; Copyright (c) 2026 The Ormas team\n",
            "tex.tex": "% Copyright (c) 2026 The Ormas team\n",
            "html.html": "<!-- Copyright (c) 2026 The Ormas team -->\n",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                summary = checkLicenseHeaders({name: text + "\nbody\n"}, text)
                self.assertTrue(summary.ok, summary.violations)


class TestMissingHeader(unittest.TestCase):
    def test_file_starting_with_code(self) -> None:
        files = {"a.py": "import os\n\nprint(os.name)\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.total_files, 1)
        self.assertEqual(summary.compliant_files, 0)
        self.assertEqual(summary.counts[MISSING_HEADER], 1)
        self.assertEqual(
            summary.violations,
            (LicenseViolation("a.py", MISSING_HEADER, HEADER_TEXT, ""),),
        )

    def test_various_non_comment_first_lines(self) -> None:
        files = {
            "import.py": "import os\n",
            "brace.go": "package main\n",
            "doctype.html": "<!doctype html>\n",
            "json.json": "{\"a\": 1}\n",
            "docstring.py": "\"\"\"Module docstring.\"\"\"\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.counts[MISSING_HEADER], 5)
        self.assertTrue(all(v.found == "" for v in summary.violations))
        self.assertEqual(paths(summary), sorted(files))

    def test_whitespace_only_file_is_skipped_not_missing(self) -> None:
        for text in ("", "\n", "   \n\t\n", "\r\n\r\n", "\ufeff\n"):
            with self.subTest(text=text):
                summary = checkLicenseHeaders({"a.py": text}, HEADER)
                self.assertEqual(summary.violations, ())
                self.assertEqual(summary.skipped_files, ("a.py",))
                self.assertEqual(summary.total_files, 0)
                self.assertEqual(summary.compliant_files, 0)
                self.assertTrue(summary.ok)

    def test_missing_headers_are_sorted_by_path(self) -> None:
        files = {
            "z.py": "print('z')\n",
            "a.py": "print('a')\n",
            "pkg/m.py": "print('m')\n",
            "pkg/b.py": "print('b')\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(paths(summary), ["a.py", "pkg/b.py", "pkg/m.py", "z.py"])
        self.assertEqual(summary.counts[MISSING_HEADER], 4)
        self.assertEqual(summary.total_files, 4)
        self.assertEqual(summary.compliant_files, 0)


class TestMismatchedHeader(unittest.TestCase):
    def test_different_license_on_second_line(self) -> None:
        files = {
            "a.py": "# Copyright (c) 2026 The Ormas team\n"
            "# SPDX-License-Identifier: Apache-2.0\n\nprint(1)\n"
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
        violation = summary.violations[0]
        self.assertEqual(violation.path, "a.py")
        self.assertEqual(violation.expected, HEADER_TEXT)
        self.assertEqual(
            violation.found,
            "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: Apache-2.0",
        )

    def test_different_wording_is_mismatched(self) -> None:
        files = {"a.py": "# Copyright 2025 Someone Else\n# Licensed under MIT\n\nx = 1\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(
            summary.violations,
            (
                LicenseViolation(
                    "a.py",
                    MISMATCHED_HEADER,
                    HEADER_TEXT,
                    "# Copyright 2025 Someone Else\n# Licensed under MIT",
                ),
            ),
        )

    def test_different_interior_spacing_or_case_is_mismatched(self) -> None:
        files = {
            "spacing.py": "# Copyright  (c) 2026 The Ormas team\n# SPDX-License-Identifier: MIT\n\nx = 1\n",
            "case.py": "# copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: MIT\n\nx = 1\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER, MISMATCHED_HEADER])
        self.assertEqual(paths(summary), ["case.py", "spacing.py"])

    def test_extra_comment_line_after_expected_header_is_mismatched(self) -> None:
        for text in (HEADER + "# extra line\n\nx = 1\n", HEADER + "# extra line\n"):
            with self.subTest(text=text):
                summary = checkLicenseHeaders({"a.py": text}, HEADER)
                self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
                self.assertEqual(summary.violations[0].found, HEADER_TEXT + "\n# extra line")

    def test_comment_above_expected_header_is_part_of_the_header(self) -> None:
        files = {"a.py": "# generated by tool\n" + HEADER + "\nx = 1\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
        self.assertEqual(
            summary.violations[0].found,
            "# generated by tool\n" + HEADER_TEXT,
        )

    def test_comment_after_a_blank_line_is_body_text(self) -> None:
        # The blank line ends the header run, so a later comment is ignored.
        files = {"a.py": HEADER + "\n# a comment in the body\nx = 1\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertTrue(summary.ok, summary.violations)
        self.assertEqual(summary.compliant_files, 1)

    def test_stale_header_followed_by_blank_line_and_comment(self) -> None:
        # Only the lines before the blank line are the header.
        files = {"a.py": HEADER_LINES[0] + "\n\n# a comment in the body\nx = 1\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [STALE_HEADER])
        self.assertEqual(summary.violations[0].found, HEADER_LINES[0])

    def test_leading_blank_line_before_header_is_ignored_not_mismatch(self) -> None:
        files = {"a.py": "\n" + HEADER + "x = 1\n"}
        self.assertTrue(checkLicenseHeaders(files, HEADER).ok)

    def test_found_text_is_whitespace_normalised(self) -> None:
        files = {"a.py": "  # Copyright (c) 2026 The Ormas team \n\t# SPDX-License-Identifier: GPL-3.0\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(
            summary.violations[0].found,
            "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: GPL-3.0",
        )

    def test_mismatch_on_first_line(self) -> None:
        files = {"a.py": "// Copyright (c) 2026 The Ormas team\n// SPDX-License-Identifier: MIT\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
        self.assertEqual(
            summary.violations[0].found,
            "// Copyright (c) 2026 The Ormas team\n// SPDX-License-Identifier: MIT",
        )


class TestStaleHeader(unittest.TestCase):
    def test_older_prefix_of_expected_header_is_stale(self) -> None:
        files = {"a.py": "# Copyright (c) 2026 The Ormas team\n\nprint(1)\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(
            summary.violations,
            (
                LicenseViolation(
                    "a.py",
                    STALE_HEADER,
                    HEADER_TEXT,
                    "# Copyright (c) 2026 The Ormas team",
                ),
            ),
        )
        self.assertEqual(summary.counts[STALE_HEADER], 1)

    def test_stale_when_code_directly_follows_shorter_header(self) -> None:
        files = {"a.py": "# Copyright (c) 2026 The Ormas team\nprint(1)\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [STALE_HEADER])

    def test_three_line_expected_header_stale_at_one_or_two_lines(self) -> None:
        expected = (
            "# Copyright (c) 2026 The Ormas team\n"
            "# All rights reserved.\n"
            "# SPDX-License-Identifier: MIT\n"
        )
        files = {
            "one.py": "# Copyright (c) 2026 The Ormas team\n\nx = 1\n",
            "two.py": "# Copyright (c) 2026 The Ormas team\n# All rights reserved.\n\nx = 1\n",
            "full.py": expected + "\nx = 1\n",
        }

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(paths(summary), ["one.py", "two.py"])
        self.assertEqual(kinds(summary), [STALE_HEADER, STALE_HEADER])
        self.assertEqual(summary.violations[0].found, "# Copyright (c) 2026 The Ormas team")
        self.assertEqual(
            summary.violations[1].found,
            "# Copyright (c) 2026 The Ormas team\n# All rights reserved.",
        )
        self.assertEqual(summary.compliant_files, 1)

    def test_prefix_that_skips_a_line_is_mismatched_not_stale(self) -> None:
        expected = (
            "# Copyright (c) 2026 The Ormas team\n"
            "# All rights reserved.\n"
            "# SPDX-License-Identifier: MIT\n"
        )
        files = {"a.py": "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: MIT\n\nx = 1\n"}

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])

    def test_partial_first_line_is_mismatched(self) -> None:
        files = {"a.py": "# Copyright (c) 2026 The Ormas\n\nx = 1\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])

    def test_single_comment_line_matching_first_line_of_longer_header_is_stale(self) -> None:
        summary = checkLicenseHeaders(
            {"a.py": "# Copyright (c) 2026 The Ormas team\n"},
            HEADER,
        )

        self.assertEqual(kinds(summary), [STALE_HEADER])
        self.assertEqual(summary.violations[0].found, "# Copyright (c) 2026 The Ormas team")

    def test_single_line_expected_header_only_matches_exactly(self) -> None:
        expected = "# SPDX-License-Identifier: MIT"
        files = {
            "ok.py": expected + "\n\nprint(1)\n",
            "partial.py": "# SPDX-License\n\nprint(1)\n",
            "extra.py": expected + "\n# more\n\nprint(1)\n",
            "other.py": "# SPDX-License-Identifier: Apache-2.0\n\nprint(1)\n",
        }

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(paths(summary), ["extra.py", "other.py", "partial.py"])
        self.assertEqual(
            kinds(summary), [MISMATCHED_HEADER, MISMATCHED_HEADER, MISMATCHED_HEADER]
        )


class TestSummaryCounts(unittest.TestCase):
    def test_mixed_files(self) -> None:
        files = {
            "ok1.py": HEADER + "\nx = 1\n",
            "ok2.py": HEADER + "\ny = 2\n",
            "missing.py": "print('missing')\n",
            "mismatch.py": "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: Apache-2.0\n\nz = 3\n",
            "stale.py": "# Copyright (c) 2026 The Ormas team\n\nw = 4\n",
            "empty.py": "",
            "blank.py": "\n  \n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.total_files, 5)
        self.assertEqual(summary.compliant_files, 2)
        self.assertEqual(summary.counts, {MISSING_HEADER: 1, MISMATCHED_HEADER: 1, STALE_HEADER: 1})
        self.assertEqual(summary.skipped_files, ("blank.py", "empty.py"))
        self.assertFalse(summary.ok)
        self.assertEqual(
            [(v.kind, v.path) for v in summary.violations],
            [
                (MISSING_HEADER, "missing.py"),
                (MISMATCHED_HEADER, "mismatch.py"),
                (STALE_HEADER, "stale.py"),
            ],
        )

    def test_violations_are_sorted_by_kind_then_path(self) -> None:
        files = {
            "z.py": "# Copyright (c) 2026 The Ormas team\n\nz = 1\n",
            "a.py": HEADER + "# extra\n\nx = 2\n",
            "m.py": "def f():\n    pass\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(
            [(v.kind, v.path) for v in summary.violations],
            [
                (MISSING_HEADER, "m.py"),
                (MISMATCHED_HEADER, "a.py"),
                (STALE_HEADER, "z.py"),
            ],
        )
        self.assertEqual(list(summary.counts), list(VIOLATION_KINDS))

    def test_counts_always_cover_all_kinds(self) -> None:
        summary = checkLicenseHeaders({"a.py": HEADER + "x = 1\n"}, HEADER)
        self.assertEqual(summary.counts, {kind: 0 for kind in VIOLATION_KINDS})
        self.assertEqual(list(summary.counts), list(VIOLATION_KINDS))

    def test_total_is_compliant_plus_violations(self) -> None:
        files = {
            "ok.py": HEADER + "x = 1\n",
            "missing.py": "x = 1\n",
            "stale.py": HEADER_LINES[0] + "\n",
            "mismatch.py": "# other\n",
            "blank.py": "\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.total_files, summary.compliant_files + len(summary.violations))
        self.assertEqual(summary.total_files, 4)


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self) -> None:
        files = {
            "b.py": "print('missing')\n",
            "a.py": "# Copyright (c) 2026 The Ormas team\n\nx = 1\n",
            "ok.py": HEADER + "y = 2\n",
            "m.py": "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: BSD-3-Clause\n",
        }

        first = checkLicenseHeaders(files, HEADER)
        second = checkLicenseHeaders(files, HEADER)

        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_input_order_does_not_affect_result(self) -> None:
        items = [
            ("z.py", "print('missing')\n"),
            ("a.py", HEADER + "# extra\n\nx = 1\n"),
            ("m.py", "# Copyright (c) 2026 The Ormas team\n\nx = 1\n"),
            ("ok.py", HEADER + "y = 2\n"),
        ]

        forward = checkLicenseHeaders(dict(items), HEADER)
        backward = checkLicenseHeaders(dict(reversed(items)), HEADER)

        self.assertEqual(forward, backward)
        self.assertEqual(paths(forward), ["z.py", "a.py", "m.py"])
        self.assertEqual(kinds(forward), [MISSING_HEADER, MISMATCHED_HEADER, STALE_HEADER])

    def test_creation_order_on_disk_does_not_affect_result(self) -> None:
        contents = {
            "z.py": "print('missing')\n",
            "a.py": "# Copyright (c) 2026 The Ormas team\n\nx = 1\n",
            "pkg/ok.py": HEADER + "y = 2\n",
            "pkg/m.py": "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: BSD-3-Clause\n",
        }
        with tempfile.TemporaryDirectory() as first_tmp, tempfile.TemporaryDirectory() as second_tmp:
            first = Path(first_tmp) / "repo"
            second = Path(second_tmp) / "repo"
            for root, order in ((first, list(contents)), (second, list(reversed(contents)))):
                for rel in order:
                    path = root / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(contents[rel], encoding="utf-8")

            self.assertEqual(
                checkLicenseHeaders(first, HEADER),
                checkLicenseHeaders(second, HEADER),
            )


class TestFileInputForms(unittest.TestCase):
    def test_bytes_content_is_decoded_as_utf8_with_replacement(self) -> None:
        files = {
            "good.py": (HEADER + "x = 1\n").encode("utf-8"),
            "bad.py": b"\xff\xfe\nprint('missing')\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISSING_HEADER])
        self.assertEqual(paths(summary), ["bad.py"])
        self.assertEqual(summary.compliant_files, 1)

    def test_bom_in_bytes_is_ignored(self) -> None:
        files = {"a.py": b"\xef\xbb\xbf" + HEADER.encode("utf-8") + b"x = 1\n"}
        self.assertTrue(checkLicenseHeaders(files, HEADER).ok)

    def test_sequence_of_lines_content(self) -> None:
        files = {
            "ok.py": ["# Copyright (c) 2026 The Ormas team", "# SPDX-License-Identifier: MIT", "", "x = 1"],
            "stale.py": [b"# Copyright (c) 2026 The Ormas team", b"", b"x = 1"],
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(paths(summary), ["stale.py"])
        self.assertEqual(kinds(summary), [STALE_HEADER])

    def test_sequence_of_lines_with_bad_entry_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkLicenseHeaders({"a.py": ["# ok", 7]}, HEADER)

    def test_mapping_content_with_text_content_source_keys(self) -> None:
        for field in ("text", "content", "source"):
            with self.subTest(field=field):
                files = {"a.py": {field: HEADER + "x = 1\n"}}
                self.assertTrue(checkLicenseHeaders(files, HEADER).ok)

    def test_mapping_without_text_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            checkLicenseHeaders({"a.py": {"other": HEADER}}, HEADER)

    def test_bad_content_type_raises_type_error(self) -> None:
        for bad in (42, 3.5, object(), {1, 2}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    checkLicenseHeaders({"a.py": bad}, HEADER)

    def test_non_string_mapping_key_raises_type_error(self) -> None:
        for key in (1, None, ("a.py",), b"a.py"):
            with self.subTest(key=key):
                with self.assertRaises(TypeError):
                    checkLicenseHeaders({key: HEADER}, HEADER)

    def test_bad_files_type_raises_type_error(self) -> None:
        for bad in (42, None, 3.5, b"HEADER", ["a.py"], ("a.py",), {"a.py"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    checkLicenseHeaders(bad, HEADER)

    def test_empty_file_placeholder_reads_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ok.py").write_text(HEADER + "x = 1\n", encoding="utf-8")
            (root / "missing.py").write_text("print('missing')\n", encoding="utf-8")
            summary = checkLicenseHeaders(
                {str(root / "ok.py"): None, str(root / "missing.py"): "<file>"},
                HEADER,
            )
            self.assertEqual(kinds(summary), [MISSING_HEADER])
            self.assertTrue(paths(summary)[0].endswith("missing.py"))

    def test_none_content_for_missing_path_is_skipped(self) -> None:
        summary = checkLicenseHeaders({"missing/a.py": None, "missing/b.py": "<file>"}, HEADER)
        self.assertEqual(summary.violations, ())
        self.assertEqual(summary.total_files, 0)

    def test_none_content_for_directory_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = checkLicenseHeaders({tmp: None}, HEADER)
            self.assertEqual(summary.total_files, 0)
            self.assertEqual(summary.violations, ())

    def test_keys_are_normalised_to_posix_paths(self) -> None:
        files = {
            "./a.py": "print('missing')\n",
            "pkg\\b.py": "print('missing')\n",
            "pkg//c.py": "print('missing')\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(paths(summary), ["a.py", "pkg//c.py", "pkg/b.py"])

    def test_duplicate_normalised_keys_keep_first_entry(self) -> None:
        files = {
            "a.py": HEADER + "ok = True\n",
            "./a.py": "print('missing')\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertTrue(summary.ok)
        self.assertEqual(summary.compliant_files, 1)

    def test_absolute_key_below_cwd_is_reported_relative(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp:
            path = Path(tmp) / "x.py"
            path.write_text("print('missing')\n", encoding="utf-8")
            summary = checkLicenseHeaders({str(path): None}, HEADER)
            self.assertEqual(paths(summary), [Path(tmp).name + "/x.py"])

    def test_absolute_key_outside_cwd_falls_back_to_basename(self) -> None:
        summary = checkLicenseHeaders({"/nonexistent-path/a.py": "print('missing')\n"}, HEADER)
        self.assertEqual(len(summary.violations), 1)
        self.assertEqual(summary.violations[0].kind, MISSING_HEADER)
        # The path is not below the current directory, so the host path is
        # not echoed and the base name is reported instead.
        self.assertEqual(summary.violations[0].path, "a.py")

    def test_absolute_key_content_is_checked_without_reading_disk(self) -> None:
        summary = checkLicenseHeaders({"/nonexistent-path/a.py": HEADER + "x = 1\n"}, HEADER)
        self.assertEqual(summary.violations, ())
        self.assertEqual(summary.compliant_files, 1)


class TestDirectoryInput(unittest.TestCase):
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

    def test_directory_path_walks_files_and_reports_relative_posix_paths(self) -> None:
        self.write("ok.py", HEADER + "x = 1\n")
        self.write("pkg/mod.ts", HEADER + "export const x = 1;\n")
        self.write("pkg/deep/missing.txt", "no header here\n")
        self.write(
            "mismatch.py",
            "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: Apache-2.0\n",
        )

        summary = checkLicenseHeaders(self.root, HEADER)

        self.assertEqual(summary.total_files, 4)
        self.assertEqual(summary.compliant_files, 2)
        self.assertEqual(paths(summary), ["pkg/deep/missing.txt", "mismatch.py"])
        self.assertEqual(kinds(summary), [MISSING_HEADER, MISMATCHED_HEADER])

    def test_directory_walk_accepts_string_path(self) -> None:
        self.write("a.py", "print('missing')\n")
        self.assertEqual(paths(checkLicenseHeaders(str(self.root), HEADER)), ["a.py"])

    def test_directory_walk_skips_ignored_directories(self) -> None:
        for ignored in (".git", ".venv", "venv", "node_modules", "__pycache__"):
            self.write(f"{ignored}/hidden.py", "print('missing')\n")
        self.write("ok.py", HEADER + "x = 1\n")

        summary = checkLicenseHeaders(self.root, HEADER)

        self.assertTrue(summary.ok, summary.violations)
        self.assertEqual(summary.total_files, 1)

    def test_directory_walk_skips_blank_files(self) -> None:
        self.write("empty.py", "")
        self.write("ok.py", HEADER + "x = 1\n")

        summary = checkLicenseHeaders(self.root, HEADER)

        self.assertEqual(summary.skipped_files, ("empty.py",))
        self.assertEqual(summary.total_files, 1)

    def test_directory_walk_skips_symlinks(self) -> None:
        outside_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(outside_tmp.cleanup)
        outside = Path(outside_tmp.name) / "outside.py"
        outside.write_text("print('missing')\n", encoding="utf-8")
        try:
            os.symlink(outside, self.root / "linked.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not supported")
        self.write("ok.py", HEADER + "x = 1\n")

        summary = checkLicenseHeaders(self.root, HEADER)

        self.assertEqual(summary.total_files, 1)
        self.assertTrue(summary.ok)

    def test_missing_directory_path_yields_empty_summary(self) -> None:
        summary = checkLicenseHeaders(self.root / "does-not-exist", HEADER)
        self.assertEqual(summary.total_files, 0)
        self.assertEqual(summary.violations, ())
        self.assertTrue(summary.ok)

    def test_single_file_path_is_read(self) -> None:
        path = self.write("a.py", "print('missing')\n")

        summary = checkLicenseHeaders(path, HEADER)

        self.assertEqual(summary.total_files, 1)
        self.assertEqual(summary.violations[0].kind, MISSING_HEADER)
        self.assertTrue(summary.violations[0].path.endswith("a.py"))


class TestExpectedHeaderValidation(unittest.TestCase):
    def test_empty_expected_header_raises_value_error(self) -> None:
        for expected in ("", "\n\n", "   \n\t", [], [""], ["  ", "  "], b"", b"  \n"):
            with self.subTest(expected=expected):
                with self.assertRaises(ValueError):
                    checkLicenseHeaders({"a.py": HEADER}, expected)

    def test_none_expected_header_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            checkLicenseHeaders({"a.py": HEADER}, None)

    def test_bad_expected_header_type_raises_type_error(self) -> None:
        for expected in (42, 3.5, object(), {"text": HEADER}, ["ok", 7]):
            with self.subTest(expected=expected):
                with self.assertRaises(TypeError):
                    checkLicenseHeaders({"a.py": HEADER}, expected)

    def test_expected_header_is_validated_before_files(self) -> None:
        # ``files`` would raise TypeError too; the header is checked first.
        with self.assertRaises(ValueError):
            checkLicenseHeaders(42, "")


class TestEdgeCases(unittest.TestCase):
    def test_unicode_header_and_content_round_trip(self) -> None:
        expected = "# Copyright © 2026 The Ormas team\n# SPDX-License-Identifier: MIT\n"
        files = {
            "ok.py": expected + "\nx = 'naïve'\n",
            "bad.py": "# Copyright © 2026 The Ormas team\n\nx = 1\n",
        }

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(kinds(summary), [STALE_HEADER])
        self.assertEqual(summary.violations[0].found, "# Copyright © 2026 The Ormas team")
        self.assertEqual(summary.compliant_files, 1)

    def test_cr_only_line_endings_are_split(self) -> None:
        files = {"a.py": "# Copyright (c) 2026 The Ormas team\r# SPDX-License-Identifier: MIT\rx = 1\r"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertTrue(summary.ok)

    def test_form_feed_inside_lines_is_whitespace(self) -> None:
        files = {"a.py": "# Copyright (c) 2026 The Ormas team\n\x0c# SPDX-License-Identifier: MIT\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertTrue(summary.ok)

    def test_very_long_header_line(self) -> None:
        long_line = "# " + "x" * 100_000
        expected = long_line + "\n# SPDX-License-Identifier: MIT\n"
        files = {"ok.py": expected + "y = 1\n", "stale.py": long_line + "\n"}

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(paths(summary), ["stale.py"])
        self.assertEqual(kinds(summary), [STALE_HEADER])

    def test_violation_records_do_not_contain_file_body(self) -> None:
        body_secret = "TOP_SECRET_VALUE_123"
        files = {"a.py": "TOKEN = '" + body_secret + "'\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertNotIn(body_secret, repr(summary))
        for violation in summary.violations:
            self.assertEqual(violation.found, "")

    def test_header_found_text_uses_stripped_lines(self) -> None:
        files = {
            "a.py": "\n   # Copyright (c) 2026 The Ormas team\n"
            "# SPDX-License-Identifier: Apache-2.0  \n\nx = 1\n"
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(
            summary.violations[0].found,
            "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: Apache-2.0",
        )

    def test_many_kinds_of_files_in_one_scan(self) -> None:
        files = {
            "ok.py": HEADER + "\nx = 1\n",
            "ok.ts": HEADER + "export const x = 1;\n",
            "empty.py": "",
            "blank.py": "\n\n",
            "missing.sh": "echo hello\n",
            "missing.txt": "plain text\n",
            "missing.rs": "fn main() {}\n",
            "mismatch.rs": "# Copyright (c) 2026 The Ormas team\n# SPDX-License-Identifier: Apache-2.0\n",
            "mismatch.go": HEADER + "// extra\n",
            "stale.rb": "# Copyright (c) 2026 The Ormas team\n\nputs 'hi'\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(summary.total_files, 8)
        self.assertEqual(summary.compliant_files, 2)
        self.assertEqual(summary.skipped_files, ("blank.py", "empty.py"))
        self.assertEqual(
            summary.counts,
            {MISSING_HEADER: 3, MISMATCHED_HEADER: 2, STALE_HEADER: 1},
        )
        self.assertEqual(
            [(v.kind, v.path) for v in summary.violations],
            [
                (MISSING_HEADER, "missing.rs"),
                (MISSING_HEADER, "missing.sh"),
                (MISSING_HEADER, "missing.txt"),
                (MISMATCHED_HEADER, "mismatch.go"),
                (MISMATCHED_HEADER, "mismatch.rs"),
                (STALE_HEADER, "stale.rb"),
            ],
        )

    def test_every_suffix_is_checked_regardless_of_language(self) -> None:
        files = {
            "README.md": HEADER,
            "data.txt": "no header at all\n",
            "Makefile": "all:\n\techo hi\n",
        }

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(paths(summary), ["Makefile", "data.txt"])
        self.assertEqual(kinds(summary), [MISSING_HEADER, MISSING_HEADER])
        self.assertEqual(summary.compliant_files, 1)

    def test_header_with_block_comment_continuation_lines(self) -> None:
        expected = "/*\n * Copyright (c) 2026 The Ormas team\n */\n"
        files = {
            "ok.c": expected + "int main(void) { return 0; }\n",
            "stale.c": "/*\n * Copyright (c) 2026 The Ormas team\n\nint main(void) { return 0; }\n",
            "mismatch.c": "/*\n * Copyright (c) 2025 Someone Else\n */\n",
            "code_first.c": "int main(void) { return 0; }\n",
        }

        summary = checkLicenseHeaders(files, expected)

        self.assertEqual(
            [(v.kind, v.path) for v in summary.violations],
            [
                (MISSING_HEADER, "code_first.c"),
                (MISMATCHED_HEADER, "mismatch.c"),
                (STALE_HEADER, "stale.c"),
            ],
        )
        self.assertEqual(summary.violations[2].found, "/*\n* Copyright (c) 2026 The Ormas team")
        self.assertEqual(summary.compliant_files, 1)

    def test_hash_bang_shebang_before_header_is_part_of_the_header(self) -> None:
        files = {"script.sh": "#!/bin/sh\n" + HEADER + "echo hi\n"}

        summary = checkLicenseHeaders(files, HEADER)

        self.assertEqual(kinds(summary), [MISMATCHED_HEADER])
        self.assertEqual(summary.violations[0].found, "#!/bin/sh\n" + HEADER_TEXT)


if __name__ == "__main__":
    unittest.main()
