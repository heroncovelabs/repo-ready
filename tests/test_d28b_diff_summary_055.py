import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_055 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileDiffStat,
    parse_unified_diff,
    summarize_diff,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-import sys
+import sys  # noqa
+import re
 print(os)
@@ -10 +11,0 @@ def main():
-    pass
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-Hello
+Hello, world
diff --git a/lib/util.PY b/lib/util.PY
--- a/lib/util.PY
+++ b/lib/util.PY
@@ -0,0 +1,2 @@
+x = 1
+y = 2
"""


class TestParseUnifiedDiff(unittest.TestCase):
    def test_counts_per_path_sorted(self) -> None:
        self.assertEqual(
            parse_unified_diff(GIT_DIFF),
            (
                FileDiffStat(path="README.md", added=1, removed=1),
                FileDiffStat(path="lib/util.PY", added=2, removed=0),
                FileDiffStat(path="src/app.py", added=2, removed=2),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n"), ())

    def test_ignores_text_outside_file_sections(self) -> None:
        self.assertEqual(parse_unified_diff("commit abc\nAuthor: someone\n\n"), ())

    def test_new_and_deleted_files(self) -> None:
        diff = (
            "--- /dev/null\n"
            "+++ b/new.txt\n"
            "@@ -0,0 +1 @@\n"
            "+fresh\n"
            "--- a/gone.txt\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-old\n"
            "-older\n"
        )
        self.assertEqual(
            parse_unified_diff(diff),
            (
                FileDiffStat(path="gone.txt", added=0, removed=2),
                FileDiffStat(path="new.txt", added=1, removed=0),
            ),
        )

    def test_strips_timestamps_and_handles_crlf(self) -> None:
        diff = (
            "--- old/a.c\t2026-01-01 00:00:00\r\n"
            "+++ new/a.c\t2026-01-02 00:00:00\r\n"
            "@@ -1 +1 @@\r\n"
            "-int x;\r\n"
            "+int y;\r\n"
        )
        self.assertEqual(
            parse_unified_diff(diff), (FileDiffStat(path="new/a.c", added=1, removed=1),)
        )

    def test_hunk_lines_resembling_headers_are_counted(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- dashes\n"
            "+++ pluses\n"
            "-@@ not a hunk\n"
            "+@@ still not\n"
        )
        self.assertEqual(
            parse_unified_diff(diff),
            (FileDiffStat(path="notes.txt", added=2, removed=2),),
        )

    def test_no_newline_marker_and_blank_context(self) -> None:
        diff = (
            "--- a/f\n"
            "+++ b/f\n"
            "@@ -1,2 +1,2 @@\n"
            "\n"
            "-a\n"
            "\\ No newline at end of file\n"
            "+b\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStat(path="f", added=1, removed=1),))

    def test_file_header_without_hunks(self) -> None:
        diff = "--- a/mode.sh\n+++ b/mode.sh\n"
        self.assertEqual(
            parse_unified_diff(diff), (FileDiffStat(path="mode.sh", added=0, removed=0),)
        )

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_unified_diff(GIT_DIFF), parse_unified_diff(GIT_DIFF))


class TestInvalidInput(unittest.TestCase):
    def assert_parse_error(self, diff: str, fragment: str, line_number: int) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff(diff)
        self.assertIn(fragment, str(ctx.exception))
        self.assertEqual(ctx.exception.line_number, line_number)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_unified_diff(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DiffParseError, ValueError))

    def test_minus_header_without_plus_header(self) -> None:
        self.assert_parse_error("--- a/x\n@@ -1 +1 @@\n", "not followed by '+++'", 1)
        self.assert_parse_error("--- a/x", "not followed by '+++'", 1)

    def test_both_sides_dev_null(self) -> None:
        self.assert_parse_error("--- /dev/null\n+++ /dev/null\n", "/dev/null", 1)

    def test_empty_path(self) -> None:
        self.assert_parse_error("--- a/\n+++ b/x\n", "empty path", 1)
        self.assert_parse_error("--- a/x\n+++ \n", "empty path", 2)

    def test_duplicate_file_section(self) -> None:
        diff = "--- a/x\n+++ b/x\n--- a/x\n+++ b/x\n"
        self.assert_parse_error(diff, "duplicate file section", 3)

    def test_hunk_before_file_header(self) -> None:
        self.assert_parse_error("@@ -1 +1 @@\n-a\n+b\n", "before any file header", 1)

    def test_hunk_after_diff_line_without_file_header(self) -> None:
        diff = "--- a/x\n+++ b/x\ndiff --git a/y b/y\n@@ -1 +1 @@\n-a\n+b\n"
        self.assert_parse_error(diff, "before any file header", 4)

    def test_malformed_hunk_header(self) -> None:
        self.assert_parse_error("--- a/x\n+++ b/x\n@@ -a +1 @@\n", "malformed hunk header", 3)

    def test_empty_hunk(self) -> None:
        self.assert_parse_error("--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n", "declares no lines", 3)

    def test_truncated_hunk(self) -> None:
        self.assert_parse_error("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n", "truncated", 3)

    def test_hunk_body_exceeds_header(self) -> None:
        diff = "--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n+b\n a\n"
        self.assert_parse_error(diff, "exceeds the counts", 5)

    def test_unexpected_line_in_hunk(self) -> None:
        self.assert_parse_error("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n", "unexpected line", 4)


class TestSummarizeDiff(unittest.TestCase):
    def test_aggregates_by_extension(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat(extension=".md", files=1, added=1, removed=1),
                ExtensionStat(extension=".py", files=2, added=4, removed=2),
            ),
        )
        self.assertEqual(summary.total_added, 5)
        self.assertEqual(summary.total_removed, 3)

    def test_files_without_extension_group_under_empty_string(self) -> None:
        diff = (
            "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
            "--- a/.gitignore\n+++ b/.gitignore\n@@ -0,0 +1 @@\n+*.pyc\n"
        )
        summary = summarize_diff(diff)
        self.assertEqual(
            summary.extensions, (ExtensionStat(extension="", files=2, added=2, removed=1),)
        )

    def test_extension_uses_last_suffix(self) -> None:
        self.assertEqual(FileDiffStat("dist/pkg.tar.GZ", 0, 0).extension, ".gz")
        self.assertEqual(FileDiffStat("dir.d/file", 0, 0).extension, "")

    def test_empty_summary(self) -> None:
        summary = summarize_diff("")
        self.assertEqual(summary, DiffSummary(files=(), extensions=()))
        self.assertEqual(summary.total_added, 0)
        self.assertEqual(summary.total_removed, 0)

    def test_summary_propagates_errors(self) -> None:
        with self.assertRaises(DiffParseError):
            summarize_diff("@@ -1 +1 @@\n")
        with self.assertRaises(TypeError):
            summarize_diff(None)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        with self.assertRaises(FrozenInstanceError):
            summary.files[0].added = 99  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            summary.extensions[0].files = 0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
