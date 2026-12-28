import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_155 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileStat,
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
+import json
+import re
 print(os)
@@ -10 +11 @@ def main():
-    return 1
+    return 0
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1,2 +1,1 @@
-# Title
 Body
"""


class TestSummarizeDiff(unittest.TestCase):
    def test_counts_per_file_and_extension(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        self.assertEqual(
            summary.files,
            (
                FileStat(path="README.md", added=0, removed=1),
                FileStat(path="src/app.py", added=3, removed=2),
            ),
        )
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat(extension=".md", files=1, added=0, removed=1),
                ExtensionStat(extension=".py", files=1, added=3, removed=2),
            ),
        )
        self.assertEqual((summary.added, summary.removed), (3, 3))

    def test_empty_input_yields_empty_summary(self) -> None:
        for text in ("", "\n"):
            with self.subTest(text=text):
                summary = summarize_diff(text)
                self.assertEqual(summary, DiffSummary(files=(), extensions=()))
                self.assertEqual((summary.added, summary.removed), (0, 0))

    def test_metadata_only_input_yields_empty_summary(self) -> None:
        text = "commit abc\nAuthor: someone\n\n    message line\n"
        self.assertEqual(summarize_diff(text).files, ())

    def test_new_file_uses_new_path(self) -> None:
        text = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+a\n+b\n"
        self.assertEqual(summarize_diff(text).files, (FileStat("new.txt", 2, 0),))

    def test_deleted_file_uses_old_path(self) -> None:
        text = "--- a/old.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-gone\n"
        self.assertEqual(summarize_diff(text).files, (FileStat("old.txt", 0, 1),))

    def test_plain_diff_u_with_timestamps_and_no_prefix(self) -> None:
        text = (
            "--- lib/x.c\t2026-01-01 00:00:00\n"
            "+++ lib/x.c\t2026-01-02 00:00:00\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(summarize_diff(text).files, (FileStat("lib/x.c", 1, 1),))

    def test_header_like_lines_inside_hunk_are_counted(self) -> None:
        text = "--- a/f.txt\n+++ b/f.txt\n@@ -1,2 +1,2 @@\n--- x\n-@@ y\n++++ z\n+@@ w\n"
        self.assertEqual(summarize_diff(text).files, (FileStat("f.txt", 2, 2),))

    def test_no_newline_marker_is_ignored(self) -> None:
        text = (
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n"
            "\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        )
        self.assertEqual(summarize_diff(text).files, (FileStat("f", 1, 1),))

    def test_crlf_line_endings_are_accepted(self) -> None:
        text = "--- a/w.bat\r\n+++ b/w.bat\r\n@@ -1 +1,2 @@\r\n x\r\n+y\r\n"
        self.assertEqual(summarize_diff(text).files, (FileStat("w.bat", 1, 0),))

    def test_missing_trailing_newline_is_accepted(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b"
        self.assertEqual(summarize_diff(text).files, (FileStat("f", 1, 1),))

    def test_header_without_hunks_counts_zero(self) -> None:
        text = "--- a/bin.dat\n+++ b/bin.dat\n"
        self.assertEqual(summarize_diff(text).files, (FileStat("bin.dat", 0, 0),))

    def test_repeated_path_is_merged(self) -> None:
        section = "--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(summarize_diff(section * 2).files, (FileStat("f.py", 2, 2),))

    def test_ordering_is_independent_of_input_order(self) -> None:
        def section(name: str) -> str:
            return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-a\n+b\n"

        names = ["z.py", "a.txt", "m.py", "B.PY", "noext"]
        forward = summarize_diff("".join(section(n) for n in names))
        backward = summarize_diff("".join(section(n) for n in reversed(names)))
        self.assertEqual(forward, backward)
        self.assertEqual(
            [f.path for f in forward.files], ["B.PY", "a.txt", "m.py", "noext", "z.py"]
        )
        self.assertEqual(
            forward.extensions,
            (
                ExtensionStat("", 1, 1, 1),
                ExtensionStat(".py", 3, 3, 3),
                ExtensionStat(".txt", 1, 1, 1),
            ),
        )

    def test_extension_edge_cases(self) -> None:
        cases = {
            ".gitignore": "",
            "Makefile": "",
            "pkg.tar.GZ": ".gz",
            "dir.d/file": "",
            "a/b.Py": ".py",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(FileStat(path, 0, 0).extension, expected)

    def test_results_are_frozen(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        with self.assertRaises(FrozenInstanceError):
            summary.files[0].added = 99  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            summary.extensions[0].files = 99  # type: ignore[misc]


class TestSummarizeDiffErrors(unittest.TestCase):
    def assert_parse_error(self, text: str, line_number: int, fragment: str) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            summarize_diff(text)
        self.assertEqual(ctx.exception.line_number, line_number)
        self.assertIn(fragment, ctx.exception.reason)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input_raises_type_error(self) -> None:
        for value in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    summarize_diff(value)  # type: ignore[arg-type]

    def test_missing_plus_header(self) -> None:
        self.assert_parse_error("--- a/f\n@@ -1 +1 @@\n", 2, "expected '+++ '")
        self.assert_parse_error("--- a/f\n", 1, "missing '+++ '")

    def test_plus_header_without_minus_header(self) -> None:
        self.assert_parse_error("+++ b/f\n", 1, "without preceding")

    def test_hunk_before_file_header(self) -> None:
        self.assert_parse_error("@@ -1 +1 @@\n-a\n+b\n", 1, "before any file header")

    def test_malformed_hunk_headers(self) -> None:
        for header in ("@@ -1 +1", "@@ -a +1 @@", "@@ 1 1 @@", "@@ -1,2+1 @@"):
            with self.subTest(header=header):
                self.assert_parse_error(f"--- a/f\n+++ b/f\n{header}\n", 3, "malformed")

    def test_hunk_declaring_no_lines(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -0,0 +0,0 @@\n", 3, "no lines")

    def test_hunk_range_starting_at_zero(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -0,1 +1 @@\n", 3, "line 1 or later")

    def test_too_many_hunk_lines(self) -> None:
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1 +1,2 @@\n-a\n-b\n", 5, "more old lines"
        )
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1,2 +1 @@\n+a\n+b\n", 5, "more new lines"
        )

    def test_truncated_hunk(self) -> None:
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n", 4, "2 old and 2 new"
        )

    def test_unexpected_line_inside_hunk(self) -> None:
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n\n b\n", 5, "inside hunk"
        )

    def test_change_line_outside_hunk(self) -> None:
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n", 6, "outside of any hunk"
        )

    def test_both_paths_dev_null(self) -> None:
        self.assert_parse_error("--- /dev/null\n+++ /dev/null\n", 2, "/dev/null")

    def test_empty_path(self) -> None:
        self.assert_parse_error("--- a/\n+++ b/f\n", 1, "empty path")
        self.assert_parse_error("--- a/f\n+++ \t2026\n", 2, "empty path")


if __name__ == "__main__":
    unittest.main()
