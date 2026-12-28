import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_175 import (
    DiffSummary,
    ExtensionDiffStat,
    FileDiffStat,
    extension_of,
    summarize_unified_diff,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-import sys
+import re
+import json

@@ -10,2 +11,2 @@ def main():
-    return 1
+    return 0
     pass
diff --git a/README.MD b/README.MD
--- a/README.MD
+++ b/README.MD
@@ -1 +1,2 @@
 Title
+More text
diff --git a/lib/util.py b/lib/util.py
deleted file mode 100644
--- a/lib/util.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def helper():
-    pass
"""


class TestSummarizeHappyPath(unittest.TestCase):
    def test_per_file_counts_sorted_by_path(self) -> None:
        summary = summarize_unified_diff(GIT_DIFF)
        self.assertEqual(
            summary.files,
            (
                FileDiffStat("README.MD", ".md", 1, 0),
                FileDiffStat("lib/util.py", ".py", 0, 2),
                FileDiffStat("src/app.py", ".py", 3, 2),
            ),
        )

    def test_per_extension_counts_and_totals(self) -> None:
        summary = summarize_unified_diff(GIT_DIFF)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionDiffStat(".md", 1, 1, 0),
                ExtensionDiffStat(".py", 2, 3, 4),
            ),
        )
        self.assertEqual((summary.total_added, summary.total_removed), (4, 4))

    def test_new_file_uses_new_path(self) -> None:
        diff = "--- /dev/null\n+++ b/docs/new.txt\n@@ -0,0 +1,2 @@\n+a\n+b\n"
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("docs/new.txt", ".txt", 2, 0),))

    def test_plain_diff_u_headers_with_timestamps(self) -> None:
        diff = (
            "--- old/config.ini\t2026-01-01 00:00:00.000000000 +0000\n"
            "+++ new/config.ini\t2026-01-02 00:00:00.000000000 +0000\n"
            "@@ -1,2 +1,2 @@\n"
            "-x=1\n"
            "+x=2\n"
            " y=3\n"
        )
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("new/config.ini", ".ini", 1, 1),))

    def test_repeated_path_is_merged(self) -> None:
        chunk = "--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n-old\n+new\n"
        summary = summarize_unified_diff(chunk + chunk)
        self.assertEqual(summary.files, (FileDiffStat("x.c", ".c", 2, 2),))
        self.assertEqual(summary.extensions, (ExtensionDiffStat(".c", 1, 2, 2),))

    def test_body_lines_resembling_headers_are_counted(self) -> None:
        diff = "--- a/notes\n+++ b/notes\n@@ -1 +1 @@\n--- a/fake\n+++ b/fake\n"
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("notes", "", 1, 1),))

    def test_no_newline_marker_and_crlf_are_ignored(self) -> None:
        diff = (
            "--- a/a.txt\r\n+++ b/a.txt\r\n@@ -1 +1 @@\r\n-a\r\n"
            "\\ No newline at end of file\r\n+b\r\n"
        )
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("a.txt", ".txt", 1, 1),))

    def test_empty_line_in_hunk_is_context(self) -> None:
        diff = "--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n\n-x\n+y\n"
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("a.py", ".py", 1, 1),))

    def test_header_without_hunks_counts_zero(self) -> None:
        summary = summarize_unified_diff("--- a/empty.md\n+++ b/empty.md\n")
        self.assertEqual(summary.files, (FileDiffStat("empty.md", ".md", 0, 0),))

    def test_binary_and_metadata_lines_are_ignored(self) -> None:
        diff = "diff --git a/img.png b/img.png\nBinary files a/img.png and b/img.png differ\n"
        self.assertEqual(summarize_unified_diff(diff), DiffSummary((), (), 0, 0))


class TestSummarizeEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(summarize_unified_diff(""), DiffSummary((), (), 0, 0))

    def test_zero_count_hunk_has_no_body(self) -> None:
        diff = "--- a/a.py\n+++ b/a.py\n@@ -0,0 +0,0 @@\n"
        summary = summarize_unified_diff(diff)
        self.assertEqual(summary.files, (FileDiffStat("a.py", ".py", 0, 0),))

    def test_output_is_deterministic_regardless_of_file_order(self) -> None:
        first = "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-1\n+2\n"
        second = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1,2 @@\n 1\n+2\n"
        self.assertEqual(
            summarize_unified_diff(first + second),
            summarize_unified_diff(second + first),
        )

    def test_result_is_frozen(self) -> None:
        summary = summarize_unified_diff(GIT_DIFF)
        with self.assertRaises(FrozenInstanceError):
            summary.total_added = 0  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            summary.files[0].added = 0  # type: ignore[misc]


class TestSummarizeInvalidInput(unittest.TestCase):
    def assert_invalid(self, diff: str, message: str) -> None:
        with self.assertRaisesRegex(ValueError, message):
            summarize_unified_diff(diff)

    def test_non_string_input(self) -> None:
        for value in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                summarize_unified_diff(value)  # type: ignore[arg-type]

    def test_minus_header_without_plus_header(self) -> None:
        self.assert_invalid("--- a/x.py\n@@ -1 +1 @@\n", "not followed by")
        self.assert_invalid("--- a/x.py", "not followed by")

    def test_plus_header_without_minus_header(self) -> None:
        self.assert_invalid("+++ b/x.py\n", "outside a hunk")

    def test_missing_path(self) -> None:
        self.assert_invalid("--- \n+++ b/x.py\n", "missing path")

    def test_both_paths_dev_null(self) -> None:
        self.assert_invalid("--- /dev/null\n+++ /dev/null\n", "both paths")

    def test_hunk_before_file_header(self) -> None:
        self.assert_invalid("@@ -1 +1 @@\n-a\n+b\n", "before any file header")

    def test_malformed_hunk_header(self) -> None:
        for header in ("@@ -1 +1", "@@ -a,1 +1 @@", "@@ 1,1 1,1 @@"):
            with self.subTest(header=header):
                self.assert_invalid(f"--- a/x\n+++ b/x\n{header}\n", "malformed hunk")

    def test_truncated_hunk(self) -> None:
        self.assert_invalid("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n", "truncated")

    def test_too_many_added_lines(self) -> None:
        self.assert_invalid(
            "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n+b\n+c\n+d\n", "outside a hunk"
        )

    def test_unexpected_line_inside_hunk(self) -> None:
        self.assert_invalid("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?bad\n", "unexpected hunk line")

    def test_removed_line_when_old_side_exhausted(self) -> None:
        self.assert_invalid("--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n", "unexpected hunk line")


class TestExtensionOf(unittest.TestCase):
    def test_extensions(self) -> None:
        cases = {
            "src/app.py": ".py",
            "README.MD": ".md",
            "archive.tar.gz": ".gz",
            "Makefile": "",
            ".gitignore": "",
            "dir.d/file": "",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(extension_of(path), expected)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
