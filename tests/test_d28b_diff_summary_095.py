import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_095 import (
    DiffSummary,
    ExtensionStats,
    FileDiffStats,
    parse_unified_diff,
    summarize_by_extension,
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
+import sys, re
+import json
 print(os)
@@ -10 +11 @@ def main():
-    return 1
+    return 0
diff --git a/README.md b/README.md
new file mode 100644
--- /dev/null
+++ b/README.md
@@ -0,0 +1,2 @@
+# Title
+text
diff --git a/old/Tool.PY b/old/Tool.PY
deleted file mode 100644
--- a/old/Tool.PY
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""


class TestParseUnifiedDiff(unittest.TestCase):
    def test_counts_per_path_sorted(self) -> None:
        self.assertEqual(
            parse_unified_diff(GIT_DIFF),
            (
                FileDiffStats("README.md", 2, 0),
                FileDiffStats("old/Tool.PY", 0, 2),
                FileDiffStats("src/app.py", 3, 2),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n\n"), ())

    def test_text_without_headers_is_ignored(self) -> None:
        self.assertEqual(parse_unified_diff("just some notes\nindex abc\n"), ())

    def test_header_lookalike_lines_inside_hunk(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- old rule\n"
            "-++ legacy\n"
            "+++ new rule\n"
            "+-- other\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStats("notes.txt", 2, 2),))

    def test_plain_diff_u_with_timestamps(self) -> None:
        diff = (
            "--- lib/util.c\t2026-01-01 10:00:00\n"
            "+++ lib/util.c\t2026-01-02 10:00:00\n"
            "@@ -5,2 +5,3 @@\n"
            " int x;\n"
            "+int y;\n"
            " int z;\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStats("lib/util.c", 1, 0),))

    def test_no_newline_marker_and_blank_context(self) -> None:
        diff = (
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "\n"
            " keep\n"
            "-end\n"
            "\\ No newline at end of file\n"
            "+end\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStats("f.txt", 1, 1),))

    def test_header_without_hunks_counts_zero(self) -> None:
        diff = "--- /dev/null\n+++ b/empty.txt\n"
        self.assertEqual(parse_unified_diff(diff), (FileDiffStats("empty.txt", 0, 0),))

    def test_repeated_path_is_merged(self) -> None:
        part = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(parse_unified_diff(part * 2), (FileDiffStats("x.py", 2, 2),))

    def test_crlf_line_endings(self) -> None:
        diff = "--- a/w.bat\r\n+++ b/w.bat\r\n@@ -1 +1,2 @@\r\n a\r\n+b\r\n"
        self.assertEqual(parse_unified_diff(diff), (FileDiffStats("w.bat", 1, 0),))

    def test_deterministic_regardless_of_input_order(self) -> None:
        first = "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-x\n+y\n"
        second = "--- a/a.py\n+++ b/a.py\n@@ -0,0 +1 @@\n+z\n"
        self.assertEqual(
            parse_unified_diff(first + second), parse_unified_diff(second + first)
        )

    def test_rejects_non_string(self) -> None:
        for value in (None, b"--- a\n", 3, ["--- a"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_unified_diff(value)  # type: ignore[arg-type]

    def test_malformed_inputs_raise(self) -> None:
        cases = {
            "missing +++": "--- a/x\n@@ -1 +1 @@\n",
            "ends after ---": "--- a/x\n",
            "hunk before header": "@@ -1 +1 @@\n-a\n+b\n",
            "bad hunk header": "--- a/x\n+++ b/x\n@@ -a +b @@\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n",
            "unexpected line": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n+b\n",
            "too many removed": "--- a/x\n+++ b/x\n@@ -1,0 +1,2 @@\n-a\n+b\n",
            "empty path": "--- \n+++ \n",
            "prefix only": "--- a/\n+++ b/\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
        }
        for name, diff in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                parse_unified_diff(diff)


class TestFileDiffStats(unittest.TestCase):
    def test_extension_is_lower_cased(self) -> None:
        self.assertEqual(FileDiffStats("a/B.PY", 0, 0).extension, ".py")
        self.assertEqual(FileDiffStats("Makefile", 0, 0).extension, "")
        self.assertEqual(FileDiffStats(".gitignore", 0, 0).extension, "")
        self.assertEqual(FileDiffStats("pkg.tar.gz", 0, 0).extension, ".gz")

    def test_is_frozen(self) -> None:
        stats = FileDiffStats("x.py", 1, 0)
        with self.assertRaises(FrozenInstanceError):
            stats.added = 2  # type: ignore[misc]

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            FileDiffStats("", 0, 0)
        with self.assertRaises(ValueError):
            FileDiffStats("x", -1, 0)
        with self.assertRaises(TypeError):
            FileDiffStats("x", True, 0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileDiffStats("x", 0, 1.5)  # type: ignore[arg-type]


class TestSummarizeByExtension(unittest.TestCase):
    def test_groups_and_sorts(self) -> None:
        files = [
            FileDiffStats("z.py", 1, 2),
            FileDiffStats("Makefile", 4, 0),
            FileDiffStats("a.PY", 3, 1),
            FileDiffStats("doc.md", 0, 5),
        ]
        self.assertEqual(
            summarize_by_extension(files),
            (
                ExtensionStats("", 1, 4, 0),
                ExtensionStats(".md", 1, 0, 5),
                ExtensionStats(".py", 2, 4, 3),
            ),
        )

    def test_empty(self) -> None:
        self.assertEqual(summarize_by_extension([]), ())

    def test_rejects_wrong_items(self) -> None:
        with self.assertRaises(TypeError):
            summarize_by_extension([("x.py", 1, 0)])  # type: ignore[list-item]


class TestSummarizeDiff(unittest.TestCase):
    def test_full_summary(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        self.assertIsInstance(summary, DiffSummary)
        self.assertEqual(summary.total_added, 5)
        self.assertEqual(summary.total_removed, 4)
        self.assertEqual(
            summary.extensions,
            (ExtensionStats(".md", 1, 2, 0), ExtensionStats(".py", 2, 3, 4)),
        )
        self.assertEqual(summary.files, parse_unified_diff(GIT_DIFF))

    def test_empty_summary(self) -> None:
        self.assertEqual(summarize_diff(""), DiffSummary((), (), 0, 0))


if __name__ == "__main__":
    unittest.main()
