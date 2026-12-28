import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_035 import (
    DiffSummary,
    ExtensionStat,
    FileDiffStat,
    parse_diff_stats,
    summarize_diff,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@ def main():
 import os
-import sys
+import sys, re
+import json

 print(os)
@@ -10,2 +11,1 @@
-old = 1
 keep = 2
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-Title
+New title
\\ No newline at end of file
"""


class TestParseDiffStats(unittest.TestCase):
    def test_counts_per_path_sorted(self) -> None:
        self.assertEqual(
            parse_diff_stats(GIT_DIFF),
            (
                FileDiffStat(path="README.md", added=1, removed=1),
                FileDiffStat(path="src/app.py", added=2, removed=2),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_diff_stats(""), ())
        self.assertEqual(parse_diff_stats("not a diff\njust text\n"), ())

    def test_new_and_deleted_files(self) -> None:
        diff = (
            "--- /dev/null\n"
            "+++ b/new.txt\n"
            "@@ -0,0 +1,2 @@\n"
            "+one\n"
            "+two\n"
            "--- a/gone.txt\n"
            "+++ /dev/null\n"
            "@@ -1,3 +0,0 @@\n"
            "-a\n"
            "-b\n"
            "-c\n"
        )
        self.assertEqual(
            parse_diff_stats(diff),
            (
                FileDiffStat(path="gone.txt", added=0, removed=3),
                FileDiffStat(path="new.txt", added=2, removed=0),
            ),
        )

    def test_plain_diff_u_with_timestamps(self) -> None:
        diff = (
            "--- lib/a.c\t2026-01-01 10:00:00.000000000 +0000\n"
            "+++ lib/a.c\t2026-01-02 10:00:00.000000000 +0000\n"
            "@@ -1,2 +1,2 @@\n"
            " int x;\n"
            "-int y;\n"
            "+long y;\n"
        )
        self.assertEqual(parse_diff_stats(diff), (FileDiffStat("lib/a.c", 1, 1),))

    def test_lines_resembling_headers_inside_hunk_are_counted(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- dashes\n"
            "-@@ fake\n"
            "+++ plus\n"
            "+@@ fake\n"
        )
        self.assertEqual(parse_diff_stats(diff), (FileDiffStat("notes.txt", 2, 2),))

    def test_blank_line_is_context_and_crlf_accepted(self) -> None:
        diff = "--- a/x\r\n+++ b/x\r\n@@ -1,2 +1,2 @@\r\n\r\n-a\r\n+b\r\n"
        self.assertEqual(parse_diff_stats(diff), (FileDiffStat("x", 1, 1),))

    def test_repeated_path_is_merged(self) -> None:
        chunk = "--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n-a\n+b\n+c\n"
        self.assertEqual(parse_diff_stats(chunk * 2), (FileDiffStat("x.py", 4, 2),))

    def test_file_header_without_hunks(self) -> None:
        self.assertEqual(parse_diff_stats("--- a/bin\n+++ b/bin\n"), (FileDiffStat("bin", 0, 0),))

    def test_order_independent_of_input_order(self) -> None:
        a = "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-x\n+y\n"
        b = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        self.assertEqual(parse_diff_stats(a + b), parse_diff_stats(b + a))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"--- a\n", ["--- a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_diff_stats(bad)  # type: ignore[arg-type]

    def test_malformed_inputs_raise(self) -> None:
        cases = {
            "minus without plus": "--- a/x\nnot plus\n",
            "minus at eof": "--- a/x\n",
            "plus without minus": "+++ b/x\n",
            "empty path": "--- \n+++ b/x\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
            "hunk before header": "@@ -1 +1 @@\n-a\n+b\n",
            "bad hunk header": "--- a/x\n+++ b/x\n@@ -a +1 @@\n",
            "empty hunk": "--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n",
            "start zero": "--- a/x\n+++ b/x\n@@ -0,1 +1 @@\n-a\n+b\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n",
            "interrupted hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\ndiff --git a/y b/y\n",
            "too many removed": "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n",
            "too many added": "--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n+a\n+b\n",
        }
        for name, diff in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                parse_diff_stats(diff)

    def test_stat_is_frozen(self) -> None:
        (stat,) = parse_diff_stats("--- a/x\n+++ b/x\n")
        with self.assertRaises(FrozenInstanceError):
            stat.added = 1  # type: ignore[misc]


class TestSummarizeDiff(unittest.TestCase):
    def test_groups_by_extension(self) -> None:
        diff = GIT_DIFF + (
            "--- a/docs/Guide.MD\n+++ b/docs/Guide.MD\n@@ -1 +1,3 @@\n a\n+b\n+c\n"
            "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
        )
        summary = summarize_diff(diff)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat(extension="", files=1, added=1, removed=1),
                ExtensionStat(extension=".md", files=2, added=3, removed=1),
                ExtensionStat(extension=".py", files=1, added=2, removed=2),
            ),
        )
        self.assertEqual([f.path for f in summary.files], ["Makefile", "README.md", "docs/Guide.MD", "src/app.py"])
        self.assertEqual((summary.total_added, summary.total_removed), (6, 4))

    def test_dotfile_and_multi_suffix(self) -> None:
        diff = (
            "--- a/.gitignore\n+++ b/.gitignore\n@@ -0,0 +1 @@\n+x\n"
            "--- a/pkg.tar.gz\n+++ b/pkg.tar.gz\n@@ -0,0 +1 @@\n+x\n"
        )
        self.assertEqual([e.extension for e in summarize_diff(diff).extensions], ["", ".gz"])

    def test_empty_summary(self) -> None:
        self.assertEqual(summarize_diff(""), DiffSummary(files=(), extensions=(), total_added=0, total_removed=0))

    def test_deterministic(self) -> None:
        self.assertEqual(summarize_diff(GIT_DIFF), summarize_diff(GIT_DIFF))

    def test_propagates_errors(self) -> None:
        with self.assertRaises(TypeError):
            summarize_diff(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summarize_diff("+++ b/x\n")


if __name__ == "__main__":
    unittest.main()
