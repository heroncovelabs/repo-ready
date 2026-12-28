import unittest

from repo_ready.d28b_diff_summary_145 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileStat,
    parse_diff,
    path_extension,
    summarize_diff,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import json
+import re
 print(os)
diff --git a/README.md b/README.md
new file mode 100644
--- /dev/null
+++ b/README.md
@@ -0,0 +1,2 @@
+# Title
+text
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""


class TestPathExtension(unittest.TestCase):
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
                self.assertEqual(path_extension(path), expected)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            path_extension(None)  # type: ignore[arg-type]


class TestParseDiff(unittest.TestCase):
    def test_git_diff_counts_sorted_by_path(self) -> None:
        self.assertEqual(
            parse_diff(GIT_DIFF),
            (
                FileStat("README.md", added=2, removed=0),
                FileStat("old.py", added=0, removed=2),
                FileStat("src/app.py", added=2, removed=1),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(parse_diff(""), ())
        self.assertEqual(parse_diff("\n"), ())

    def test_plain_unified_diff_with_timestamps(self) -> None:
        diff = (
            "--- a.txt\t2024-01-01 00:00:00\n"
            "+++ a.txt\t2024-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "+new\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("a.txt", 1, 1),))

    def test_crlf_line_endings(self) -> None:
        diff = "--- a/x.c\r\n+++ b/x.c\r\n@@ -1,0 +1,1 @@\r\n+int x;\r\n"
        self.assertEqual(parse_diff(diff), (FileStat("x.c", 1, 0),))

    def test_content_resembling_headers_is_counted(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- removed dashes\n"
            "-diff --git a/x b/x\n"
            "+++ added pluses\n"
            "+@@ not a hunk @@\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("notes.txt", 2, 2),))

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = (
            "--- a/f\n"
            "+++ b/f\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "\\ No newline at end of file\n"
            "+b\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("f", 1, 1),))

    def test_multiple_hunks_and_context(self) -> None:
        diff = (
            "--- a/m.py\n"
            "+++ b/m.py\n"
            "@@ -1,2 +1,2 @@\n"
            " keep\n"
            "-a\n"
            "+b\n"
            "@@ -10,1 +10,3 @@\n"
            " keep\n"
            "+c\n"
            "+d\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("m.py", 3, 1),))

    def test_git_sections_without_hunks(self) -> None:
        diff = (
            "diff --git a/logo.png b/logo.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
            "diff --git a/old name.txt b/new name.txt\n"
            "similarity index 100%\n"
            "rename from old name.txt\n"
            "rename to new name.txt\n"
            "diff --git a/run.sh b/run.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        self.assertEqual(
            parse_diff(diff),
            (
                FileStat("logo.png", 0, 0),
                FileStat("new name.txt", 0, 0),
                FileStat("run.sh", 0, 0),
            ),
        )

    def test_ambiguous_git_header_resolved_by_equal_sides(self) -> None:
        diff = "diff --git a/x b/y b/x b/y\n"
        self.assertEqual(parse_diff(diff), (FileStat("x b/y", 0, 0),))

    def test_rename_with_edits_uses_new_path(self) -> None:
        diff = (
            "diff --git a/a.py b/b.py\n"
            "rename from a.py\n"
            "rename to b.py\n"
            "--- a/a.py\n"
            "+++ b/b.py\n"
            "@@ -1 +1 @@\n"
            "-1\n"
            "+2\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("b.py", 1, 1),))

    def test_repeated_path_is_merged(self) -> None:
        section = "--- a/f.py\n+++ b/f.py\n@@ -1 +1,2 @@\n x\n+y\n"
        self.assertEqual(parse_diff(section * 2), (FileStat("f.py", 2, 0),))

    def test_preamble_is_ignored(self) -> None:
        diff = (
            "From abc Mon Sep 17 00:00:00 2001\n"
            "Subject: [PATCH] change\n"
            "---\n"
            " f | 1 +\n"
            "\n"
            "--- a/f\n+++ b/f\n@@ -0,0 +1 @@\n+x\n"
        )
        self.assertEqual(parse_diff(diff), (FileStat("f", 1, 0),))

    def test_ordering_is_independent_of_input_order(self) -> None:
        first = "--- a/b\n+++ b/b\n@@ -0,0 +1 @@\n+x\n"
        second = "--- a/a\n+++ b/a\n@@ -1 +0,0 @@\n-x\n"
        self.assertEqual(parse_diff(first + second), parse_diff(second + first))
        self.assertEqual(
            [stat.path for stat in parse_diff(first + second)], ["a", "b"]
        )


class TestParseDiffErrors(unittest.TestCase):
    def assert_parse_error(self, diff: str, line_number: int) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_diff(diff)
        self.assertEqual(ctx.exception.line_number, line_number)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_str(self) -> None:
        for value in (None, b"--- a\n", ["--- a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_diff(value)  # type: ignore[arg-type]

    def test_minus_header_without_plus(self) -> None:
        self.assert_parse_error("--- a/f\n@@ -1 +1 @@\n", 1)
        self.assert_parse_error("--- a/f", 1)

    def test_plus_header_without_minus(self) -> None:
        self.assert_parse_error("+++ b/f\n", 1)

    def test_hunk_before_file_headers(self) -> None:
        self.assert_parse_error("@@ -1 +1 @@\n-a\n+b\n", 1)
        self.assert_parse_error("diff --git a/f b/f\n@@ -1 +1 @@\n", 2)

    def test_malformed_hunk_header(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -x +1 @@\n", 3)

    def test_truncated_hunk(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n", 4)

    def test_excess_lines_in_hunk(self) -> None:
        self.assert_parse_error(
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n+c\n", 5
        )

    def test_unexpected_line_in_hunk(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1 +1 @@\n\n", 4)
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1 +1 @@\n?x\n", 4)

    def test_both_sides_dev_null(self) -> None:
        self.assert_parse_error("--- /dev/null\n+++ /dev/null\n", 1)

    def test_empty_header_path(self) -> None:
        self.assert_parse_error("--- a/\n+++ b/f\n", 1)
        self.assert_parse_error("--- a/f\n+++ b/\n", 2)

    def test_malformed_git_header(self) -> None:
        for header in (
            "diff --git x y\n",
            "diff --git a/x\n",
            "diff --git a/x b/\n",
            "diff --git a/x b/y b/z\n",
        ):
            with self.subTest(header=header):
                self.assert_parse_error(header, 1)


class TestSummarizeDiff(unittest.TestCase):
    def test_summary_groups_by_extension(self) -> None:
        diff = GIT_DIFF + "--- a/lib/util.PY\n+++ b/lib/util.PY\n@@ -1 +1 @@\n-a\n+b\n"
        summary = summarize_diff(diff)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat(".md", files=1, added=2, removed=0),
                ExtensionStat(".py", files=3, added=3, removed=4),
            ),
        )
        self.assertEqual(summary.total_added, 5)
        self.assertEqual(summary.total_removed, 4)
        self.assertEqual(summary.files, parse_diff(diff))

    def test_files_without_extension_group_under_empty_string(self) -> None:
        diff = "--- a/Makefile\n+++ b/Makefile\n@@ -0,0 +1 @@\n+all:\n"
        self.assertEqual(
            summarize_diff(diff).extensions,
            (ExtensionStat("", files=1, added=1, removed=0),),
        )

    def test_empty_summary(self) -> None:
        summary = summarize_diff("")
        self.assertEqual(summary, DiffSummary(files=(), extensions=()))
        self.assertEqual(summary.total_added, 0)
        self.assertEqual(summary.total_removed, 0)

    def test_summary_is_deterministic(self) -> None:
        self.assertEqual(summarize_diff(GIT_DIFF), summarize_diff(GIT_DIFF))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            summarize_diff(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
