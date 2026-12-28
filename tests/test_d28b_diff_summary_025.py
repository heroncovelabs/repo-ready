import unittest

from repo_ready.d28b_diff_summary_025 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileStat,
    extension_of,
    parse_unified_diff,
    summarize_diff,
)

MODIFIED = """\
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
"""

ADDED = """\
diff --git a/docs/README.MD b/docs/README.MD
new file mode 100644
--- /dev/null
+++ b/docs/README.MD
@@ -0,0 +1,2 @@
+# Title
+text
"""

DELETED = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
--- a/old.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-one
-two
"""


class TestExtensionOf(unittest.TestCase):
    def test_extensions(self) -> None:
        cases = {
            "a.py": ".py",
            "dir/b.TAR.GZ": ".gz",
            "Makefile": "",
            ".gitignore": "",
            "dir.d/file": "",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(extension_of(path), expected)

    def test_rejects_invalid_paths(self) -> None:
        with self.assertRaises(ValueError):
            extension_of("")
        for value in (None, 1, b"a.py"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    extension_of(value)  # type: ignore[arg-type]


class TestParseUnifiedDiff(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("no diff here\n"), ())

    def test_modified_file(self) -> None:
        self.assertEqual(
            parse_unified_diff(MODIFIED),
            (FileStat("src/app.py", "src/app.py", "src/app.py", 2, 1),),
        )
        self.assertEqual(parse_unified_diff(MODIFIED)[0].status, "modified")

    def test_added_and_deleted_files(self) -> None:
        added, deleted = parse_unified_diff(ADDED + DELETED)
        self.assertEqual(added, FileStat("docs/README.MD", None, "docs/README.MD", 2, 0))
        self.assertEqual(added.status, "added")
        self.assertEqual(added.extension, ".md")
        self.assertEqual(deleted, FileStat("old.txt", "old.txt", None, 0, 2))
        self.assertEqual(deleted.status, "deleted")

    def test_renamed_file(self) -> None:
        diff = "--- a/x.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n"
        (stat,) = parse_unified_diff(diff)
        self.assertEqual(stat.path, "y.py")
        self.assertEqual(stat.status, "renamed")
        self.assertEqual((stat.added, stat.removed), (1, 1))

    def test_output_sorted_by_path(self) -> None:
        paths = [stat.path for stat in parse_unified_diff(MODIFIED + DELETED + ADDED)]
        self.assertEqual(paths, ["docs/README.MD", "old.txt", "src/app.py"])

    def test_header_like_lines_inside_hunk_are_counted(self) -> None:
        diff = (
            "--- a/f.txt\n+++ b/f.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- removed dashes\n"
            "+++ added pluses\n"
            " @@ context\n"
        )
        (stat,) = parse_unified_diff(diff)
        self.assertEqual((stat.added, stat.removed), (1, 1))

    def test_multiple_hunks_and_no_newline_marker(self) -> None:
        diff = (
            "--- a/f.c\t2024-01-01 00:00:00\n"
            "+++ b/f.c\t2024-01-02 00:00:00\n"
            "@@ -1,2 +1,2 @@ int main()\n"
            "-a\n"
            "+b\n"
            " c\n"
            "@@ -10 +10,2 @@\n"
            " z\n"
            "+y\n"
            "\\ No newline at end of file\n"
        )
        (stat,) = parse_unified_diff(diff)
        self.assertEqual(stat.path, "f.c")
        self.assertEqual((stat.added, stat.removed), (2, 1))

    def test_paths_without_git_prefixes_and_crlf(self) -> None:
        diff = "--- lib.rs\r\n+++ lib.rs\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
        self.assertEqual(
            parse_unified_diff(diff), (FileStat("lib.rs", "lib.rs", "lib.rs", 1, 1),)
        )

    def test_blank_line_treated_as_context(self) -> None:
        diff = "--- a/f\n+++ b/f\n@@ -1,2 +1,3 @@\n\n+x\n keep\n"
        (stat,) = parse_unified_diff(diff)
        self.assertEqual((stat.added, stat.removed), (1, 0))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"--- a/x", 3, ["--- a/x"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_unified_diff(value)  # type: ignore[arg-type]

    def test_malformed_inputs(self) -> None:
        cases = {
            "hunk without header": "@@ -1 +1 @@\n-a\n+b\n",
            "plus without minus": "+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
            "minus without plus": "--- a/x\n@@ -1 +1 @@\n",
            "minus at eof": "--- a/x\n",
            "no hunks": "--- a/x\n+++ b/x\n",
            "bad hunk header": "--- a/x\n+++ b/x\n@@ -a +1 @@\n",
            "empty hunk": "--- a/x\n+++ b/x\n@@ -1,0 +1,0 @@\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n",
            "too many additions": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n+a\n+b\n",
            "bad body marker": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n*a\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n@@ -0,0 +1 @@\n+a\n",
            "added file removes": "--- /dev/null\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
            "deleted file adds": "--- a/x\n+++ /dev/null\n@@ -1 +1 @@\n-a\n+b\n",
            "empty path": "--- \n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
            "absolute path": "--- /etc/x\n+++ /etc/x\n@@ -1 +1 @@\n-a\n+b\n",
            "parent escape": "--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n",
            "bare prefix": "--- a/\n+++ b/\n@@ -1 +1 @@\n-a\n+b\n",
            "duplicate file": (
                "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n" * 2
            ),
        }
        for name, diff in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(DiffParseError):
                    parse_unified_diff(diff)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff("context\n\n@@ -1 +1 @@\n")
        self.assertEqual(ctx.exception.line_number, 3)
        self.assertIn("line 3", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


class TestSummarizeDiff(unittest.TestCase):
    def test_empty_summary(self) -> None:
        self.assertEqual(summarize_diff(""), DiffSummary((), (), 0, 0))

    def test_aggregates_per_extension(self) -> None:
        extra = "--- a/src/util.PY\n+++ b/src/util.PY\n@@ -1 +1,3 @@\n-a\n+b\n+c\n+d\n"
        makefile = "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
        summary = summarize_diff(MODIFIED + ADDED + DELETED + extra + makefile)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat("", 1, 1, 1),
                ExtensionStat(".md", 1, 2, 0),
                ExtensionStat(".py", 2, 5, 2),
                ExtensionStat(".txt", 1, 0, 2),
            ),
        )
        self.assertEqual(
            [stat.path for stat in summary.files],
            ["Makefile", "docs/README.MD", "old.txt", "src/app.py", "src/util.PY"],
        )
        self.assertEqual((summary.total_added, summary.total_removed), (8, 5))

    def test_deterministic_regardless_of_file_order(self) -> None:
        self.assertEqual(
            summarize_diff(MODIFIED + ADDED + DELETED),
            summarize_diff(DELETED + MODIFIED + ADDED),
        )

    def test_propagates_errors(self) -> None:
        with self.assertRaises(DiffParseError):
            summarize_diff("@@ -1 +1 @@\n")
        with self.assertRaises(TypeError):
            summarize_diff(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
