import unittest

from repo_ready.d28b_diff_summary_005 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileDiffStat,
    parse_unified_diff,
    path_extension,
    summarize_diff,
)

MODIFIED_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@
 import os
-import sys
+import json
+import re
 import time
 def main():
@@ -10,2 +11,1 @@ def main():
-    pass
-    return
+    return 0
"""

MULTI_FILE_DIFF = """\
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1,2 @@
-# Title
+# New Title
+Intro.
diff --git a/lib/util.PY b/lib/util.PY
new file mode 100644
--- /dev/null
+++ b/lib/util.PY
@@ -0,0 +1,2 @@
+def helper():
+    return 1
diff --git a/docs/old.md b/docs/old.md
deleted file mode 100644
--- a/docs/old.md
+++ /dev/null
@@ -1,3 +0,0 @@
-one
-two
-three
diff --git a/Makefile b/Makefile
--- a/Makefile
+++ b/Makefile
@@ -1 +1 @@
-all:
+all: build
diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -5,0 +6 @@
+x = 1
"""


class TestPathExtension(unittest.TestCase):
    def test_extensions(self) -> None:
        expected = {
            "src/app.py": ".py",
            "lib/UTIL.PY": ".py",
            "archive.tar.gz": ".gz",
            "Makefile": "",
            ".gitignore": "",
            "dir.d/file": "",
        }
        for path, extension in expected.items():
            with self.subTest(path=path):
                self.assertEqual(path_extension(path), extension)

    def test_invalid_paths(self) -> None:
        for bad in ("", "   ", "a\x00b"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                path_extension(bad)
        with self.assertRaises(TypeError):
            path_extension(None)  # type: ignore[arg-type]


class TestParseUnifiedDiff(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n\n"), ())

    def test_metadata_only_is_ignored(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        self.assertEqual(parse_unified_diff(text), ())

    def test_modified_file_multiple_hunks(self) -> None:
        stats = parse_unified_diff(MODIFIED_DIFF)
        self.assertEqual(
            stats,
            (FileDiffStat("src/app.py", "src/app.py", "modified", 3, 3),),
        )

    def test_statuses_and_sorted_order(self) -> None:
        stats = parse_unified_diff(MULTI_FILE_DIFF)
        self.assertEqual(
            stats,
            (
                FileDiffStat("Makefile", "Makefile", "modified", 1, 1),
                FileDiffStat("README.md", "README.md", "modified", 2, 1),
                FileDiffStat("a.py", "a.py", "modified", 1, 0),
                FileDiffStat("docs/old.md", "docs/old.md", "deleted", 0, 3),
                FileDiffStat("lib/util.PY", None, "added", 2, 0),
            ),
        )

    def test_order_independent_of_input_order(self) -> None:
        sections = MULTI_FILE_DIFF.split("diff --git ")[1:]
        reordered = "".join("diff --git " + s for s in reversed(sections))
        self.assertEqual(
            parse_unified_diff(reordered), parse_unified_diff(MULTI_FILE_DIFF)
        )

    def test_rename_with_changes(self) -> None:
        text = (
            "diff --git a/old/name.txt b/new/name.txt\n"
            "similarity index 90%\n"
            "rename from old/name.txt\n"
            "rename to new/name.txt\n"
            "--- a/old/name.txt\n"
            "+++ b/new/name.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " keep\n"
            "-before\n"
            "+after\n"
        )
        self.assertEqual(
            parse_unified_diff(text),
            (FileDiffStat("new/name.txt", "old/name.txt", "renamed", 1, 1),),
        )

    def test_header_like_lines_inside_hunk_are_counted(self) -> None:
        text = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- not a header\n"
            "-@@ not a hunk\n"
            "+++ not a header either\n"
            "+@@ still content\n"
        )
        self.assertEqual(
            parse_unified_diff(text),
            (FileDiffStat("notes.txt", "notes.txt", "modified", 2, 2),),
        )

    def test_plain_diff_u_headers_with_timestamps(self) -> None:
        text = (
            "--- config.ini\t2024-01-01 00:00:00.000000000 +0000\n"
            "+++ config.ini\t2024-01-02 00:00:00.000000000 +0000\n"
            "@@ -1 +1 @@\n"
            "-a=1\n"
            "+a=2\n"
        )
        self.assertEqual(
            parse_unified_diff(text),
            (FileDiffStat("config.ini", "config.ini", "modified", 1, 1),),
        )

    def test_no_newline_marker(self) -> None:
        text = (
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "\\ No newline at end of file\n"
            "+new\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(
            parse_unified_diff(text),
            (FileDiffStat("f.txt", "f.txt", "modified", 1, 1),),
        )

    def test_header_without_hunks(self) -> None:
        text = "--- a/empty.txt\n+++ b/empty.txt\n"
        self.assertEqual(
            parse_unified_diff(text),
            (FileDiffStat("empty.txt", "empty.txt", "modified", 0, 0),),
        )

    def test_crlf_line_endings(self) -> None:
        text = MODIFIED_DIFF.replace("\n", "\r\n")
        self.assertEqual(parse_unified_diff(text), parse_unified_diff(MODIFIED_DIFF))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                parse_unified_diff(bad)  # type: ignore[arg-type]

    def test_malformed_diffs(self) -> None:
        cases = {
            "hunk before header": "@@ -1 +1 @@\n-a\n+b\n",
            "plus without minus": "+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
            "minus without plus": "--- a/x\n@@ -1 +1 @@\n",
            "minus at eof": "--- a/x\n",
            "bad hunk header": "--- a/x\n+++ b/x\n@@ -a +b @@\n",
            "empty hunk": "--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n",
            "too many removals": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n-b\n",
            "unknown marker": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n*a\n+b\n",
            "blank line in hunk": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n\n+b\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
            "missing path": "--- \n+++ b/x\n",
            "quoted path": '--- "a/x y"\n+++ "b/x y"\n',
            "duplicate path": (
                "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
                "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-c\n+d\n"
            ),
        }
        for name, text in cases.items():
            with self.subTest(case=name), self.assertRaises(DiffParseError):
                parse_unified_diff(text)

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DiffParseError, ValueError))


class TestSummarizeDiff(unittest.TestCase):
    def test_empty_summary(self) -> None:
        summary = summarize_diff("")
        self.assertEqual(summary, DiffSummary(files=(), extensions=()))
        self.assertEqual(summary.total_added, 0)
        self.assertEqual(summary.total_removed, 0)

    def test_extension_aggregation(self) -> None:
        summary = summarize_diff(MULTI_FILE_DIFF)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat("", 1, 1, 1),
                ExtensionStat(".md", 2, 2, 4),
                ExtensionStat(".py", 2, 3, 0),
            ),
        )
        self.assertEqual(summary.total_added, 6)
        self.assertEqual(summary.total_removed, 5)
        self.assertEqual(len(summary.files), 5)

    def test_deterministic(self) -> None:
        self.assertEqual(summarize_diff(MULTI_FILE_DIFF), summarize_diff(MULTI_FILE_DIFF))


class TestDataclassValidation(unittest.TestCase):
    def test_file_stat_validation(self) -> None:
        with self.assertRaises(ValueError):
            FileDiffStat("x", "x", "copied", 0, 0)
        with self.assertRaises(ValueError):
            FileDiffStat("x", "x", "modified", -1, 0)
        with self.assertRaises(TypeError):
            FileDiffStat("x", "x", "modified", True, 0)
        with self.assertRaises(ValueError):
            FileDiffStat("", None, "added", 0, 0)
        with self.assertRaises(TypeError):
            FileDiffStat("x", 5, "modified", 0, 0)  # type: ignore[arg-type]

    def test_file_stat_boundary_values(self) -> None:
        stat = FileDiffStat("big.bin", None, "added", 0, 0)
        self.assertEqual(stat.extension, ".bin")
        huge = 10**12
        self.assertEqual(FileDiffStat("x", "x", "modified", huge, huge).added, huge)

    def test_extension_stat_validation(self) -> None:
        with self.assertRaises(TypeError):
            ExtensionStat(None, 0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExtensionStat(".py", -1, 0, 0)
        with self.assertRaises(TypeError):
            ExtensionStat(".py", 1, 1.5, 0)  # type: ignore[arg-type]

    def test_dataclasses_are_frozen(self) -> None:
        stat = FileDiffStat("x", "x", "modified", 1, 1)
        with self.assertRaises(AttributeError):
            stat.added = 2  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
