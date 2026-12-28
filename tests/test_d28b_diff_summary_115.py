import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_115 import (
    DiffSummary,
    ExtensionDiffStat,
    FileDiffStat,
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

@@ -10 +11 @@ def main():
-    return 1
+    return 0
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1,2 +1,2 @@
-# Title
+# New title
 text
"""


class TestSummarizeDiff(unittest.TestCase):
    def test_counts_per_path_extension_and_total(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        self.assertEqual(
            summary,
            DiffSummary(
                files=(
                    FileDiffStat(path="README.md", extension=".md", added=1, removed=1),
                    FileDiffStat(path="src/app.py", extension=".py", added=3, removed=2),
                ),
                extensions=(
                    ExtensionDiffStat(extension=".md", files=1, added=1, removed=1),
                    ExtensionDiffStat(extension=".py", files=1, added=3, removed=2),
                ),
                added=4,
                removed=3,
            ),
        )

    def test_new_and_deleted_files_use_real_path(self) -> None:
        diff = (
            "--- /dev/null\n"
            "+++ b/new.txt\n"
            "@@ -0,0 +1,2 @@\n"
            "+one\n"
            "+two\n"
            "--- a/old.txt\n"
            "+++ /dev/null\n"
            "@@ -1 +0,0 @@\n"
            "-gone\n"
        )
        summary = summarize_diff(diff)
        self.assertEqual(
            [(f.path, f.added, f.removed) for f in summary.files],
            [("new.txt", 2, 0), ("old.txt", 0, 1)],
        )
        self.assertEqual(summary.extensions, (ExtensionDiffStat(".txt", 2, 2, 1),))

    def test_plain_diff_u_headers_with_timestamps(self) -> None:
        diff = (
            "--- lib/util.c\t2026-01-01 10:00:00.000000000 +0000\n"
            "+++ lib/util.c\t2026-01-02 10:00:00.000000000 +0000\n"
            "@@ -1 +1 @@\n"
            "-int x;\n"
            "+long x;\n"
        )
        (stat,) = summarize_diff(diff).files
        self.assertEqual(stat, FileDiffStat("lib/util.c", ".c", 1, 1))

    def test_header_like_lines_inside_hunk_are_counted(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- dashes\n"
            "+++ pluses\n"
            "-@@ at signs\n"
            "+@@ at signs again\n"
        )
        (stat,) = summarize_diff(diff).files
        self.assertEqual((stat.added, stat.removed), (2, 2))

    def test_no_newline_marker_and_blank_context_lines(self) -> None:
        diff = (
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "\n"
            " keep\n"
            "-old\n"
            "\\ No newline at end of file\n"
            "+new\n"
            "\\ No newline at end of file\n"
        )
        (stat,) = summarize_diff(diff).files
        self.assertEqual((stat.added, stat.removed), (1, 1))

    def test_crlf_line_endings(self) -> None:
        diff = "--- a/w.bat\r\n+++ b/w.bat\r\n@@ -1 +1,2 @@\r\n x\r\n+y\r\n"
        self.assertEqual(summarize_diff(diff).files, (FileDiffStat("w.bat", ".bat", 1, 0),))

    def test_repeated_path_sections_are_merged(self) -> None:
        section = "--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n x\n+y\n"
        summary = summarize_diff(section + section)
        self.assertEqual(summary.files, (FileDiffStat("x.py", ".py", 2, 0),))
        self.assertEqual(summary.extensions, (ExtensionDiffStat(".py", 1, 2, 0),))

    def test_extension_grouping_and_edge_cases(self) -> None:
        paths = ["b/Makefile", "a/one.PY", "a/two.py", "a/.gitignore", "a/pkg.tar.gz"]
        diff = "".join(f"--- {p}\n+++ {p}\n@@ -1 +1 @@\n-x\n+y\n" for p in paths)
        summary = summarize_diff(diff)
        self.assertEqual(
            [(e.extension, e.files) for e in summary.extensions],
            [("", 2), (".gz", 1), (".py", 2)],
        )

    def test_header_without_hunks_and_zero_length_hunk(self) -> None:
        diff = (
            "diff --git a/empty.txt b/empty.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/empty.txt\n"
            "--- a/img.png\n"
            "+++ b/img.png\n"
            "@@ -0,0 +0,0 @@\n"
        )
        summary = summarize_diff(diff)
        self.assertEqual(
            summary.files,
            (FileDiffStat("empty.txt", ".txt", 0, 0), FileDiffStat("img.png", ".png", 0, 0)),
        )
        self.assertEqual((summary.added, summary.removed), (0, 0))

    def test_metadata_only_lines_are_ignored(self) -> None:
        diff = "diff --git a/x.bin b/x.bin\nindex 1..2\nBinary files a/x.bin and b/x.bin differ\n"
        self.assertEqual(summarize_diff(diff), DiffSummary((), (), 0, 0))

    def test_empty_input(self) -> None:
        for text in ("", "\n\n"):
            with self.subTest(text=text):
                self.assertEqual(summarize_diff(text), DiffSummary((), (), 0, 0))

    def test_order_independent_of_section_order(self) -> None:
        sections = [
            "--- a/z.js\n+++ b/z.js\n@@ -1 +1 @@\n-a\n+b\n",
            "--- a/m.css\n+++ b/m.css\n@@ -1 +1,2 @@\n a\n+b\n",
            "--- a/a.js\n+++ b/a.js\n@@ -1,2 +1 @@\n a\n-b\n",
        ]
        forward = summarize_diff("".join(sections))
        backward = summarize_diff("".join(reversed(sections)))
        self.assertEqual(forward, backward)
        self.assertEqual([f.path for f in forward.files], ["a.js", "m.css", "z.js"])
        self.assertEqual([e.extension for e in forward.extensions], [".css", ".js"])

    def test_results_are_frozen(self) -> None:
        summary = summarize_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n")
        with self.assertRaises(FrozenInstanceError):
            summary.added = 5  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            summary.files[0].path = "y"  # type: ignore[misc]


class TestSummarizeDiffInvalid(unittest.TestCase):
    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"--- a\n", ["--- a"], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                summarize_diff(bad)  # type: ignore[arg-type]

    def test_malformed_diffs_raise_value_error(self) -> None:
        cases = {
            "old header without new": "--- a/x\n@@ -1 +1 @@\n",
            "old header at end": "--- a/x\n",
            "new header without old": "+++ b/x\n",
            "hunk before header": "@@ -1 +1 @@\n-a\n+b\n",
            "bad hunk header": "--- a/x\n+++ b/x\n@@ -a +b @@\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n",
            "too many removals": "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n+c\n",
            "too many additions": "--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n+a\n+b\n",
            "unexpected marker": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n*a\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
            "empty path": "--- a/\n+++ b/\n",
        }
        for name, diff in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                summarize_diff(diff)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, r"^line 4: unexpected line"):
            summarize_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n*a\n")


if __name__ == "__main__":
    unittest.main()
