import unittest

from repo_ready.d28b_diff_summary_185 import (
    DiffParseError,
    DiffSummary,
    ExtensionDiffStat,
    FileDiffStat,
    extension_of,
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
+import re
+import json
 import io
@@ -10,2 +11,2 @@ def main():
-    return 1
+    return 0
     # end
diff --git a/README.md b/README.md
new file mode 100644
--- /dev/null
+++ b/README.md
@@ -0,0 +1,2 @@
+# Title
+text
diff --git a/lib/util.py b/lib/util.py
deleted file mode 100644
--- a/lib/util.py
+++ /dev/null
@@ -1,3 +0,0 @@
-def f():
-    pass
-
"""


class TestExtensionOf(unittest.TestCase):
    def test_extensions(self) -> None:
        expected = {
            "a.py": ".py",
            "dir/B.PY": ".py",
            "archive.tar.gz": ".gz",
            "Makefile": "",
            ".gitignore": "",
            "dir.d/file": "",
        }
        for path, ext in expected.items():
            with self.subTest(path=path):
                self.assertEqual(extension_of(path), ext)

    def test_invalid_path(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            extension_of("")


class TestSummarizeDiffHappyPath(unittest.TestCase):
    def test_git_diff(self) -> None:
        summary = summarize_diff(GIT_DIFF)
        self.assertEqual(
            summary.files,
            (
                FileDiffStat("README.md", added=2, removed=0),
                FileDiffStat("lib/util.py", added=0, removed=3),
                FileDiffStat("src/app.py", added=3, removed=2),
            ),
        )
        self.assertEqual(
            summary.extensions,
            (
                ExtensionDiffStat(".md", files=1, added=2, removed=0),
                ExtensionDiffStat(".py", files=2, added=3, removed=5),
            ),
        )
        self.assertEqual(summary.total_added, 5)
        self.assertEqual(summary.total_removed, 5)

    def test_plain_diff_with_timestamps_and_crlf(self) -> None:
        text = (
            "--- notes.txt\t2024-01-01 00:00:00\r\n"
            "+++ notes.txt\t2024-01-02 00:00:00\r\n"
            "@@ -1 +1 @@\r\n"
            "-old\r\n"
            "+new\r\n"
        )
        summary = summarize_diff(text)
        self.assertEqual(summary.files, (FileDiffStat("notes.txt", 1, 1),))
        self.assertEqual(summary.files[0].extension, ".txt")

    def test_no_newline_marker(self) -> None:
        text = (
            "--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n-a\n"
            "\\ No newline at end of file\n+b\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(summarize_diff(text).files, (FileDiffStat("x.c", 1, 1),))

    def test_repeated_path_is_merged(self) -> None:
        section = "--- a/m.go\n+++ b/m.go\n@@ -1,0 +1,1 @@\n+x\n"
        summary = summarize_diff(section + section)
        self.assertEqual(summary.files, (FileDiffStat("m.go", 2, 0),))

    def test_ordering_is_independent_of_input_order(self) -> None:
        def section(path: str) -> str:
            return f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"

        forward = summarize_diff(section("b.py") + section("a.js") + section("c"))
        backward = summarize_diff(section("c") + section("a.js") + section("b.py"))
        self.assertEqual(forward, backward)
        self.assertEqual([f.path for f in forward.files], ["a.js", "b.py", "c"])
        self.assertEqual(
            [e.extension for e in forward.extensions], ["", ".js", ".py"]
        )

    def test_metadata_only_sections_are_ignored(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
            "diff --git a/old.py b/new.py\n"
            "similarity index 100%\n"
            "rename from old.py\n"
            "rename to new.py\n"
        )
        self.assertEqual(summarize_diff(text), DiffSummary(files=(), extensions=()))


class TestSummarizeDiffEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n"):
            with self.subTest(text=text):
                summary = summarize_diff(text)
                self.assertEqual(summary.files, ())
                self.assertEqual(summary.extensions, ())
                self.assertEqual(summary.total_added, 0)
                self.assertEqual(summary.total_removed, 0)

    def test_header_without_hunks(self) -> None:
        summary = summarize_diff("--- a/e.py\n+++ b/e.py\n")
        self.assertEqual(summary.files, (FileDiffStat("e.py", 0, 0),))

    def test_zero_length_hunk(self) -> None:
        summary = summarize_diff("--- a/z.py\n+++ b/z.py\n@@ -0,0 +0,0 @@\n")
        self.assertEqual(summary.files, (FileDiffStat("z.py", 0, 0),))

    def test_context_only_hunk(self) -> None:
        text = "--- a/k.py\n+++ b/k.py\n@@ -1,2 +1,2 @@\n a\n b\n"
        self.assertEqual(summarize_diff(text).files, (FileDiffStat("k.py", 0, 0),))

    def test_content_resembling_headers_inside_hunk(self) -> None:
        text = "--- a/h.txt\n+++ b/h.txt\n@@ -1 +1 @@\n--- x\n+++ y\n"
        self.assertEqual(summarize_diff(text).files, (FileDiffStat("h.txt", 1, 1),))


class TestSummarizeDiffInvalid(unittest.TestCase):
    def test_non_string_input(self) -> None:
        for value in (None, b"--- a\n", 3, ["--- a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    summarize_diff(value)  # type: ignore[arg-type]

    def test_malformed_inputs(self) -> None:
        cases = {
            "missing new header": "--- a/x.py\n@@ -1 +1 @@\n",
            "missing new header at eof": "--- a/x.py\n",
            "new header without old": "+++ b/x.py\n",
            "hunk before header": "@@ -1 +1 @@\n-a\n+b\n",
            "malformed hunk header": "--- a/x\n+++ b/x\n@@ -a +b @@\n",
            "truncated hunk": "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n",
            "too many removals": "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n",
            "bad line in hunk": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n",
            "blank line in hunk": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n\n",
            "line outside hunk": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n",
            "both dev null": "--- /dev/null\n+++ /dev/null\n",
            "empty path": "--- a/\n+++ b/\n",
        }
        for name, text in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(DiffParseError):
                    summarize_diff(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            summarize_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?bad\n")
        self.assertEqual(ctx.exception.line_number, 4)
        self.assertIn("line 4", str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)


if __name__ == "__main__":
    unittest.main()
