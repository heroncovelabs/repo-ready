import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28b_diff_summary_195 import (
    DiffSummaryError,
    ExtensionStat,
    FileStat,
    extension_of,
    summarize_diff,
)

DIFF = """diff --git a/b.py b/b.py
index 1..2 100644
--- a/b.py
+++ b/b.py
@@ -1,2 +1,3 @@
 keep
-old
+new
+more
diff --git a/a/x.md b/a/x.md
--- a/a/x.md
+++ b/a/x.md
@@ -1 +1 @@
--- dashed
+++ plus
\\ No newline at end of file
diff --git a/c.py b/c.py
new file mode 100644
--- /dev/null
+++ b/c.py
@@ -0,0 +1 @@
+hello
"""


class TestSummarize(unittest.TestCase):
    def test_happy_path(self) -> None:
        s = summarize_diff(DIFF)
        self.assertEqual(
            s.files,
            (FileStat("a/x.md", 1, 1), FileStat("b.py", 2, 1), FileStat("c.py", 1, 0)),
        )
        self.assertEqual(
            s.extensions,
            (ExtensionStat(".md", 1, 1, 1), ExtensionStat(".py", 2, 3, 1)),
        )
        self.assertEqual((s.total_added, s.total_removed), (4, 2))

    def test_empty(self) -> None:
        s = summarize_diff("")
        self.assertEqual((s.files, s.extensions, s.total_added, s.total_removed), ((), (), 0, 0))

    def test_deleted_file_uses_old_path(self) -> None:
        d = "--- a/gone.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
        self.assertEqual(summarize_diff(d).files, (FileStat("gone.txt", 0, 1),))

    def test_deterministic_order(self) -> None:
        a = "--- a/z\n+++ b/z\n@@ -1 +1 @@\n-a\n+b\n"
        b = "--- a/y\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(summarize_diff(a + b), summarize_diff(b + a))
        self.assertEqual([f.path for f in summarize_diff(a + b).files], ["y", "z"])

    def test_header_only_file(self) -> None:
        d = "--- a/f\n+++ b/f\n"
        self.assertEqual(summarize_diff(d).files, (FileStat("f", 0, 0),))

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            summarize_diff("").total_added = 1  # type: ignore[misc]

    def test_extension_of(self) -> None:
        self.assertEqual(extension_of("a/B.PY"), ".py")
        self.assertEqual(extension_of(".gitignore"), "")
        self.assertEqual(extension_of("Makefile"), "")
        self.assertEqual(extension_of("x."), "")
        self.assertEqual(extension_of("a.tar.gz"), ".gz")
        self.assertEqual(extension_of("d.d/file"), "")
        with self.assertRaises(TypeError):
            extension_of(3)  # type: ignore[arg-type]


class TestInvalid(unittest.TestCase):
    def test_non_str(self) -> None:
        for bad in (None, b"x", 3):
            with self.assertRaises(TypeError):
                summarize_diff(bad)  # type: ignore[arg-type]

    def test_malformed(self) -> None:
        cases = [
            "--- a/f\n",
            "+++ b/f\n",
            "@@ -1 +1 @@\n-a\n+b\n",
            "--- a/f\n+++ b/f\n@@ nope @@\n",
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n",
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n",
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n?a\n",
            "--- /dev/null\n+++ /dev/null\n",
            "--- a/../f\n+++ b/../f\n",
            "--- a//f\n+++ b//f\n",
            "--- /abs\n+++ /abs\n",
            "--- a/\n+++ b/\n",
            "garbage\n",
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(DiffSummaryError):
                summarize_diff(case)


if __name__ == "__main__":
    unittest.main()
