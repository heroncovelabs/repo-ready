import unittest

from repo_ready.diff_hunk_header_parser import (
    DiffHunkError,
    parse_hunk_header,
    parse_unified_diff,
)

DIFF = """diff --git a/a.py b/a.py
index 111..222 100644
--- a/a.py
+++ b/a.py
@@ -1,3 +1,4 @@ def f():
 one
-two
+TWO
+extra
 three
\\ No newline at end of file
@@ -10 +11 @@
-x
+y
diff --git a/b.py b/b.py
--- a/b.py
+++ b/b.py
@@ -0,0 +1,2 @@
+a
+b
"""


class TestHeader(unittest.TestCase):
    def test_full(self) -> None:
        h = parse_hunk_header("@@ -1,3 +4,5 @@ def f():")
        self.assertEqual((h.old_start, h.old_count, h.new_start, h.new_count), (1, 3, 4, 5))
        self.assertEqual(h.section, "def f():")
        self.assertEqual((h.old_end, h.new_end), (3, 8))

    def test_default_counts(self) -> None:
        h = parse_hunk_header("@@ -7 +9 @@")
        self.assertEqual((h.old_count, h.new_count, h.section), (1, 1, ""))

    def test_empty_ranges(self) -> None:
        h = parse_hunk_header("@@ -0,0 +1,2 @@")
        self.assertEqual((h.old_count, h.old_end), (0, 0))

    def test_invalid(self) -> None:
        for bad in ["", "@@ -1 @@", "@@ -a +1 @@", "@@ -1,2 +1,2", "@@ -1,2 +1,2 @@x",
                    "@@ -0,2 +1 @@", "@@ -1 +0,3 @@", " @@ -1 +1 @@", "@@ -1,,2 +1 @@"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DiffHunkError):
                    parse_hunk_header(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_hunk_header(None)  # type: ignore[arg-type]


class TestDiff(unittest.TestCase):
    def test_happy(self) -> None:
        files = parse_unified_diff(DIFF)
        self.assertEqual([(f.old_path, f.new_path) for f in files],
                         [("a/a.py", "b/a.py"), ("a/b.py", "b/b.py")])
        self.assertEqual(len(files[0].hunks), 2)
        self.assertEqual(files[0].hunks[0].header.new_count, 4)
        self.assertEqual(len(files[0].hunks[0].lines), 6)
        self.assertEqual(files[1].hunks[0].lines, ("+a", "+b"))
        self.assertEqual(files, parse_unified_diff(DIFF))

    def test_empty(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())

    def test_blank_context_line(self) -> None:
        d = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n\n-a\n+b\n"
        self.assertEqual(len(parse_unified_diff(d)[0].hunks[0].lines), 3)

    def test_too_few_lines(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n-b\n+c\n")

    def test_too_many_old(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,1 +1,2 @@\n-a\n-b\n+c\n+d\n")

    def test_too_many_new(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n+a\n+b\n")

    def test_excess_lines_after_counts(self) -> None:
        for body in ["-a\n+b\n+c\n", " a\n b\n c\n"]:
            count = "@@ -1 +1 @@" if body.startswith("-") else "@@ -1,2 +1,2 @@"
            with self.subTest(body=body):
                with self.assertRaises(DiffHunkError):
                    parse_unified_diff(f"--- a/x\n+++ b/x\n{count}\n{body}")

    def test_marker_mid_hunk(self) -> None:
        d = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+a\n"
        h = parse_unified_diff(d)[0].hunks[0]
        self.assertEqual(len(h.lines), 3)

    def test_next_file_header_after_hunk(self) -> None:
        d = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-c\n+d\n"
        self.assertEqual(len(parse_unified_diff(d)), 2)

    def test_bad_body_line(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n")

    def test_hunk_without_file(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_malformed_header_in_diff(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff("--- a/x\n+++ b/x\n@@ nonsense @@\n")

    def test_non_string(self) -> None:
        with self.assertRaises(DiffHunkError):
            parse_unified_diff(b"x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
