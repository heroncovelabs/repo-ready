import unittest

from repo_ready.diff_hunk_header_parser_n23p1 import (
    DiffParseError,
    HunkHeader,
    parse_diff,
    parse_hunk_header,
    validate_hunk_lines,
)

DIFF = """diff --git a/f.py b/f.py
index 1..2 100644
--- a/f.py
+++ b/f.py
@@ -1,3 +1,4 @@ def foo():
 a
-b
+B
+C
 c
@@ -10 +11,0 @@
-x
\\ No newline at end of file
diff --git a/g b/g
--- a/g
+++ b/g
@@ -0,0 +1 @@
+hi
"""


class TestHeader(unittest.TestCase):
    def test_full(self) -> None:
        h = parse_hunk_header("@@ -1,3 +4,5 @@ sec x")
        self.assertEqual(h, HunkHeader(1, 3, 4, 5, "sec x"))
        self.assertEqual((h.old_end, h.new_end), (3, 8))

    def test_default_counts(self) -> None:
        h = parse_hunk_header("@@ -7 +9 @@")
        self.assertEqual((h.old_count, h.new_count, h.section), (1, 1, ""))

    def test_zero_ranges(self) -> None:
        h = parse_hunk_header("@@ -0,0 +1,2 @@")
        self.assertEqual(h.old_count, 0)
        self.assertEqual(h.old_end, -1)

    def test_invalid(self) -> None:
        for bad in ["", "@@ -1 @@", "@@ -a +1 @@", "@@ -1,2 +1,2 @@x",
                    "@@ -0,2 +1 @@", "@@ -1 +0,1 @@", "@@ -1,2 +3,4", " @@ -1 +1 @@"]:
            with self.subTest(bad=bad):
                with self.assertRaises(DiffParseError):
                    parse_hunk_header(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_hunk_header(None)  # type: ignore[arg-type]


class TestValidate(unittest.TestCase):
    def test_ok(self) -> None:
        validate_hunk_lines(HunkHeader(1, 2, 1, 2), [" a", "-b", "+c", "\\ No newline"])

    def test_mismatch(self) -> None:
        with self.assertRaises(DiffParseError):
            validate_hunk_lines(HunkHeader(1, 2, 1, 1), [" a", "-b", "+c"])

    def test_bad_line(self) -> None:
        with self.assertRaises(DiffParseError):
            validate_hunk_lines(HunkHeader(1, 1, 1, 1), ["?a"])


class TestParseDiff(unittest.TestCase):
    def test_parse(self) -> None:
        files = parse_diff(DIFF)
        self.assertEqual([f.new_path for f in files], ["b/f.py", "b/g"])
        self.assertEqual(len(files[0].hunks), 2)
        self.assertEqual(files[0].hunks[0].header.section, "def foo():")
        self.assertEqual(len(files[0].hunks[1].lines), 2)
        self.assertEqual(files[1].hunks[0].header.new_start, 1)

    def test_deterministic(self) -> None:
        self.assertEqual(parse_diff(DIFF), parse_diff(DIFF))

    def test_empty(self) -> None:
        self.assertEqual(parse_diff(""), ())

    def test_truncated_body(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff("--- a\n+++ b\n@@ -1,3 +1,3 @@\n a\n")

    def test_too_many_changes_ok_boundary(self) -> None:
        text = "--- a\n+++ b\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(len(parse_diff(text)[0].hunks[0].lines), 2)

    def test_hunk_without_file(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_bad_header_in_diff(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff("--- a\n+++ b\n@@ nonsense @@\n")

    def test_non_string(self) -> None:
        with self.assertRaises(DiffParseError):
            parse_diff(b"x")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
