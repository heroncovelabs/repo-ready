import unittest

from repo_ready.diff_hunk_header_parser_a23p1 import (
    DiffParseError,
    FilePatch,
    Hunk,
    HunkHeader,
    parse_hunk_header,
    parse_unified_diff,
)

SIMPLE_DIFF = """\
diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import sys  # noqa
+import re
 print(os)
"""


class TestParseHunkHeader(unittest.TestCase):
    def test_full_header(self) -> None:
        self.assertEqual(
            parse_hunk_header("@@ -10,7 +12,9 @@"),
            HunkHeader(old_start=10, old_count=7, new_start=12, new_count=9),
        )

    def test_omitted_counts_default_to_one(self) -> None:
        self.assertEqual(
            parse_hunk_header("@@ -5 +6 @@"),
            HunkHeader(old_start=5, old_count=1, new_start=6, new_count=1),
        )

    def test_section_heading_is_captured(self) -> None:
        header = parse_hunk_header("@@ -1,2 +1,2 @@ class Foo:  ")
        self.assertEqual(header.section, "class Foo:  ")

    def test_trailing_newline_is_ignored(self) -> None:
        self.assertEqual(parse_hunk_header("@@ -1 +1 @@\n"), parse_hunk_header("@@ -1 +1 @@"))

    def test_new_file_range(self) -> None:
        header = parse_hunk_header("@@ -0,0 +1,3 @@")
        self.assertEqual((header.old_start, header.old_count), (0, 0))
        self.assertEqual((header.new_start, header.new_count), (1, 3))

    def test_deleted_file_range(self) -> None:
        header = parse_hunk_header("@@ -1,2 +0,0 @@")
        self.assertEqual((header.new_start, header.new_count), (0, 0))

    def test_zero_count_with_nonzero_start(self) -> None:
        header = parse_hunk_header("@@ -4,0 +5,2 @@")
        self.assertEqual(header.old_count, 0)

    def test_malformed_headers_raise(self) -> None:
        for line in (
            "",
            "@@ -1 +1",
            "@@ 1,2 +1,2 @@",
            "@@ -1,2 1,2 @@",
            "@@ -a,2 +1,2 @@",
            "@@ -1,-2 +1,2 @@",
            "@@  -1,2 +1,2 @@",
            "@@ -1,2 +1,2 @@x",
            " @@ -1 +1 @@",
        ):
            with self.subTest(line=line):
                with self.assertRaises(DiffParseError):
                    parse_hunk_header(line)

    def test_zero_start_with_lines_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "old range starts at 0"):
            parse_hunk_header("@@ -0,2 +1,2 @@")
        with self.assertRaisesRegex(DiffParseError, "new range starts at 0"):
            parse_hunk_header("@@ -1 +0 @@")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_hunk_header(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_hunk_header("nope")


class TestParseUnifiedDiff(unittest.TestCase):
    def test_simple_diff(self) -> None:
        patches = parse_unified_diff(SIMPLE_DIFF)
        self.assertEqual(
            patches,
            (
                FilePatch(
                    old_path="a/app.py",
                    new_path="b/app.py",
                    hunks=(
                        Hunk(
                            header=HunkHeader(1, 3, 1, 4, "def main():"),
                            lines=(
                                " import os",
                                "-import sys",
                                "+import sys  # noqa",
                                "+import re",
                                " print(os)",
                            ),
                        ),
                    ),
                ),
            ),
        )

    def test_empty_text_yields_no_patches(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("just some text\n"), ())

    def test_multiple_files_and_hunks(self) -> None:
        text = (
            "--- a/one.txt\t2024-01-01 00:00:00\n"
            "+++ b/one.txt\t2024-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
            "@@ -10,2 +10,1 @@\n"
            " keep\n"
            "-drop\n"
            "diff --git a/two.txt b/two.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/two.txt\n"
            "@@ -0,0 +1,2 @@\n"
            "+x\n"
            "+y\n"
        )
        patches = parse_unified_diff(text)
        self.assertEqual([p.old_path for p in patches], ["a/one.txt", "/dev/null"])
        self.assertEqual([p.new_path for p in patches], ["b/one.txt", "b/two.txt"])
        self.assertEqual(
            [h.header for h in patches[0].hunks],
            [HunkHeader(1, 1, 1, 1), HunkHeader(10, 2, 10, 1)],
        )
        self.assertEqual(patches[1].hunks[0].lines, ("+x", "+y"))

    def test_removed_line_resembling_file_header_stays_in_hunk(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1 @@\n--- not a header\n keep\n"
        (patch,) = parse_unified_diff(text)
        self.assertEqual(patch.hunks[0].lines, ("--- not a header", " keep"))

    def test_no_newline_markers_do_not_count(self) -> None:
        text = (
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n"
            "-old\n\\ No newline at end of file\n"
            "+new\n\\ No newline at end of file\n"
        )
        (patch,) = parse_unified_diff(text)
        self.assertEqual(len(patch.hunks[0].lines), 4)
        self.assertEqual(patch.hunks[0].lines[-1], "\\ No newline at end of file")

    def test_crlf_line_endings(self) -> None:
        patches = parse_unified_diff(SIMPLE_DIFF.replace("\n", "\r\n"))
        self.assertEqual(patches, parse_unified_diff(SIMPLE_DIFF))

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_unified_diff(SIMPLE_DIFF), parse_unified_diff(SIMPLE_DIFF))

    def test_hunk_too_short_raises(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n b\n"
        with self.assertRaisesRegex(DiffParseError, r"line 6: hunk ended early"):
            parse_unified_diff(text)

    def test_hunk_interrupted_by_other_line_raises(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n\n b\n"
        with self.assertRaisesRegex(DiffParseError, r"line 5: hunk ended early") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 5)

    def test_hunk_too_long_raises(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n a\n b\n"
        with self.assertRaisesRegex(DiffParseError, r"line 5: hunk has more lines"):
            parse_unified_diff(text)

    def test_one_side_overrun_raises(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,1 @@\n a\n+b\n-c\n"
        with self.assertRaisesRegex(DiffParseError, r"line 5: hunk has more lines"):
            parse_unified_diff(text)

    def test_overlapping_hunks_raise(self) -> None:
        text = (
            "--- a/f\n+++ b/f\n"
            "@@ -1,2 +1,2 @@\n a\n b\n"
            "@@ -2 +3 @@\n c\n"
        )
        with self.assertRaisesRegex(DiffParseError, r"line 6: hunk overlaps"):
            parse_unified_diff(text)

    def test_out_of_order_new_side_raises(self) -> None:
        text = (
            "--- a/f\n+++ b/f\n"
            "@@ -5 +5 @@\n x\n"
            "@@ -9 +4 @@\n y\n"
        )
        with self.assertRaisesRegex(DiffParseError, "hunk overlaps"):
            parse_unified_diff(text)

    def test_hunk_without_file_header_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "line 1: hunk header without file header"):
            parse_unified_diff("@@ -1 +1 @@\n a\n")

    def test_missing_new_file_header_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, r"line 2: expected '\+\+\+'"):
            parse_unified_diff("--- a/f\n@@ -1 +1 @@\n a\n")
        with self.assertRaisesRegex(DiffParseError, r"line 2: expected '\+\+\+'"):
            parse_unified_diff("--- a/f\n")

    def test_file_without_hunks_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "has no hunks"):
            parse_unified_diff("--- a/f\n+++ b/f\nindex abc\n")

    def test_empty_path_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "line 1: empty path in '---'"):
            parse_unified_diff("--- \n+++ b/f\n@@ -1 +1 @@\n a\n")
        with self.assertRaisesRegex(DiffParseError, r"line 2: empty path in '\+\+\+'"):
            parse_unified_diff("--- a/f\n+++ \t2024-01-01\n@@ -1 +1 @@\n a\n")

    def test_malformed_hunk_header_reports_line(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -0,1 +1 @@\n a\n"
        with self.assertRaisesRegex(DiffParseError, r"line 3: old range starts at 0") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 3)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_unified_diff(b"--- a\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
