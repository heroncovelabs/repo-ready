import unittest

from repo_ready.diff_hunk_header_parser_a23p1_d23m2_053 import (
    DiffParseError,
    FileDiff,
    Hunk,
    HunkHeader,
    parse_hunk_header,
    parse_unified_diff,
)


def diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


class TestParseHunkHeader(unittest.TestCase):
    def test_full_header(self) -> None:
        header = parse_hunk_header("@@ -10,4 +12,6 @@")
        self.assertEqual(header, HunkHeader(10, 4, 12, 6, ""))
        self.assertEqual(header.old_range, range(10, 14))
        self.assertEqual(header.new_range, range(12, 18))

    def test_omitted_counts_default_to_one(self) -> None:
        header = parse_hunk_header("@@ -3 +5 @@")
        self.assertEqual(header, HunkHeader(3, 1, 5, 1))
        self.assertEqual(list(header.old_range), [3])
        self.assertEqual(list(header.new_range), [5])

    def test_section_heading_is_kept(self) -> None:
        header = parse_hunk_header("@@ -1,2 +1,3 @@ def main() -> None:")
        self.assertEqual(header.section, "def main() -> None:")

    def test_empty_ranges_for_creation_and_deletion(self) -> None:
        created = parse_hunk_header("@@ -0,0 +1,3 @@")
        deleted = parse_hunk_header("@@ -1,2 +0,0 @@")
        self.assertEqual(created.old_range, range(0, 0))
        self.assertEqual(len(created.new_range), 3)
        self.assertEqual(len(deleted.new_range), 0)

    def test_trailing_line_ending_is_ignored(self) -> None:
        self.assertEqual(parse_hunk_header("@@ -1 +1 @@\r\n"), HunkHeader(1, 1, 1, 1))

    def test_malformed_headers_raise(self) -> None:
        for line in (
            "",
            "@@",
            "@@ -1,2 +1,2",
            "@@ -a,2 +1,2 @@",
            "@@ +1,2 -1,2 @@",
            "@@ -1,2 +1,2 @@@",
            "@@ -1,-2 +1,2 @@",
            "@@  -1,2 +1,2 @@",
            "@@ -1, +1,2 @@",
            "@@@ -1,2 -1,2 +1,3 @@@",
            " @@ -1 +1 @@",
        ):
            with self.subTest(line=line), self.assertRaises(DiffParseError):
                parse_hunk_header(line)

    def test_zero_start_with_lines_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "old range starts at 0"):
            parse_hunk_header("@@ -0,2 +1,2 @@")
        with self.assertRaisesRegex(DiffParseError, "new range starts at 0"):
            parse_hunk_header("@@ -1 +0 @@")

    def test_error_carries_line_number(self) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_hunk_header("@@ nope @@", line_number=7)
        self.assertEqual(ctx.exception.line_number, 7)
        self.assertTrue(str(ctx.exception).startswith("line 7: "))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DiffParseError, ValueError))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_hunk_header(None)  # type: ignore[arg-type]


class TestParseUnifiedDiff(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n\n"), ())

    def test_single_file_single_hunk(self) -> None:
        text = diff(
            "diff --git a/app.py b/app.py",
            "index 1111111..2222222 100644",
            "--- a/app.py",
            "+++ b/app.py",
            "@@ -1,3 +1,3 @@ header",
            " keep",
            "-old",
            "+new",
            " tail",
        )
        expected = FileDiff(
            old_path="a/app.py",
            new_path="b/app.py",
            hunks=(
                Hunk(
                    header=HunkHeader(1, 3, 1, 3, "header"),
                    lines=(" keep", "-old", "+new", " tail"),
                ),
            ),
        )
        self.assertEqual(parse_unified_diff(text), (expected,))
        self.assertEqual(expected.hunks[0].added, 1)
        self.assertEqual(expected.hunks[0].removed, 1)

    def test_multiple_files_and_hunks_in_order(self) -> None:
        text = diff(
            "--- a/one.txt",
            "+++ b/one.txt",
            "@@ -1,2 +1,1 @@",
            " a",
            "-b",
            "@@ -10 +9,2 @@",
            " x",
            "+y",
            "diff --git a/two.txt b/two.txt",
            "--- a/two.txt",
            "+++ b/two.txt",
            "@@ -5,0 +6 @@",
            "+inserted",
        )
        files = parse_unified_diff(text)
        self.assertEqual([f.new_path for f in files], ["b/one.txt", "b/two.txt"])
        self.assertEqual(
            [h.header for h in files[0].hunks],
            [HunkHeader(1, 2, 1, 1), HunkHeader(10, 1, 9, 2)],
        )
        self.assertEqual(files[1].hunks[0].header, HunkHeader(5, 0, 6, 1))
        self.assertEqual(files[1].hunks[0].lines, ("+inserted",))

    def test_new_and_deleted_files(self) -> None:
        text = diff(
            "--- /dev/null",
            "+++ b/new.txt",
            "@@ -0,0 +1,2 @@",
            "+one",
            "+two",
            "--- a/gone.txt",
            "+++ /dev/null",
            "@@ -1 +0,0 @@",
            "-only",
        )
        new_file, gone_file = parse_unified_diff(text)
        self.assertEqual((new_file.old_path, new_file.new_path), ("/dev/null", "b/new.txt"))
        self.assertEqual(new_file.hunks[0].added, 2)
        self.assertEqual((gone_file.old_path, gone_file.new_path), ("a/gone.txt", "/dev/null"))
        self.assertEqual(gone_file.hunks[0].removed, 1)

    def test_removed_lines_that_look_like_file_headers(self) -> None:
        text = diff(
            "--- a/notes.md",
            "+++ b/notes.md",
            "@@ -1,2 +1,2 @@",
            "--- a heading rule",
            "+++ plus rule",
            " end",
        )
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(
            file_diff.hunks[0].lines, ("--- a heading rule", "+++ plus rule", " end")
        )

    def test_no_newline_markers_are_not_counted(self) -> None:
        text = diff(
            "--- a/f",
            "+++ b/f",
            "@@ -1 +1 @@",
            "-old",
            "\\ No newline at end of file",
            "+new",
            "\\ No newline at end of file",
        )
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(len(file_diff.hunks[0].lines), 4)
        self.assertEqual(file_diff.hunks[0].added, 1)

    def test_timestamps_are_stripped_from_paths(self) -> None:
        text = diff(
            "--- old/f.txt\t2024-01-01 00:00:00.000000000 +0000",
            "+++ new/f.txt\t2024-01-02 00:00:00.000000000 +0000",
            "@@ -1 +1 @@",
            "-a",
            "+b",
        )
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual((file_diff.old_path, file_diff.new_path), ("old/f.txt", "new/f.txt"))

    def test_crlf_and_missing_final_newline(self) -> None:
        text = "--- a/f\r\n+++ b/f\r\n@@ -1 +1 @@\r\n-a\r\n+b"
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(file_diff.hunks[0].lines, ("-a", "+b"))

    def test_form_feed_inside_content_is_preserved(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1 +1 @@", "-a\x0cb", "+c")
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(file_diff.hunks[0].lines[0], "-a\x0cb")

    def test_metadata_only_sections_are_ignored(self) -> None:
        text = diff(
            "diff --git a/bin.png b/bin.png",
            "index 1111111..2222222 100644",
            "Binary files a/bin.png and b/bin.png differ",
            "diff --git a/run.sh b/run.sh",
            "old mode 100644",
            "new mode 100755",
        )
        self.assertEqual(parse_unified_diff(text), ())

    def test_output_is_deterministic(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -2,2 +2,2 @@", " a", "-b", "+c")
        self.assertEqual(parse_unified_diff(text), parse_unified_diff(text))

    def test_hunk_with_too_few_lines_at_end_of_input(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1,3 +1,3 @@", " a", "-b", "+c")
        with self.assertRaisesRegex(DiffParseError, "unexpected end of diff"):
            parse_unified_diff(text)

    def test_hunk_interrupted_by_foreign_line(self) -> None:
        text = diff(
            "--- a/f",
            "+++ b/f",
            "@@ -1,2 +1,2 @@",
            " a",
            "@@ -5 +5 @@",
            " z",
        )
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff(text)
        self.assertIn("hunk ended early", str(ctx.exception))
        self.assertEqual(ctx.exception.line_number, 5)

    def test_blank_line_inside_hunk_is_rejected(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1,2 +1,2 @@", " a", "", " b")
        with self.assertRaisesRegex(DiffParseError, "hunk ended early"):
            parse_unified_diff(text)

    def test_hunk_with_too_many_removed_lines(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1 +1,2 @@", "-a", "-b", "+c", "+d")
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff(text)
        self.assertIn("exceeds header counts -1 +2", str(ctx.exception))
        self.assertEqual(ctx.exception.line_number, 5)

    def test_extra_lines_after_complete_hunk(self) -> None:
        for extra in (" ctx", "+add", "-del"):
            text = diff("--- a/f", "+++ b/f", "@@ -1 +1 @@", "-a", "+b", extra)
            with self.subTest(extra=extra):
                with self.assertRaises(DiffParseError) as ctx:
                    parse_unified_diff(text)
                self.assertIn("exceeds header counts", str(ctx.exception))
                self.assertEqual(ctx.exception.line_number, 6)

    def test_malformed_hunk_header_in_diff(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1 +x @@", "-a")
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 3)

    def test_hunk_outside_file_section(self) -> None:
        text = diff("@@ -1 +1 @@", "-a", "+b")
        with self.assertRaisesRegex(DiffParseError, "outside of a file section"):
            parse_unified_diff(text)

    def test_old_header_without_new_header(self) -> None:
        for text in (diff("--- a/f"), diff("--- a/f", "@@ -1 +1 @@", "-a", "+b")):
            with self.subTest(text=text):
                with self.assertRaisesRegex(DiffParseError, "not followed by '\\+\\+\\+'"):
                    parse_unified_diff(text)

    def test_file_headers_without_hunks(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "no hunks for file 'b/f'"):
            parse_unified_diff(diff("--- a/f", "+++ b/f"))

    def test_no_newline_marker_before_body(self) -> None:
        text = diff("--- a/f", "+++ b/f", "@@ -1 +1 @@", "\\ No newline at end of file")
        with self.assertRaisesRegex(DiffParseError, "marker before any hunk line"):
            parse_unified_diff(text)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_unified_diff(b"--- a/f\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
