import textwrap
import unittest

from repo_ready.diff_hunk_header_parser_m23p1 import (
    DiffParseError,
    FileDiff,
    Hunk,
    HunkHeader,
    parse_hunk_header,
    parse_unified_diff,
)


def parse(text: str) -> tuple[FileDiff, ...]:
    return parse_unified_diff(textwrap.dedent(text).lstrip("\n"))


class TestParseHunkHeader(unittest.TestCase):
    def test_full_header(self) -> None:
        self.assertEqual(
            parse_hunk_header("@@ -10,3 +12,4 @@"),
            HunkHeader(old_start=10, old_count=3, new_start=12, new_count=4),
        )

    def test_omitted_counts_default_to_one(self) -> None:
        self.assertEqual(
            parse_hunk_header("@@ -5 +7 @@"),
            HunkHeader(old_start=5, old_count=1, new_start=7, new_count=1),
        )

    def test_section_heading_is_captured(self) -> None:
        header = parse_hunk_header("@@ -1,2 +1,3 @@ def run(self):")
        self.assertEqual(header.section, "def run(self):")

    def test_trailing_newline_is_ignored(self) -> None:
        self.assertEqual(parse_hunk_header("@@ -1 +1 @@\r\n").new_count, 1)

    def test_zero_count_sides(self) -> None:
        added = parse_hunk_header("@@ -0,0 +1,2 @@")
        self.assertEqual(added.old_range, range(0, 0))
        self.assertEqual(added.new_range, range(1, 3))
        deleted = parse_hunk_header("@@ -4,2 +3,0 @@")
        self.assertEqual(deleted.old_range, range(4, 6))
        self.assertEqual(list(deleted.new_range), [])

    def test_ranges(self) -> None:
        header = parse_hunk_header("@@ -10,3 +12,4 @@")
        self.assertEqual(list(header.old_range), [10, 11, 12])
        self.assertEqual(list(header.new_range), [12, 13, 14, 15])

    def test_malformed_headers_raise(self) -> None:
        for line in (
            "",
            "@@",
            "@@ -1,2 +1,2",
            "@@ 1,2 1,2 @@",
            "@@ -a,2 +1,2 @@",
            "@@ -1,-2 +1,2 @@",
            "@@@ -1,2 -1,2 +1,3 @@@",
            " @@ -1 +1 @@",
            "@@ -1 +1 @@x",
        ):
            with self.subTest(line=line):
                with self.assertRaises(DiffParseError):
                    parse_hunk_header(line)

    def test_zero_start_with_nonzero_count_raises(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "old start must be >= 1"):
            parse_hunk_header("@@ -0,1 +1,1 @@")
        with self.assertRaisesRegex(DiffParseError, "new start must be >= 1"):
            parse_hunk_header("@@ -1 +0 @@")

    def test_line_number_in_error(self) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_hunk_header("@@ bogus", line_number=7)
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
        result = parse(
            """
            diff --git a/app.py b/app.py
            index 1111111..2222222 100644
            --- a/app.py
            +++ b/app.py
            @@ -1,3 +1,3 @@ header
             keep
            -old
            +new
             tail
            """
        )
        self.assertEqual(
            result,
            (
                FileDiff(
                    old_path="a/app.py",
                    new_path="b/app.py",
                    hunks=(
                        Hunk(
                            header=HunkHeader(1, 3, 1, 3, "header"),
                            lines=(" keep", "-old", "+new", " tail"),
                        ),
                    ),
                ),
            ),
        )

    def test_multiple_files_and_hunks(self) -> None:
        result = parse(
            """
            diff --git a/one.txt b/one.txt
            --- a/one.txt
            +++ b/one.txt
            @@ -1,2 +1,1 @@
             a
            -b
            @@ -10 +9,2 @@
             j
            +k
            diff --git a/two.txt b/two.txt
            --- a/two.txt
            +++ b/two.txt
            @@ -3 +3 @@
            -x
            +y
            """
        )
        self.assertEqual([f.new_path for f in result], ["b/one.txt", "b/two.txt"])
        self.assertEqual(
            [h.header for h in result[0].hunks],
            [HunkHeader(1, 2, 1, 1), HunkHeader(10, 1, 9, 2)],
        )
        self.assertEqual(result[1].hunks[0].lines, ("-x", "+y"))

    def test_plain_diff_without_git_headers_and_timestamps(self) -> None:
        text = (
            "--- old.txt\t2024-01-01 00:00:00.000000000 +0000\n"
            "+++ new.txt\t2024-01-02 00:00:00.000000000 +0000\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual((file_diff.old_path, file_diff.new_path), ("old.txt", "new.txt"))

    def test_new_and_deleted_files(self) -> None:
        result = parse(
            """
            diff --git a/new.txt b/new.txt
            new file mode 100644
            --- /dev/null
            +++ b/new.txt
            @@ -0,0 +1,2 @@
            +one
            +two
            diff --git a/gone.txt b/gone.txt
            deleted file mode 100644
            --- a/gone.txt
            +++ /dev/null
            @@ -1 +0,0 @@
            -bye
            """
        )
        self.assertEqual(result[0].old_path, "/dev/null")
        self.assertEqual(result[0].hunks[0].header.new_range, range(1, 3))
        self.assertEqual(result[1].new_path, "/dev/null")
        self.assertEqual(result[1].hunks[0].header.old_range, range(1, 2))

    def test_body_lines_that_look_like_headers(self) -> None:
        result = parse(
            """
            --- a/f
            +++ b/f
            @@ -1,2 +1,2 @@
            --- removed dashes
            +++ added pluses
            -@@ not a header
            +diff --git fake
            """
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0].hunks[0].lines), 4)

    def test_no_newline_marker_is_not_counted(self) -> None:
        result = parse(
            """
            --- a/f
            +++ b/f
            @@ -1 +1 @@
            -old
            \\ No newline at end of file
            +new
            \\ No newline at end of file
            """
        )
        self.assertEqual(result[0].hunks[0].lines, ("-old", "+new"))

    def test_empty_line_counts_as_context(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n"
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(file_diff.hunks[0].lines, (" a", "", "-b", "+c"))

    def test_crlf_line_endings(self) -> None:
        text = "--- a/f\r\n+++ b/f\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
        (file_diff,) = parse_unified_diff(text)
        self.assertEqual(file_diff.hunks[0].lines, ("-a", "+b"))

    def test_file_header_without_hunks(self) -> None:
        result = parse(
            """
            diff --git a/bin.dat b/bin.dat
            --- a/bin.dat
            +++ b/bin.dat
            Binary files differ
            """
        )
        self.assertEqual(result, (FileDiff("a/bin.dat", "b/bin.dat", ()),))

    def test_preamble_and_trailing_text_are_ignored(self) -> None:
        result = parse(
            """
            From: someone
            Subject: [PATCH] tweak

            --- a/f
            +++ b/f
            @@ -1 +1 @@
            -a
            +b

            2.40.0
            """
        )
        self.assertEqual(len(result[0].hunks), 1)

    def test_output_is_deterministic(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(parse_unified_diff(text), parse_unified_diff(text))

    def test_hunk_too_short_at_eof(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n+b\n"
        with self.assertRaisesRegex(DiffParseError, "missing 1 old/1 new") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 3)

    def test_hunk_too_short_before_next_hunk(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,1 @@\n-a\n@@ -5 +4 @@\n x\n"
        with self.assertRaises(DiffParseError):
            parse_unified_diff(text)

    def test_hunk_body_exceeds_one_side(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,1 @@\n+a\n+b\n"
        with self.assertRaisesRegex(DiffParseError, "exceeds") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 5)

    def test_extra_line_after_complete_hunk(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        with self.assertRaisesRegex(DiffParseError, "outside any hunk") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 6)

    def test_unexpected_line_inside_hunk(self) -> None:
        text = "--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n?bad\n"
        with self.assertRaisesRegex(DiffParseError, "unexpected line") as ctx:
            parse_unified_diff(text)
        self.assertEqual(ctx.exception.line_number, 5)

    def test_hunk_before_file_header(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "before any file header"):
            parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")

    def test_hunk_after_diff_git_without_file_header(self) -> None:
        text = (
            "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n"
            "diff --git a/g b/g\n@@ -1 +1 @@\n-a\n+b\n"
        )
        with self.assertRaisesRegex(DiffParseError, "before any file header"):
            parse_unified_diff(text)

    def test_old_header_without_new_header(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "expected '\\+\\+\\+'"):
            parse_unified_diff("--- a/f\n@@ -1 +1 @@\n")
        with self.assertRaisesRegex(DiffParseError, "without matching"):
            parse_unified_diff("--- a/f\n")

    def test_empty_path_in_file_header(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "empty path"):
            parse_unified_diff("--- \n+++ b/f\n")

    def test_malformed_hunk_header_in_diff_reports_line(self) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff("--- a/f\n+++ b/f\n@@ -x +1 @@\n")
        self.assertEqual(ctx.exception.line_number, 3)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_unified_diff(b"--- a/f\n")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
