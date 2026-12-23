import pytest

from repo_ready.diff_hunk_header_parser_c23p1 import (
    FileDiff,
    Hunk,
    HunkHeader,
    HunkParseError,
    LineRange,
    parse_hunk_header,
    parse_unified_diff,
)

SIMPLE_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import sys  # noqa
+import re
 print(os)
"""


# --- parse_hunk_header -----------------------------------------------------


def test_header_with_counts_and_section() -> None:
    header = parse_hunk_header("@@ -10,7 +12,9 @@ class Foo:")
    assert header == HunkHeader(
        old=LineRange(10, 7), new=LineRange(12, 9), section="class Foo:"
    )
    assert header.old.end == 16
    assert header.new.end == 20


def test_header_omitted_counts_default_to_one() -> None:
    header = parse_hunk_header("@@ -5 +6 @@")
    assert header.old == LineRange(5, 1)
    assert header.new == LineRange(6, 1)
    assert header.section == ""
    assert header.old.end == 5


def test_header_zero_count_ranges() -> None:
    header = parse_hunk_header("@@ -0,0 +1,2 @@")
    assert header.old == LineRange(0, 0)
    assert header.old.end == 0
    assert header.new == LineRange(1, 2)


def test_header_strips_trailing_newline() -> None:
    assert parse_hunk_header("@@ -1 +1 @@\r\n").new == LineRange(1, 1)


def test_header_empty_section_after_space() -> None:
    assert parse_hunk_header("@@ -1 +1 @@ ").section == ""


@pytest.mark.parametrize(
    "line",
    [
        "",
        "@@ -1,2 +1,2",
        "@@ 1,2 1,2 @@",
        "@@ -a,2 +1,2 @@",
        "@@ -1,2 +1,-2 @@",
        "@@ -1, +1 @@",
        "@@  -1 +1 @@",
        "@@ -1 +1 @@section",
        "@@@ -1 -1 +1 @@@",
        "--- a/file",
    ],
)
def test_header_malformed_raises(line: str) -> None:
    with pytest.raises(HunkParseError, match="malformed hunk header"):
        parse_hunk_header(line)


def test_header_zero_start_with_nonzero_count_raises() -> None:
    with pytest.raises(HunkParseError, match="range start 0 requires count 0"):
        parse_hunk_header("@@ -0,3 +1,3 @@")
    with pytest.raises(HunkParseError, match="range start 0"):
        parse_hunk_header("@@ -1 +0 @@")


def test_header_non_string_raises_type_error() -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_hunk_header(b"@@ -1 +1 @@")  # type: ignore[arg-type]


def test_error_is_value_error_without_line_number() -> None:
    with pytest.raises(ValueError) as info:
        parse_hunk_header("nope")
    assert info.value.line_number is None


# --- parse_unified_diff ----------------------------------------------------


def test_simple_diff() -> None:
    files = parse_unified_diff(SIMPLE_DIFF)
    assert files == (
        FileDiff(
            old_path="a/src/app.py",
            new_path="b/src/app.py",
            hunks=(
                Hunk(
                    header=HunkHeader(
                        LineRange(1, 3), LineRange(1, 4), "def main():"
                    ),
                    lines=(
                        " import os",
                        "-import sys",
                        "+import sys  # noqa",
                        "+import re",
                        " print(os)",
                    ),
                    line_number=5,
                ),
            ),
        ),
    )


def test_output_is_deterministic() -> None:
    assert parse_unified_diff(SIMPLE_DIFF) == parse_unified_diff(SIMPLE_DIFF)


def test_empty_input_returns_empty_tuple() -> None:
    assert parse_unified_diff("") == ()


def test_metadata_only_input_returns_empty_tuple() -> None:
    assert parse_unified_diff("diff --git a/x b/x\nindex 1..2\n") == ()


def test_multiple_files_and_hunks() -> None:
    diff = (
        "--- a/one.txt\t2026-01-01 00:00:00\n"
        "+++ b/one.txt\t2026-01-02 00:00:00\n"
        "@@ -1,2 +1,2 @@\n"
        "-a\n"
        "+A\n"
        " b\n"
        "@@ -10 +10,0 @@\n"
        "-gone\n"
        "diff --git a/two.txt b/two.txt\n"
        "--- /dev/null\n"
        "+++ b/two.txt\n"
        "@@ -0,0 +1 @@\n"
        "+new\n"
    )
    files = parse_unified_diff(diff)
    assert [(f.old_path, f.new_path) for f in files] == [
        ("a/one.txt", "b/one.txt"),
        ("/dev/null", "b/two.txt"),
    ]
    first, second = files
    assert [h.header.old for h in first.hunks] == [LineRange(1, 2), LineRange(10, 1)]
    assert [h.header.new for h in first.hunks] == [LineRange(1, 2), LineRange(10, 0)]
    assert [h.line_number for h in first.hunks] == [3, 7]
    assert second.hunks[0].lines == ("+new",)


def test_file_header_without_hunks() -> None:
    files = parse_unified_diff("--- a/bin\n+++ b/bin\n")
    assert files == (FileDiff("a/bin", "b/bin", ()),)


def test_removed_line_looking_like_file_header_inside_hunk() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n--- dashes\n keep\n"
    (file_diff,) = parse_unified_diff(diff)
    assert file_diff.hunks[0].lines == ("--- dashes", " keep")


def test_no_newline_marker_is_not_counted() -> None:
    diff = (
        "--- a/x\n+++ b/x\n@@ -1 +1 @@\n"
        "-old\n"
        "\\ No newline at end of file\n"
        "+new\n"
        "\\ No newline at end of file\n"
    )
    (file_diff,) = parse_unified_diff(diff)
    assert file_diff.hunks[0].lines == (
        "-old",
        "\\ No newline at end of file",
        "+new",
        "\\ No newline at end of file",
    )


def test_crlf_line_endings() -> None:
    diff = "--- a/x\r\n+++ b/x\r\n@@ -1 +1 @@\r\n-a\r\n+b\r\n"
    (file_diff,) = parse_unified_diff(diff)
    assert file_diff.hunks[0].lines == ("-a", "+b")


def test_truncated_hunk_raises_with_header_line() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n b\n"
    with pytest.raises(HunkParseError, match="truncated: 1 old and 1 new") as info:
        parse_unified_diff(diff)
    assert info.value.line_number == 3


def test_hunk_exceeding_old_count_raises() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n+c\n"
    with pytest.raises(HunkParseError, match="exceeds declared old") as info:
        parse_unified_diff(diff)
    assert info.value.line_number == 5


def test_hunk_exceeding_new_count_raises() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n+a\n+b\n"
    with pytest.raises(HunkParseError, match="exceeds declared new"):
        parse_unified_diff(diff)


def test_extra_lines_after_complete_hunk_raise() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n"
    with pytest.raises(HunkParseError, match="outside of a hunk") as info:
        parse_unified_diff(diff)
    assert info.value.line_number == 6


def test_interrupting_header_inside_hunk_raises() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n@@ -5 +5 @@\n"
    with pytest.raises(HunkParseError, match="unexpected line in hunk") as info:
        parse_unified_diff(diff)
    assert info.value.line_number == 5


def test_blank_line_inside_hunk_raises() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n\n"
    with pytest.raises(HunkParseError, match="unexpected line in hunk"):
        parse_unified_diff(diff)


def test_no_newline_marker_first_in_hunk_raises() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n\\ No newline at end of file\n"
    with pytest.raises(HunkParseError, match="unexpected line in hunk"):
        parse_unified_diff(diff)


def test_hunk_before_file_header_raises() -> None:
    with pytest.raises(HunkParseError, match="before any file header") as info:
        parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")
    assert info.value.line_number == 1


def test_malformed_header_in_diff_reports_line_number() -> None:
    diff = "--- a/x\n+++ b/x\n@@ -1 +x @@\n"
    with pytest.raises(HunkParseError, match=r"^line 3: malformed hunk header"):
        parse_unified_diff(diff)


def test_old_header_without_new_header_raises() -> None:
    with pytest.raises(HunkParseError, match="not followed by '\\+\\+\\+'"):
        parse_unified_diff("--- a/x\n@@ -1 +1 @@\n")
    with pytest.raises(HunkParseError, match="not followed"):
        parse_unified_diff("--- a/x\n")


def test_empty_path_raises() -> None:
    with pytest.raises(HunkParseError, match="empty path") as info:
        parse_unified_diff("--- \n+++ b/x\n")
    assert info.value.line_number == 1


def test_stray_new_file_header_raises() -> None:
    with pytest.raises(HunkParseError, match="without preceding"):
        parse_unified_diff("+++ b/x\n")


def test_diff_non_string_raises_type_error() -> None:
    with pytest.raises(TypeError, match="must be str"):
        parse_unified_diff(None)  # type: ignore[arg-type]
