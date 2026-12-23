from __future__ import annotations

import pytest

from repo_ready.diff_line_stats_counter_a23p1_d23m2_135 import (
    STATUS_ADDED,
    STATUS_COPIED,
    STATUS_DELETED,
    STATUS_MODIFIED,
    STATUS_RENAMED,
    DiffStats,
    FileStat,
    parse_diff_stats,
)


def _join(*lines: str) -> str:
    return "\n".join(lines) + "\n"


MODIFIED_DIFF = _join(
    "diff --git a/x.py b/x.py",
    "index 1111111..2222222 100644",
    "--- a/x.py",
    "+++ b/x.py",
    "@@ -1,3 +1,4 @@",
    " keep",
    "-old",
    "+new1",
    "+new2",
    " end",
)


def test_modified_file_counts_added_and_deleted() -> None:
    stats = parse_diff_stats(MODIFIED_DIFF)
    assert stats.files == (
        FileStat(
            path="x.py",
            old_path="x.py",
            status=STATUS_MODIFIED,
            added=2,
            deleted=1,
        ),
    )
    assert stats.total_added == 2
    assert stats.total_deleted == 1
    assert stats.file_count == 1
    assert stats.renamed_count == 0


def test_added_file_has_no_old_path() -> None:
    diff = _join(
        "diff --git a/new.txt b/new.txt",
        "new file mode 100644",
        "index 0000000..3333333",
        "--- /dev/null",
        "+++ b/new.txt",
        "@@ -0,0 +1,2 @@",
        "+one",
        "+two",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(path="new.txt", old_path=None, status=STATUS_ADDED, added=2, deleted=0),
    )


def test_deleted_file_reports_old_path_and_deletions() -> None:
    diff = _join(
        "diff --git a/gone.txt b/gone.txt",
        "deleted file mode 100644",
        "index 4444444..0000000",
        "--- a/gone.txt",
        "+++ /dev/null",
        "@@ -1,2 +0,0 @@",
        "-a",
        "-b",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="gone.txt",
            old_path="gone.txt",
            status=STATUS_DELETED,
            added=0,
            deleted=2,
        ),
    )


def test_pure_rename_has_zero_line_counts() -> None:
    diff = _join(
        "diff --git a/old.txt b/new.txt",
        "similarity index 100%",
        "rename from old.txt",
        "rename to new.txt",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="new.txt",
            old_path="old.txt",
            status=STATUS_RENAMED,
            added=0,
            deleted=0,
        ),
    )
    assert stats.renamed_count == 1
    assert stats.files[0].is_renamed is True


def test_rename_with_edits_counts_lines() -> None:
    diff = _join(
        "diff --git a/old.txt b/new.txt",
        "similarity index 50%",
        "rename from old.txt",
        "rename to new.txt",
        "index 5555555..6666666 100644",
        "--- a/old.txt",
        "+++ b/new.txt",
        "@@ -1 +1 @@",
        "-x",
        "+y",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="new.txt",
            old_path="old.txt",
            status=STATUS_RENAMED,
            added=1,
            deleted=1,
        ),
    )


def test_copy_reports_copied_status() -> None:
    diff = _join(
        "diff --git a/a.txt b/b.txt",
        "similarity index 100%",
        "copy from a.txt",
        "copy to b.txt",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="b.txt",
            old_path="a.txt",
            status=STATUS_COPIED,
            added=0,
            deleted=0,
        ),
    )
    assert stats.renamed_count == 0


def test_mode_only_change_is_modified_with_zero_counts() -> None:
    diff = _join(
        "diff --git a/run.sh b/run.sh",
        "old mode 100644",
        "new mode 100755",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="run.sh",
            old_path="run.sh",
            status=STATUS_MODIFIED,
            added=0,
            deleted=0,
        ),
    )


def test_files_are_sorted_by_path_and_totals_sum() -> None:
    diff = _join(
        "diff --git a/z.txt b/z.txt",
        "--- a/z.txt",
        "+++ b/z.txt",
        "@@ -1 +1,2 @@",
        "-q",
        "+r",
        "+s",
        "diff --git a/a.txt b/a.txt",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/a.txt",
        "@@ -0,0 +1 @@",
        "+t",
    )
    stats = parse_diff_stats(diff)
    assert [item.path for item in stats.files] == ["a.txt", "z.txt"]
    assert stats.total_added == 3
    assert stats.total_deleted == 1
    assert stats.file_count == 2


def test_content_lines_resembling_headers_are_counted_as_body() -> None:
    diff = _join(
        "diff --git a/c.txt b/c.txt",
        "--- a/c.txt",
        "+++ b/c.txt",
        "@@ -1 +1,2 @@",
        "-a",
        "+b",
        "+++ c",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="c.txt",
            old_path="c.txt",
            status=STATUS_MODIFIED,
            added=2,
            deleted=1,
        ),
    )


def test_no_newline_marker_is_not_counted() -> None:
    diff = _join(
        "diff --git a/n.txt b/n.txt",
        "--- a/n.txt",
        "+++ b/n.txt",
        "@@ -1 +1 @@",
        "-a",
        "\\ No newline at end of file",
        "+b",
        "\\ No newline at end of file",
    )
    stats = parse_diff_stats(diff)
    assert (stats.files[0].added, stats.files[0].deleted) == (1, 1)


def test_timestamp_after_tab_is_ignored() -> None:
    diff = _join(
        "--- a/t.txt\t2020-01-01 00:00:00",
        "+++ b/t.txt\t2020-01-02 00:00:00",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="t.txt",
            old_path="t.txt",
            status=STATUS_MODIFIED,
            added=1,
            deleted=1,
        ),
    )


def test_plain_unified_diff_without_git_header() -> None:
    diff = _join(
        "--- a/plain.txt",
        "+++ b/plain.txt",
        "@@ -1,2 +1,2 @@",
        " same",
        "-before",
        "+after",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(
            path="plain.txt",
            old_path="plain.txt",
            status=STATUS_MODIFIED,
            added=1,
            deleted=1,
        ),
    )


def test_quoted_path_with_space_is_unquoted() -> None:
    diff = _join(
        'diff --git "a/sp ace.txt" "b/sp ace.txt"',
        "--- \"a/sp ace.txt\"",
        "+++ \"b/sp ace.txt\"",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    stats = parse_diff_stats(diff)
    assert stats.files[0].path == "sp ace.txt"


def test_octal_escaped_utf8_path_is_decoded() -> None:
    diff = _join(
        'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"',
        "new file mode 100644",
        "--- /dev/null",
        '+++ "b/caf\\303\\251.txt"',
        "@@ -0,0 +1 @@",
        "+x",
    )
    stats = parse_diff_stats(diff)
    assert stats.files == (
        FileStat(path="café.txt", old_path=None, status=STATUS_ADDED, added=1, deleted=0),
    )


def test_unquoted_path_with_spaces_is_split_on_matching_sides() -> None:
    diff = _join(
        "diff --git a/my file.txt b/my file.txt",
        "--- a/my file.txt",
        "+++ b/my file.txt",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    stats = parse_diff_stats(diff)
    assert stats.files[0].path == "my file.txt"


def test_empty_diff_yields_no_files() -> None:
    stats = parse_diff_stats("")
    assert stats == DiffStats(files=())
    assert stats.file_count == 0
    assert stats.total_added == 0
    assert stats.total_deleted == 0


def test_whitespace_only_diff_yields_no_files() -> None:
    assert parse_diff_stats("\n\n   \n").files == ()


def test_non_string_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_diff_stats(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_diff_stats(b"diff")  # type: ignore[arg-type]


def test_hunk_before_any_header_raises() -> None:
    with pytest.raises(ValueError, match="before any file header"):
        parse_diff_stats("@@ -1 +1 @@\n-a\n+b\n")


def test_malformed_hunk_header_raises() -> None:
    diff = _join(
        "diff --git a/x.txt b/x.txt",
        "--- a/x.txt",
        "+++ b/x.txt",
        "@@ bad @@",
    )
    with pytest.raises(ValueError, match="malformed hunk header"):
        parse_diff_stats(diff)


def test_hunk_body_longer_than_counts_raises() -> None:
    diff = _join(
        "diff --git a/x.txt b/x.txt",
        "--- a/x.txt",
        "+++ b/x.txt",
        "@@ -1 +1 @@",
        "+a",
        "+b",
    )
    with pytest.raises(ValueError, match="exceeds"):
        parse_diff_stats(diff)


def test_unexpected_line_inside_hunk_raises() -> None:
    diff = _join(
        "diff --git a/x.txt b/x.txt",
        "--- a/x.txt",
        "+++ b/x.txt",
        "@@ -1 +1 @@",
        "garbage",
    )
    with pytest.raises(ValueError, match="unexpected line"):
        parse_diff_stats(diff)


def test_malformed_git_header_raises() -> None:
    with pytest.raises(ValueError, match="malformed diff --git header"):
        parse_diff_stats("diff --git just-one-token\n")


def test_unterminated_quoted_path_raises() -> None:
    with pytest.raises(ValueError, match="unterminated quoted path"):
        parse_diff_stats('diff --git "a/x.txt b/x.txt\n')


def test_absolute_path_is_rejected() -> None:
    diff = _join(
        "--- a/x.txt",
        "+++ /etc/passwd",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    with pytest.raises(ValueError, match="absolute file path"):
        parse_diff_stats(diff)


def test_header_without_prefix_is_accepted_as_plain_path() -> None:
    diff = _join(
        "--- plain.txt",
        "+++ plain.txt",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    assert parse_diff_stats(diff).files[0].path == "plain.txt"


def test_invalid_escape_in_quoted_path_raises() -> None:
    diff = _join(
        'diff --git "a/bad\\qname" "b/bad\\qname"',
        "--- a/x",
        "+++ b/x",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    with pytest.raises(ValueError, match="invalid escape"):
        parse_diff_stats(diff)
