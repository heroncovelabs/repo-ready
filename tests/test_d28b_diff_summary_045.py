"""Unit tests for repo_ready.d28b_diff_summary_045."""

from __future__ import annotations

import pytest

from repo_ready.d28b_diff_summary_045 import (
    DiffFileStats,
    DiffSummary,
    ExtensionStats,
    parse_unified_diff,
    summarize_by_extension,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-x = 1
+x = 2
+y = 3
 print(x)
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
"""


def test_empty_string_gives_empty_summary() -> None:
    assert parse_unified_diff("") == DiffSummary()


def test_headers_only_without_hunks_have_zero_counts() -> None:
    text = "diff --git a/img.png b/img.png\nBinary files a/img.png and b/img.png differ\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="img.png", added=0, removed=0),)


def test_git_diff_counts_per_path_and_sorted() -> None:
    summary = parse_unified_diff(GIT_DIFF)
    assert summary.files == (
        DiffFileStats(path="README.md", added=1, removed=1),
        DiffFileStats(path="src/app.py", added=2, removed=1),
    )
    assert summary.total_added == 3
    assert summary.total_removed == 2


def test_by_extension_totals() -> None:
    summary = parse_unified_diff(GIT_DIFF)
    assert summary.by_extension == (
        ExtensionStats(extension=".md", added=1, removed=1, files=1),
        ExtensionStats(extension=".py", added=2, removed=1, files=1),
    )


def test_plain_unified_diff_without_git_header() -> None:
    text = "--- a/lib/m.txt\n+++ b/lib/m.txt\n@@ -1,3 +1,2 @@\n-a\n-b\n+c\n d\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="lib/m.txt", added=1, removed=2),)


def test_new_file_uses_new_side_path() -> None:
    text = (
        "diff --git a/new.go b/new.go\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/new.go\n"
        "@@ -0,0 +1,2 @@\n"
        "+package main\n"
        "+\n"
    )
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="new.go", added=2, removed=0),)


def test_deleted_file_uses_old_side_path() -> None:
    text = (
        "diff --git a/gone.rs b/gone.rs\n"
        "deleted file mode 100644\n"
        "--- a/gone.rs\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-fn a() {}\n"
        "-fn b() {}\n"
    )
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="gone.rs", added=0, removed=2),)


def test_content_lines_resembling_headers_are_counted() -> None:
    text = (
        "--- a/x.txt\n"
        "+++ b/x.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "--- not a header\n"
        "+++ also not a header\n"
    )
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="x.txt", added=1, removed=1),)


def test_no_newline_marker_and_crlf_lines() -> None:
    text = "--- a/c.py\r\n+++ b/c.py\r\n@@ -1 +1 @@\r\n-a\r\n\\ No newline at end of file\r\n+b\r\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="c.py", added=1, removed=1),)


def test_hunk_header_without_counts_defaults_to_one() -> None:
    text = "--- a/s.sh\n+++ b/s.sh\n@@ -4 +4 @@\n-echo a\n+echo b\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="s.sh", added=1, removed=1),)


def test_zero_length_hunk_is_accepted() -> None:
    text = "--- a/e.txt\n+++ b/e.txt\n@@ -0,0 +0,0 @@\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="e.txt", added=0, removed=0),)


def test_repeated_path_is_merged() -> None:
    text = (
        "--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a\n+b\n"
        "--- a/m.py\n+++ b/m.py\n@@ -5,0 +5 @@\n+c\n"
    )
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="m.py", added=2, removed=1),)


def test_crlf_line_endings_in_git_diff() -> None:
    text = GIT_DIFF.replace("\n", "\r\n")
    assert parse_unified_diff(text) == parse_unified_diff(GIT_DIFF)


def test_timestamp_after_tab_is_ignored() -> None:
    text = "--- a/t.txt\t2026-01-01\n+++ b/t.txt\t2026-01-02\n@@ -1 +1 @@\n-a\n+b\n"
    summary = parse_unified_diff(text)
    assert summary.files == (DiffFileStats(path="t.txt", added=1, removed=1),)


def test_extension_for_file_without_suffix() -> None:
    text = "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
    summary = parse_unified_diff(text)
    assert summary.by_extension == (
        ExtensionStats(extension="", added=1, removed=1, files=1),
    )


def test_non_str_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        parse_unified_diff(b"--- a\n")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_unified_diff(None)  # type: ignore[arg-type]


def test_hunk_before_file_header_raises() -> None:
    with pytest.raises(ValueError, match="before a file header"):
        parse_unified_diff("@@ -1 +1 @@\n-a\n+b\n")


def test_malformed_hunk_header_raises() -> None:
    with pytest.raises(ValueError, match="malformed hunk"):
        parse_unified_diff("--- a/x\n+++ b/x\n@@ nonsense @@\n")


def test_plus_header_without_minus_raises() -> None:
    with pytest.raises(ValueError, match="without preceding"):
        parse_unified_diff("+++ b/x\n")


def test_truncated_hunk_raises() -> None:
    with pytest.raises(ValueError, match="truncated"):
        parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n")


def test_overlong_hunk_raises() -> None:
    with pytest.raises(ValueError, match="more lines"):
        parse_unified_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n-b\n")


def test_unexpected_line_inside_hunk_raises() -> None:
    with pytest.raises(ValueError, match="unexpected line"):
        parse_unified_diff("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\nzzz\n")


def test_malformed_diff_git_header_raises() -> None:
    with pytest.raises(ValueError, match="malformed diff --git"):
        parse_unified_diff("diff --git a/only\n")


def test_quoted_path_raises() -> None:
    with pytest.raises(ValueError, match="quoted"):
        parse_unified_diff('--- "a/x\\ty"\n+++ "b/x\\ty"\n@@ -1 +1 @@\n-a\n+b\n')


def test_empty_header_path_raises() -> None:
    with pytest.raises(ValueError, match="empty path"):
        parse_unified_diff("--- a/\n+++ b/\n")


def test_summary_is_deterministic() -> None:
    assert parse_unified_diff(GIT_DIFF) == parse_unified_diff(GIT_DIFF)


def test_file_stats_validation() -> None:
    assert DiffFileStats(path="a.py").extension == ".py"
    assert DiffFileStats(path="dir/.env").extension == ""
    with pytest.raises(TypeError):
        DiffFileStats(path=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiffFileStats(path="")
    with pytest.raises(TypeError):
        DiffFileStats(path="a", added=True)
    with pytest.raises(TypeError):
        DiffFileStats(path="a", removed=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DiffFileStats(path="a", added=-1)
    with pytest.raises(ValueError):
        DiffFileStats(path="a", removed=-2)


def test_extension_stats_validation() -> None:
    assert ExtensionStats(extension=".py").files == 0
    with pytest.raises(TypeError):
        ExtensionStats(extension=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ExtensionStats(extension=".py", added=-1)
    with pytest.raises(TypeError):
        ExtensionStats(extension=".py", files="1")  # type: ignore[arg-type]


def test_summarize_by_extension_empty_and_sorted() -> None:
    assert summarize_by_extension([]) == ()
    result = summarize_by_extension(
        [
            DiffFileStats(path="b.txt", added=1),
            DiffFileStats(path="a.md", removed=2),
            DiffFileStats(path="c.txt", added=3, removed=4),
        ]
    )
    assert result == (
        ExtensionStats(extension=".md", added=0, removed=2, files=1),
        ExtensionStats(extension=".txt", added=4, removed=4, files=2),
    )


def test_summarize_by_extension_rejects_wrong_items() -> None:
    with pytest.raises(TypeError):
        summarize_by_extension(["a.py"])  # type: ignore[list-item]
