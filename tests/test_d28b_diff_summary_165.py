from __future__ import annotations

import re

import pytest

from repo_ready.d28b_diff_summary_165 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileStat,
    extension_of,
    parse_diff_stats,
    summarize_diff,
)

GIT_DIFF = """\
diff --git a/src/b.py b/src/b.py
index 1111111..2222222 100644
--- a/src/b.py
+++ b/src/b.py
@@ -1,3 +1,4 @@
 import os
-import sys
+import re
+import json
 x = 1
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -10,2 +10,2 @@ Heading
-old
+new
 tail
diff --git a/src/a.py b/src/a.py
new file mode 100644
--- /dev/null
+++ b/src/a.py
@@ -0,0 +1,2 @@
+print(1)
+print(2)
"""


def test_empty_input_yields_empty_summary() -> None:
    assert parse_diff_stats("") == ()
    summary = summarize_diff("")
    assert summary == DiffSummary(files=(), extensions=())
    assert summary.total_added == 0
    assert summary.total_removed == 0


def test_non_diff_text_is_ignored() -> None:
    assert parse_diff_stats("commit abc\nAuthor: someone\n\n    message\n") == ()


def test_git_diff_counts_sorted_by_path() -> None:
    assert parse_diff_stats(GIT_DIFF) == (
        FileStat("README.md", 1, 1),
        FileStat("src/a.py", 2, 0),
        FileStat("src/b.py", 2, 1),
    )


def test_summary_groups_by_extension() -> None:
    summary = summarize_diff(GIT_DIFF)
    assert summary.extensions == (
        ExtensionStat(".md", files=1, added=1, removed=1),
        ExtensionStat(".py", files=2, added=4, removed=1),
    )
    assert summary.total_added == 5
    assert summary.total_removed == 2


def test_ordering_is_independent_of_input_order() -> None:
    sections = GIT_DIFF.split("diff --git ")[1:]
    reversed_diff = "".join("diff --git " + s for s in reversed(sections))
    assert summarize_diff(reversed_diff) == summarize_diff(GIT_DIFF)


def test_deleted_file_uses_old_path() -> None:
    diff = "--- a/gone.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"
    assert parse_diff_stats(diff) == (FileStat("gone.txt", 0, 2),)


def test_repeated_path_is_merged() -> None:
    diff = (
        "--- a/x.c\n+++ b/x.c\n@@ -1 +1 @@\n-a\n+b\n"
        "--- a/x.c\n+++ b/x.c\n@@ -5,0 +6,1 @@\n+c\n"
    )
    assert parse_diff_stats(diff) == (FileStat("x.c", 2, 1),)


def test_multiple_hunks_and_header_like_content_lines() -> None:
    diff = (
        "--- a/f.txt\n+++ b/f.txt\n"
        "@@ -1,2 +1,2 @@\n---- dashes\n++++ pluses\n ctx\n"
        "@@ -9 +9,0 @@\n-gone\n"
    )
    assert parse_diff_stats(diff) == (FileStat("f.txt", 1, 2),)


def test_plain_diff_u_headers_with_timestamps_and_crlf() -> None:
    diff = (
        "--- old/name.TXT\t2024-01-01 00:00:00\r\n"
        "+++ new/name.TXT\t2024-01-02 00:00:00\r\n"
        "@@ -1 +1 @@\r\n-a\r\n+b\r\n"
    )
    summary = summarize_diff(diff)
    assert summary.files == (FileStat("new/name.TXT", 1, 1),)
    assert summary.extensions == (ExtensionStat(".txt", 1, 1, 1),)


def test_no_newline_marker_is_not_counted() -> None:
    diff = (
        "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n"
        "+b\n\\ No newline at end of file\n"
    )
    assert parse_diff_stats(diff) == (FileStat("f", 1, 1),)


def test_file_header_without_hunks_has_zero_counts() -> None:
    diff = "--- a/bin.png\n+++ b/bin.png\n"
    assert parse_diff_stats(diff) == (FileStat("bin.png", 0, 0),)


def test_zero_count_hunk_boundary() -> None:
    diff = "--- a/f\n+++ b/f\n@@ -0,0 +0,0 @@\n"
    assert parse_diff_stats(diff) == (FileStat("f", 0, 0),)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("src/a.py", ".py"),
        ("A.TAR.GZ", ".gz"),
        ("Makefile", ""),
        (".gitignore", ""),
        ("dir.d/file", ""),
    ],
)
def test_extension_of(path: str, expected: str) -> None:
    assert extension_of(path) == expected


def test_extension_of_rejects_bad_input() -> None:
    with pytest.raises(TypeError):
        extension_of(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        extension_of("")


@pytest.mark.parametrize("value", [None, b"--- a\n", 3, ["x"]])
def test_non_str_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        parse_diff_stats(value)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        summarize_diff(value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("diff", "line_number", "fragment"),
    [
        ("@@ -1 +1 @@\n-a\n+b\n", 1, "before any file header"),
        ("--- a/f\n+++ b/f\n@@ -x +1 @@\n", 3, "malformed hunk header"),
        ("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n", 4, "ends inside a hunk"),
        ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n", 5, "does not fit"),
        ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n\n", 4, "does not fit"),
        ("--- a/f\n+++ b/f\n@@ -1 +1 @@\n?a\n", 4, "does not fit"),
        ("--- a/f\nnot a header\n", 1, "without '+++'"),
        ("--- a/f\n", 1, "without '+++'"),
        ("+++ b/f\n", 1, "without '---'"),
        ("--- /dev/null\n+++ /dev/null\n", 1, "both sides"),
        ("--- a/\n+++ b/f\n", 1, "empty path"),
    ],
)
def test_malformed_input_raises(diff: str, line_number: int, fragment: str) -> None:
    with pytest.raises(DiffParseError, match=re.escape(fragment)) as info:
        parse_diff_stats(diff)
    assert info.value.line_number == line_number
    assert isinstance(info.value, ValueError)


def test_dataclasses_are_frozen() -> None:
    stat = FileStat("a.py", 1, 0)
    with pytest.raises(AttributeError):
        stat.added = 2  # type: ignore[misc]
    assert stat.extension == ".py"
