import re

import pytest

from repo_ready.d28b_diff_summary_125 import (
    DiffParseError,
    DiffSummary,
    ExtensionStats,
    FileDiffStats,
    extension_of,
    parse_unified_diff,
    summarize_diff,
)

GIT_DIFF = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-import sys
+import re
+import json
 print(os)
@@ -10,2 +11,1 @@ def main():
-    old()
-    older()
+    new()
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-Old title
+New title
"""


def test_parses_git_diff_sorted_by_path():
    assert parse_unified_diff(GIT_DIFF) == (
        FileDiffStats(path="README.md", added=1, removed=1),
        FileDiffStats(path="src/app.py", added=3, removed=3),
    )


def test_summary_groups_by_extension():
    summary = summarize_diff(GIT_DIFF)
    assert summary.extensions == (
        ExtensionStats(extension=".md", files=1, added=1, removed=1),
        ExtensionStats(extension=".py", files=1, added=3, removed=3),
    )
    assert summary.total_added == 4
    assert summary.total_removed == 4


def test_extension_aggregates_multiple_files():
    diff = (
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n x\n+y\n"
        "--- a/b.PY\n+++ b/b.PY\n@@ -1,2 +1 @@\n-x\n y\n"
        "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
    )
    summary = summarize_diff(diff)
    assert summary.extensions == (
        ExtensionStats(extension="", files=1, added=1, removed=1),
        ExtensionStats(extension=".py", files=2, added=1, removed=1),
    )
    assert [item.changed for item in summary.files] == [2, 1, 1]
    assert summary.extensions[1].changed == 2


def test_empty_input_gives_empty_summary():
    assert parse_unified_diff("") == ()
    assert summarize_diff("") == DiffSummary(files=(), extensions=())
    assert summarize_diff("").total_added == 0


def test_metadata_only_lines_are_ignored():
    diff = (
        "diff --git a/img.png b/img.png\n"
        "new file mode 100644\n"
        "Binary files /dev/null and b/img.png differ\n"
    )
    assert parse_unified_diff(diff) == ()


def test_new_file_uses_new_path():
    diff = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+a\n+b\n"
    assert parse_unified_diff(diff) == (FileDiffStats("new.txt", 2, 0),)


def test_deleted_file_uses_old_path():
    diff = "--- a/gone.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"
    assert parse_unified_diff(diff) == (FileDiffStats("gone.txt", 0, 2),)


def test_header_without_hunks_counts_zero():
    diff = "--- a/same.txt\n+++ b/same.txt\n"
    assert parse_unified_diff(diff) == (FileDiffStats("same.txt", 0, 0),)


def test_plain_diff_paths_and_timestamps():
    diff = (
        "--- old/file.c\t2024-01-01 00:00:00\n"
        "+++ new/file.c\t2024-01-02 00:00:00\n"
        "@@ -1 +1 @@\n-a\n+b\n"
    )
    assert parse_unified_diff(diff) == (FileDiffStats("new/file.c", 1, 1),)


def test_repeated_path_is_merged():
    section = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    assert parse_unified_diff(section * 2) == (FileDiffStats("x.py", 2, 2),)


def test_content_lines_resembling_headers_inside_hunk():
    diff = (
        "--- a/notes.txt\n+++ b/notes.txt\n"
        "@@ -1,2 +1,2 @@\n"
        "--- removed dashes\n"
        "-@@ not a hunk\n"
        "+++ added pluses\n"
        "+\fform feed\n"
    )
    assert parse_unified_diff(diff) == (FileDiffStats("notes.txt", 2, 2),)


def test_no_newline_marker_and_crlf():
    diff = (
        "--- a/a.txt\r\n+++ b/a.txt\r\n@@ -1 +1 @@\r\n"
        "-a\r\n\\ No newline at end of file\r\n+b\r\n"
        "\\ No newline at end of file"
    )
    assert parse_unified_diff(diff) == (FileDiffStats("a.txt", 1, 1),)


def test_ordering_is_deterministic():
    first = "--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-a\n+b\n"
    second = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-a\n+b\n"
    assert summarize_diff(first + second) == summarize_diff(second + first)
    assert [item.path for item in parse_unified_diff(first + second)] == [
        "a.txt",
        "b.txt",
    ]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("a.py", ".py"),
        ("dir.d/README", ""),
        (".gitignore", ""),
        ("archive.tar.GZ", ".gz"),
        ("src/x.Py", ".py"),
    ],
)
def test_extension_of(path, expected):
    assert extension_of(path) == expected


def test_extension_of_rejects_bad_input():
    with pytest.raises(TypeError):
        extension_of(None)
    with pytest.raises(ValueError):
        extension_of("")


@pytest.mark.parametrize("value", [None, b"--- a/x\n", 42, ["--- a/x"]])
def test_rejects_non_string_input(value):
    with pytest.raises(TypeError):
        parse_unified_diff(value)
    with pytest.raises(TypeError):
        summarize_diff(value)


@pytest.mark.parametrize(
    ("diff", "line_number", "fragment"),
    [
        ("@@ -1 +1 @@\n-a\n+b\n", 1, "before any file header"),
        ("--- a/x\n+++ b/x\n@@ -1 +1\n", 3, "malformed hunk header"),
        ("--- a/x\n+++ b/x\n@@ -a +1 @@\n", 3, "malformed hunk header"),
        ("--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n", 3, "zero lines"),
        ("--- a/x\nindex abc\n", 2, "expected '+++'"),
        ("--- a/x\n", 1, "ends after '---'"),
        ("+++ b/x\n", 1, "without preceding '---'"),
        ("--- \n+++ b/x\n", 1, "missing path"),
        ("--- a/\n+++ b/x\n", 1, "empty path"),
        ("--- /dev/null\n+++ /dev/null\n", 2, "both sides"),
        ("--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n", 4, "ends inside a hunk"),
        ("--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n-b\n", 5, "removed line exceeds"),
        ("--- a/x\n+++ b/x\n@@ -1,2 +1 @@\n+a\n+b\n", 5, "added line exceeds"),
        ("--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n c\n", 5, "context line exceeds"),
        ("--- a/x\n+++ b/x\n@@ -1 +1 @@\n\n", 4, "unexpected line"),
        ("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n", 4, "unexpected line"),
    ],
)
def test_malformed_diffs_raise(diff, line_number, fragment):
    with pytest.raises(DiffParseError, match=re.escape(fragment)) as excinfo:
        parse_unified_diff(diff)
    assert excinfo.value.line_number == line_number
    assert isinstance(excinfo.value, ValueError)


def test_dataclasses_are_frozen():
    stats = FileDiffStats("a.py", 1, 0)
    with pytest.raises(AttributeError):
        stats.added = 5  # type: ignore[misc]
