from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d28b_diff_summary_075 import (
    DiffSummary,
    ExtensionStat,
    FileStat,
    summarize_diff,
)


def _lines(*rows: str) -> str:
    return "\n".join(rows) + "\n"


MODIFY_PY = _lines(
    "diff --git a/src/app.py b/src/app.py",
    "index 1111..2222 100644",
    "--- a/src/app.py",
    "+++ b/src/app.py",
    "@@ -1,3 +1,4 @@",
    " import os",
    "-x = 1",
    "+x = 2",
    "+y = 3",
    " print(x)",
)


def test_empty_input_yields_empty_summary() -> None:
    summary = summarize_diff("")
    assert summary == DiffSummary(files=(), extensions=())
    assert summary.total_added == 0
    assert summary.total_removed == 0


def test_whitespace_only_input_is_empty() -> None:
    assert summarize_diff("\n").files == ()
    assert summarize_diff("   ").files == ()


def test_single_modified_file_counts() -> None:
    summary = summarize_diff(MODIFY_PY)
    assert summary.files == (
        FileStat(path="src/app.py", extension=".py", added=2, removed=1),
    )
    assert summary.extensions == (
        ExtensionStat(extension=".py", files=1, added=2, removed=1),
    )
    assert summary.total_added == 2
    assert summary.total_removed == 1


def test_multiple_files_sorted_by_path_and_extension() -> None:
    text = _lines(
        "diff --git a/z.md b/z.md",
        "--- a/z.md",
        "+++ b/z.md",
        "@@ -1 +1 @@",
        "-old",
        "+new",
        "diff --git a/a/b.py b/a/b.py",
        "--- a/a/b.py",
        "+++ b/a/b.py",
        "@@ -0,0 +1,2 @@",
        "+one",
        "+two",
        "diff --git a/c.py b/c.py",
        "--- a/c.py",
        "+++ b/c.py",
        "@@ -2,2 +0,0 @@",
        "-p",
        "-q",
    )
    summary = summarize_diff(text)
    assert [f.path for f in summary.files] == ["a/b.py", "c.py", "z.md"]
    assert summary.extensions == (
        ExtensionStat(extension=".md", files=1, added=1, removed=1),
        ExtensionStat(extension=".py", files=2, added=2, removed=2),
    )
    assert summary.total_added == 3
    assert summary.total_removed == 3


def test_extension_aggregation_is_case_sensitive_and_handles_no_suffix() -> None:
    text = _lines(
        "diff --git a/Makefile b/Makefile",
        "--- a/Makefile",
        "+++ b/Makefile",
        "@@ -1 +1 @@",
        "-a",
        "+b",
        "diff --git a/.gitignore b/.gitignore",
        "--- a/.gitignore",
        "+++ b/.gitignore",
        "@@ -0,0 +1 @@",
        "+build/",
        "diff --git a/archive.tar.gz b/archive.tar.gz",
        "--- a/archive.tar.gz",
        "+++ b/archive.tar.gz",
        "@@ -1 +0,0 @@",
        "-x",
    )
    summary = summarize_diff(text)
    exts = {e.extension: e for e in summary.extensions}
    assert exts[""] == ExtensionStat(extension="", files=2, added=2, removed=1)
    assert exts[".gz"] == ExtensionStat(extension=".gz", files=1, added=0, removed=1)
    assert [e.extension for e in summary.extensions] == ["", ".gz"]


def test_new_file_uses_new_path() -> None:
    text = _lines(
        "diff --git a/new.txt b/new.txt",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/new.txt",
        "@@ -0,0 +1,2 @@",
        "+hello",
        "+world",
    )
    summary = summarize_diff(text)
    assert summary.files == (
        FileStat(path="new.txt", extension=".txt", added=2, removed=0),
    )


def test_deleted_file_falls_back_to_old_path() -> None:
    text = _lines(
        "diff --git a/gone.rs b/gone.rs",
        "deleted file mode 100644",
        "--- a/gone.rs",
        "+++ /dev/null",
        "@@ -1,2 +0,0 @@",
        "-fn a() {}",
        "-fn b() {}",
    )
    summary = summarize_diff(text)
    assert summary.files == (
        FileStat(path="gone.rs", extension=".rs", added=0, removed=2),
    )


def test_rename_without_hunks_uses_header_path_with_zero_counts() -> None:
    text = _lines(
        "diff --git a/old name.md b/new.md",
        "similarity index 100%",
        "rename from old name.md",
        "rename to new.md",
    )
    summary = summarize_diff(text)
    assert summary.files == (FileStat(path="new.md", extension=".md", added=0, removed=0),)


def test_binary_file_without_hunks_counts_zero() -> None:
    text = _lines(
        "diff --git a/img.png b/img.png",
        "index 1..2 100644",
        "Binary files a/img.png and b/img.png differ",
    )
    summary = summarize_diff(text)
    assert summary.files == (FileStat(path="img.png", extension=".png", added=0, removed=0),)


def test_removed_line_that_looks_like_header_is_counted_as_content() -> None:
    text = _lines(
        "diff --git a/notes.txt b/notes.txt",
        "--- a/notes.txt",
        "+++ b/notes.txt",
        "@@ -1,2 +1,2 @@",
        "--- not a header",
        "+++ also not a header",
        " kept",
    )
    summary = summarize_diff(text)
    assert summary.files == (FileStat(path="notes.txt", extension=".txt", added=1, removed=1),)


def test_no_newline_marker_is_ignored() -> None:
    text = _lines(
        "diff --git a/f.py b/f.py",
        "--- a/f.py",
        "+++ b/f.py",
        "@@ -1 +1 @@",
        "-a",
        "\\ No newline at end of file",
        "+b",
        "\\ No newline at end of file",
    )
    summary = summarize_diff(text)
    assert summary.files[0].added == 1
    assert summary.files[0].removed == 1


def test_omitted_hunk_counts_default_to_one() -> None:
    text = _lines(
        "--- a/one.txt",
        "+++ b/one.txt",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    summary = summarize_diff(text)
    assert summary.files == (FileStat(path="one.txt", extension=".txt", added=1, removed=1),)


def test_plain_unified_diff_without_git_header_with_two_files() -> None:
    text = _lines(
        "--- a/x.py",
        "+++ b/x.py",
        "@@ -1 +1 @@",
        "-a",
        "+b",
        "--- a/y.py",
        "+++ b/y.py",
        "@@ -1 +1,2 @@",
        "-a",
        "+b",
        "+c",
    )
    summary = summarize_diff(text)
    assert [(f.path, f.added, f.removed) for f in summary.files] == [
        ("x.py", 1, 1),
        ("y.py", 2, 1),
    ]


def test_same_path_in_two_sections_is_aggregated() -> None:
    text = _lines(
        "diff --git a/d.py b/d.py",
        "--- a/d.py",
        "+++ b/d.py",
        "@@ -1 +1 @@",
        "-a",
        "+b",
        "diff --git a/d.py b/d.py",
        "--- a/d.py",
        "+++ b/d.py",
        "@@ -5,0 +5,2 @@",
        "+c",
        "+d",
    )
    summary = summarize_diff(text)
    assert summary.files == (FileStat(path="d.py", extension=".py", added=3, removed=1),)


def test_timestamp_after_tab_is_stripped() -> None:
    text = _lines(
        "--- a/t.txt\t2026-01-01 00:00:00",
        "+++ b/t.txt\t2026-01-02 00:00:00",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    assert summarize_diff(text).files[0].path == "t.txt"


def test_crlf_line_endings_are_supported() -> None:
    text = (
        "diff --git a/w.py b/w.py\r\n"
        "--- a/w.py\r\n"
        "+++ b/w.py\r\n"
        "@@ -1 +1 @@\r\n"
        "-a\r\n"
        "+b\r\n"
    )
    assert summarize_diff(text).files == (
        FileStat(path="w.py", extension=".py", added=1, removed=1),
    )


def test_quoted_path_is_unquoted() -> None:
    text = _lines(
        '--- "a/with space.txt"',
        '+++ "b/with space.txt"',
        "@@ -1 +1 @@",
        "-a",
        "+b",
    )
    assert summarize_diff(text).files[0].path == "with space.txt"


def test_hunk_without_trailing_newline_is_accepted() -> None:
    text = "--- a/e.py\n+++ b/e.py\n@@ -1 +1 @@\n-a\n+b"
    assert summarize_diff(text).total_added == 1


def test_results_are_deterministic_and_independent_of_file_order() -> None:
    forward = summarize_diff(MODIFY_PY + _lines(
        "diff --git a/b.md b/b.md",
        "--- a/b.md",
        "+++ b/b.md",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    again = summarize_diff(MODIFY_PY + _lines(
        "diff --git a/b.md b/b.md",
        "--- a/b.md",
        "+++ b/b.md",
        "@@ -1 +1 @@",
        "-a",
        "+b",
    ))
    assert forward == again
    assert [f.path for f in forward.files] == sorted(f.path for f in forward.files)


def test_results_are_frozen_dataclasses() -> None:
    summary = summarize_diff(MODIFY_PY)
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.files[0].added = 99  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.total_added = 1  # type: ignore[misc]


@pytest.mark.parametrize("value", [None, b"--- a/x\n", 123, ["+a"]])
def test_non_string_input_raises_type_error(value: object) -> None:
    with pytest.raises(TypeError):
        summarize_diff(value)  # type: ignore[arg-type]


def test_hunk_before_any_file_header_raises() -> None:
    with pytest.raises(ValueError, match="before any file header"):
        summarize_diff("@@ -1 +1 @@\n-a\n+b\n")


def test_malformed_hunk_header_raises() -> None:
    text = _lines("--- a/x.py", "+++ b/x.py", "@@ nonsense @@")
    with pytest.raises(ValueError, match="malformed hunk header"):
        summarize_diff(text)


def test_unexpected_line_inside_hunk_raises() -> None:
    text = _lines("--- a/x.py", "+++ b/x.py", "@@ -1 +1 @@", "oops")
    with pytest.raises(ValueError, match="unexpected line inside hunk"):
        summarize_diff(text)


def test_more_lines_than_declared_raises() -> None:
    text = _lines("--- a/x.py", "+++ b/x.py", "@@ -1 +1 @@", "-a", "-b", "+c")
    with pytest.raises(ValueError, match="more lines than its header"):
        summarize_diff(text)


def test_truncated_hunk_raises() -> None:
    text = _lines("--- a/x.py", "+++ b/x.py", "@@ -1,2 +1,2 @@", "-a", "+b")
    with pytest.raises(ValueError, match="truncated"):
        summarize_diff(text)


@pytest.mark.parametrize(
    "header",
    [
        "+++ b//etc/passwd",
        "+++ /abs/path.py",
        "+++ b/../escape.py",
        "+++ b/",
        "+++ ",
    ],
)
def test_unsafe_or_empty_paths_raise(header: str) -> None:
    text = _lines("--- a/x.py", header, "@@ -1 +1 @@", "-a", "+b")
    with pytest.raises(ValueError, match="unsafe or empty path"):
        summarize_diff(text)


def test_diff_git_header_without_any_path_raises() -> None:
    with pytest.raises(ValueError, match="no determinable file path"):
        summarize_diff("diff --git \n")
