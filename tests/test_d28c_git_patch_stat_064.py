from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d28c_git_patch_stat_064 import (
    FileStat,
    PatchStatError,
    check_allowlist,
    is_path_allowed,
    parse_patch,
    total_changes,
)

MODIFIED = "\n".join(
    [
        "diff --git a/src/a.py b/src/a.py",
        "index 1111..2222 100644",
        "--- a/src/a.py",
        "+++ b/src/a.py",
        "@@ -1,3 +1,4 @@",
        " keep",
        "-old",
        "+new",
        "+extra",
        " end",
    ]
) + "\n"

ADDED = "\n".join(
    [
        "diff --git a/new.py b/new.py",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/new.py",
        "@@ -0,0 +1,2 @@",
        "+a",
        "+b",
    ]
)

DELETED = "\n".join(
    [
        "diff --git a/gone.py b/gone.py",
        "deleted file mode 100644",
        "--- a/gone.py",
        "+++ /dev/null",
        "@@ -1,2 +0,0 @@",
        "-a",
        "-b",
    ]
)

RENAMED = "\n".join(
    [
        "diff --git a/old.txt b/new.txt",
        "similarity index 90%",
        "rename from old.txt",
        "rename to new.txt",
        "--- a/old.txt",
        "+++ b/new.txt",
        "@@ -1 +1 @@",
        "-x",
        "+y",
    ]
)


def test_empty_input_yields_no_stats():
    assert parse_patch("") == []
    assert parse_patch("\n\n") == []


def test_modified_file_counts_and_status():
    (stat,) = parse_patch(MODIFIED)
    assert stat == FileStat("src/a.py", None, "modified", 2, 1, False)


def test_added_file():
    (stat,) = parse_patch(ADDED)
    assert stat == FileStat("new.py", None, "added", 2, 0, False)


def test_deleted_file_uses_old_path():
    (stat,) = parse_patch(DELETED)
    assert stat == FileStat("gone.py", None, "deleted", 0, 2, False)


def test_rename_detected_with_old_path():
    (stat,) = parse_patch(RENAMED)
    assert stat == FileStat("new.txt", "old.txt", "renamed", 1, 1, False)


def test_copy_detected():
    text = "\n".join(
        [
            "diff --git a/a.txt b/b.txt",
            "copy from a.txt",
            "copy to b.txt",
        ]
    )
    (stat,) = parse_patch(text)
    assert stat == FileStat("b.txt", "a.txt", "copied", 0, 0, False)


def test_binary_file_marked():
    text = "\n".join(
        [
            "diff --git a/img.png b/img.png",
            "index 1..2 100644",
            "Binary files a/img.png and b/img.png differ",
        ]
    )
    (stat,) = parse_patch(text)
    assert stat.is_binary is True
    assert (stat.additions, stat.deletions) == (0, 0)


def test_empty_new_file_without_hunks():
    text = "diff --git a/empty.txt b/empty.txt\nnew file mode 100644\n"
    (stat,) = parse_patch(text)
    assert stat == FileStat("empty.txt", None, "added", 0, 0, False)


def test_no_newline_marker_is_ignored():
    text = "\n".join(
        [
            "diff --git a/f b/f",
            "--- a/f",
            "+++ b/f",
            "@@ -1 +1 @@",
            "-a",
            "\\ No newline at end of file",
            "+a",
            "\\ No newline at end of file",
        ]
    )
    (stat,) = parse_patch(text)
    assert (stat.additions, stat.deletions) == (1, 1)


def test_content_lines_looking_like_headers_are_counted():
    text = "\n".join(
        [
            "diff --git a/f b/f",
            "--- a/f",
            "+++ b/f",
            "@@ -1 +1 @@",
            "--- x",
            "+++ y",
        ]
    )
    (stat,) = parse_patch(text)
    assert (stat.path, stat.additions, stat.deletions) == ("f", 1, 1)


def test_multiple_files_sorted_by_path():
    text = "\n".join(
        [
            "diff --git a/z.py b/z.py",
            "--- a/z.py",
            "+++ b/z.py",
            "@@ -1 +1 @@",
            "-a",
            "+b",
            "diff --git a/a.py b/a.py",
            "--- a/a.py",
            "+++ b/a.py",
            "@@ -1,2 +1 @@",
            "-a",
            "-c",
            "+b",
        ]
    )
    stats = parse_patch(text)
    assert [s.path for s in stats] == ["a.py", "z.py"]
    assert total_changes(stats) == (2, 3)


def test_plain_unified_diff_without_git_header():
    text = "--- a/p.txt\n+++ b/p.txt\n@@ -1 +1 @@\n-a\n+b\n"
    (stat,) = parse_patch(text)
    assert stat == FileStat("p.txt", None, "modified", 1, 1, False)


def test_quoted_path_with_space():
    text = "\n".join(
        [
            'diff --git "a/sp ace" "b/sp ace"',
            '--- "a/sp ace"',
            '+++ "b/sp ace"',
            "@@ -1 +1 @@",
            "-a",
            "+b",
        ]
    )
    (stat,) = parse_patch(text)
    assert stat.path == "sp ace"


def test_unquoted_path_with_space_in_header():
    text = "diff --git a/my file.txt b/my file.txt\n"
    (stat,) = parse_patch(text)
    assert stat.path == "my file.txt"


def test_hunk_without_count_defaults_to_one():
    text = "--- a/f\n+++ b/f\n@@ -5 +5 @@\n-a\n+b\n"
    (stat,) = parse_patch(text)
    assert (stat.additions, stat.deletions) == (1, 1)


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_patch(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_patch(b"diff")  # type: ignore[arg-type]


def test_hunk_before_header_is_error():
    with pytest.raises(PatchStatError):
        parse_patch("@@ -1 +1 @@\n-a\n+b\n")


def test_truncated_hunk_is_error():
    text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n"
    with pytest.raises(PatchStatError, match="truncated"):
        parse_patch(text)


def test_hunk_count_mismatch_is_error():
    text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n+c\n"
    with pytest.raises(PatchStatError, match="count mismatch"):
        parse_patch(text)


def test_malformed_hunk_line_is_error():
    text = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n?bad\n"
    with pytest.raises(PatchStatError, match="malformed hunk line"):
        parse_patch(text)


def test_plus_header_without_minus_is_error():
    with pytest.raises(PatchStatError):
        parse_patch("+++ b/f\n")


def test_unterminated_quoted_path_is_error():
    text = '--- "a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n'
    with pytest.raises(PatchStatError, match="unterminated"):
        parse_patch(text)


def test_unsafe_parent_path_is_error():
    text = "--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(PatchStatError, match="unsafe"):
        parse_patch(text)


def test_absolute_path_is_error():
    text = "--- /abs\n+++ /abs\n@@ -1 +1 @@\n-a\n+b\n"
    with pytest.raises(PatchStatError, match="unsafe"):
        parse_patch(text)


def test_file_stat_is_frozen():
    (stat,) = parse_patch(ADDED)
    with pytest.raises(dataclasses.FrozenInstanceError):
        stat.path = "other"  # type: ignore[misc]


def test_is_path_allowed_directory_and_exact():
    assert is_path_allowed("src/x.py", ["src/"]) is True
    assert is_path_allowed("srcx/y.py", ["src/"]) is False
    assert is_path_allowed("README.md", ["README.md"]) is True
    assert is_path_allowed("README.md.bak", ["README.md"]) is False


def test_is_path_allowed_glob_and_empty_allowlist():
    assert is_path_allowed("docs/a.md", ["*.md"]) is True
    assert is_path_allowed("a.py", ["*.md"]) is False
    assert is_path_allowed("a.py", []) is False


def test_is_path_allowed_validates_inputs():
    with pytest.raises(PatchStatError):
        is_path_allowed("", ["x"])
    with pytest.raises(PatchStatError):
        is_path_allowed("a/../b", ["x"])
    with pytest.raises(TypeError):
        is_path_allowed(None, ["x"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        is_path_allowed("a", [""])
    with pytest.raises(TypeError):
        is_path_allowed("a", [1])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        is_path_allowed("a", "src/")  # type: ignore[arg-type]


def test_check_allowlist_returns_sorted_unique_disallowed():
    assert check_allowlist(["b.py", "a.py", "src/x.py", "a.py"], ["src/"]) == (
        "a.py",
        "b.py",
    )


def test_check_allowlist_edge_cases():
    assert check_allowlist([], ["src/"]) == ()
    assert check_allowlist(["a.py"], ["a.py"]) == ()
    with pytest.raises(TypeError):
        check_allowlist("a.py", ["x"])  # type: ignore[arg-type]


def test_total_changes_sums_and_handles_empty():
    assert total_changes([]) == (0, 0)
    stats = parse_patch(MODIFIED) + parse_patch(DELETED)
    assert total_changes(stats) == (2, 3)


def test_total_changes_rejects_wrong_type():
    with pytest.raises(TypeError):
        total_changes([object()])  # type: ignore[list-item]
