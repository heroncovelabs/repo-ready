import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_094 import (
    FileStat,
    PatchStat,
    PatchStatError,
    check_allowlist,
    compute_patch_stat,
    is_path_allowed,
    parse_patch,
)

MODIFIED = """\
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
@@ -10 +11 @@
-old
+new
"""

ADDED = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+body
\\ No newline at end of file
"""

DELETED = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
index 4444444..0000000
--- a/old.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-one
-two
"""

RENAMED = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -2 +2 @@
-x = 1
+x = 2
"""

PURE_RENAME = """\
diff --git a/same.txt b/moved/same.txt
similarity index 100%
rename from same.txt
rename to moved/same.txt
"""


def section(*lines: str) -> str:
    return "\n".join(lines) + "\n"


class TestParseHappyPaths(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(parse_patch(""), ())
        self.assertEqual(parse_patch("\n  \n"), ())

    def test_modified_file_counts_multiple_hunks(self) -> None:
        (stat,) = parse_patch(MODIFIED)
        self.assertEqual(stat, FileStat("src/app.py", "src/app.py", "modified", 3, 2))
        self.assertEqual(stat.path, "src/app.py")
        self.assertFalse(stat.is_rename)

    def test_added_file_with_no_newline_marker(self) -> None:
        (stat,) = parse_patch(ADDED)
        self.assertEqual(stat, FileStat(None, "docs/new.md", "added", 2, 0))
        self.assertEqual(stat.touched_paths, ("docs/new.md",))

    def test_deleted_file(self) -> None:
        (stat,) = parse_patch(DELETED)
        self.assertEqual(stat, FileStat("old.txt", None, "deleted", 0, 2))
        self.assertEqual(stat.path, "old.txt")

    def test_rename_with_edits(self) -> None:
        (stat,) = parse_patch(RENAMED)
        self.assertEqual(stat, FileStat("lib/a.py", "lib/b.py", "renamed", 1, 1, similarity=90))
        self.assertTrue(stat.is_rename)
        self.assertEqual(stat.touched_paths, ("lib/a.py", "lib/b.py"))

    def test_pure_rename_without_hunks(self) -> None:
        (stat,) = parse_patch(PURE_RENAME)
        self.assertEqual(
            stat, FileStat("same.txt", "moved/same.txt", "renamed", 0, 0, similarity=100)
        )

    def test_copy(self) -> None:
        text = section(
            "diff --git a/a.cfg b/b.cfg",
            "similarity index 0%",
            "copy from a.cfg",
            "copy to b.cfg",
        )
        (stat,) = parse_patch(text)
        self.assertEqual(stat.status, "copied")
        self.assertEqual(stat.similarity, 0)

    def test_binary_and_mode_only_changes(self) -> None:
        text = section(
            "diff --git a/img.png b/img.png",
            "index 1..2 100644",
            "Binary files a/img.png and b/img.png differ",
            "diff --git a/run.sh b/run.sh",
            "old mode 100644",
            "new mode 100755",
        )
        binary, mode = parse_patch(text)
        self.assertEqual(binary, FileStat("img.png", "img.png", "modified", binary=True))
        self.assertEqual(mode, FileStat("run.sh", "run.sh", "modified"))

    def test_path_containing_space_b_slash(self) -> None:
        text = section(
            "diff --git a/x b/y b/x b/y",
            "--- a/x b/y",
            "+++ b/x b/y",
            "@@ -1 +1 @@",
            "-a",
            "+b",
        )
        (stat,) = parse_patch(text)
        self.assertEqual(stat.path, "x b/y")

    def test_hunk_lines_that_look_like_headers(self) -> None:
        text = section(
            "diff --git a/f b/f",
            "--- a/f",
            "+++ b/f",
            "@@ -1,2 +1,2 @@",
            "--- a/fake",
            "+++ b/fake",
            "-diff --git a/x b/x",
            "+@@ -1 +1 @@",
        )
        (stat,) = parse_patch(text)
        self.assertEqual((stat.additions, stat.deletions), (2, 2))

    def test_hunk_with_omitted_counts_and_crlf(self) -> None:
        text = "diff --git a/f b/f\r\n--- a/f\r\n+++ b/f\r\n@@ -3 +3 @@\r\n-a\r\n+b\r\n"
        (stat,) = parse_patch(text)
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_output_sorted_by_path_and_deterministic(self) -> None:
        text = MODIFIED + DELETED + RENAMED + ADDED
        first = parse_patch(text)
        self.assertEqual(
            [item.path for item in first], ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"]
        )
        self.assertEqual(first, parse_patch(DELETED + ADDED + MODIFIED + RENAMED))

    def test_results_are_frozen(self) -> None:
        (stat,) = parse_patch(MODIFIED)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.additions = 0  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, message: str) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch(text)
        self.assertEqual(str(ctx.exception), message)

    def test_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch(b"diff")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_patch(None)  # type: ignore[arg-type]

    def test_preamble_rejected(self) -> None:
        self.assert_error("hello\n" + MODIFIED, "line 1: expected a 'diff --git' header")

    def test_errors_do_not_echo_content(self) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch("diff --git a/f b/f\nAPI_TOKEN=hunter2\n")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertEqual(str(ctx.exception), "line 2: unrecognised header line")

    def test_malformed_diff_git_headers(self) -> None:
        self.assert_error('diff --git "a/f" "b/f"\n', "line 1: quoted paths are not supported")
        self.assert_error("diff --git f f\n", "line 1: 'diff --git' header must start with 'a/'")
        self.assert_error(
            "diff --git a/f\n", "line 1: cannot split 'diff --git' header into two paths"
        )
        self.assert_error(
            "diff --git a/x b/y b/z\n", "line 1: cannot split 'diff --git' header into two paths"
        )

    def test_unsafe_paths(self) -> None:
        unsafe = "line 1: path must be a non-empty relative path without '.' or '..' parts"
        self.assert_error("diff --git a/../etc b/../etc\n", unsafe)
        self.assert_error("diff --git a//abs b//abs\n", unsafe)
        self.assert_error("diff --git a/ b/\n", unsafe)
        self.assert_error(
            section("diff --git a/f b/f", "rename from ./f"),
            unsafe.replace("line 1", "line 2"),
        )

    def test_bad_file_headers(self) -> None:
        self.assert_error(
            section("diff --git a/f b/f", "--- f"), "line 2: file header path must start with 'a/'"
        )
        self.assert_error(
            section("diff --git a/f b/f", "+++ b/f"),
            "line 2: '+++' header without preceding '---'",
        )
        self.assert_error(
            section("diff --git a/f b/f", "--- a/f"), "line 1: '---' header without matching '+++'"
        )
        self.assert_error(
            section("diff --git a/f b/f", "--- a/g", "+++ b/f"),
            "line 1: file headers disagree with 'diff --git' paths",
        )
        self.assert_error(
            section("diff --git a/f b/f", "--- a/f", "--- a/f"), "line 3: duplicate header line"
        )

    def test_malformed_hunks(self) -> None:
        head = ("diff --git a/f b/f", "--- a/f", "+++ b/f")
        self.assert_error(
            section("diff --git a/f b/f", "@@ -1 +1 @@"),
            "line 2: hunk appears before '---'/'+++' headers",
        )
        self.assert_error(section(*head, "@@ -1 +1"), "line 4: unrecognised header line")
        self.assert_error(section(*head, "@@ -0,0 +0,0 @@"), "line 4: hunk declares no lines")
        self.assert_error(
            section(*head, "@@ -1,2 +1,2 @@", " a", "garbage"),
            "line 6: hunk ended before its declared line counts",
        )
        self.assert_error(
            section(*head, "@@ -1,2 +1,2 @@", " a", ""),
            "line 6: hunk ended before its declared line counts",
        )
        self.assert_error(
            section(*head, "@@ -1 +1,2 @@", "-a", "-b"),
            "line 6: hunk body exceeds its declared line counts",
        )
        self.assert_error(
            section(*head, "@@ -1 +1 @@", "-a", "+b", "+c"), "line 7: unexpected line after hunk"
        )
        self.assert_error(
            section(*head, "@@ -1,3 +1,3 @@", " a"), "line 5: patch ends inside a hunk"
        )

    def test_inconsistent_metadata(self) -> None:
        self.assert_error(
            section("diff --git a/a b/b", "rename from a"), "line 1: incomplete rename metadata"
        )
        self.assert_error(
            section("diff --git a/a b/b", "copy to b"), "line 1: incomplete copy metadata"
        )
        self.assert_error(
            section("diff --git a/a b/b", "rename from a", "rename to c"),
            "line 1: rename/copy metadata disagrees with 'diff --git' paths",
        )
        self.assert_error(
            section(
                "diff --git a/a b/b", "rename from a", "rename to b", "copy from a", "copy to b"
            ),
            "line 1: file cannot be both renamed and copied",
        )
        self.assert_error(
            section("diff --git a/a b/b"), "line 1: paths differ without rename or copy metadata"
        )
        self.assert_error(
            section("diff --git a/a b/a", "similarity index 50%"),
            "line 1: similarity index without rename or copy metadata",
        )

    def test_similarity_bounds(self) -> None:
        message = "line 2: similarity index must be a percentage from 0 to 100"
        self.assert_error(section("diff --git a/a b/b", "similarity index 101%"), message)
        self.assert_error(section("diff --git a/a b/b", "similarity index -1%"), message)
        self.assert_error(section("diff --git a/a b/b", "similarity index 50"), message)
        self.assert_error(
            section("diff --git a/a b/b", "similarity index 0%", "similarity index 0%"),
            "line 3: duplicate header line",
        )

    def test_added_deleted_conflicts(self) -> None:
        self.assert_error(
            section("diff --git a/f b/f", "new file mode 100644", "deleted file mode 100644"),
            "line 1: file cannot be both added and deleted",
        )
        self.assert_error(
            section("diff --git a/f b/f", "new file mode 100644", "--- a/f", "+++ b/f"),
            "line 1: file headers disagree with new/deleted file mode",
        )
        self.assert_error(
            section("diff --git a/a b/b", "--- /dev/null", "+++ b/b"),
            "line 1: added or deleted file cannot change its path",
        )

    def test_binary_patch_data_and_duplicates(self) -> None:
        self.assert_error(
            section("diff --git a/f b/f", "GIT binary patch"),
            "line 2: binary patch data is not supported",
        )
        self.assert_error(MODIFIED + MODIFIED, "line 14: duplicate entry for the same file")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PatchStatError, ValueError))


class TestAllowlist(unittest.TestCase):
    def test_is_path_allowed_globs_and_prefixes(self) -> None:
        self.assertTrue(is_path_allowed("src/app.py", ["src/"]))
        self.assertTrue(is_path_allowed("src/pkg/mod.py", ["src/*.py"]))
        self.assertTrue(is_path_allowed("README.md", ("docs/", "README.md")))
        self.assertFalse(is_path_allowed("srcx/app.py", ["src/"]))
        self.assertFalse(is_path_allowed("Src/app.py", ["src/*"]))
        self.assertFalse(is_path_allowed("a.py", []))

    def test_is_path_allowed_validation(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed(1, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(PatchStatError):
            is_path_allowed("../x", ["*"])
        with self.assertRaises(PatchStatError):
            is_path_allowed("", ["*"])

    def test_allowlist_validation(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("a", "src/")
        with self.assertRaises(TypeError):
            is_path_allowed("a", [None])  # type: ignore[list-item]
        for bad in ("", "  ", "/abs/*"):
            with self.assertRaises(PatchStatError):
                is_path_allowed("a", [bad])

    def test_check_allowlist_checks_both_rename_sides(self) -> None:
        files = parse_patch(MODIFIED + RENAMED + ADDED + DELETED)
        self.assertEqual(
            check_allowlist(files, ["lib/b.py", "src/"]), ("docs/new.md", "lib/a.py", "old.txt")
        )
        self.assertEqual(check_allowlist(files, ["*"]), ())
        self.assertEqual(check_allowlist((), []), ())

    def test_check_allowlist_rejects_non_filestat(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["src/app.py"], ["*"])  # type: ignore[list-item]


class TestComputePatchStat(unittest.TestCase):
    def test_totals_and_renames(self) -> None:
        result = compute_patch_stat(MODIFIED + RENAMED + ADDED + DELETED)
        self.assertEqual((result.total_additions, result.total_deletions), (6, 5))
        self.assertEqual([item.path for item in result.renames], ["lib/b.py"])
        self.assertEqual(result.disallowed_paths, ())
        self.assertTrue(result.allowed)

    def test_with_allowlist(self) -> None:
        result = compute_patch_stat(MODIFIED + ADDED, allowlist=["src/"])
        self.assertEqual(result.disallowed_paths, ("docs/new.md",))
        self.assertFalse(result.allowed)

    def test_empty_patch(self) -> None:
        result = compute_patch_stat("", allowlist=[])
        self.assertEqual(result, PatchStat((), ()))
        self.assertEqual((result.total_additions, result.total_deletions), (0, 0))
        self.assertTrue(result.allowed)


if __name__ == "__main__":
    unittest.main()
