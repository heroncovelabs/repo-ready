import unittest

from repo_ready.d28c_git_patch_stat_164 import (
    ADDED,
    COPIED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileStat,
    PatchStat,
    PatchStatError,
    check_allowlist,
    parse_patch_stat,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@ def main():
 import os
-import sys
+import json
+import re

 print(os)
@@ -10 +11 @@
-old
+new
"""

ADD = """\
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

DELETE = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
index 4444444..0000000
--- a/old.txt
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAME = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 3
"""

PURE_RENAME = """\
diff --git a/one.txt b/two.txt
similarity index 100%
rename from one.txt
rename to two.txt
"""

COPY = """\
diff --git a/base.cfg b/copy.cfg
similarity index 100%
copy from base.cfg
copy to copy.cfg
"""

BINARY = """\
diff --git a/img/logo.png b/img/logo.png
index 7777777..8888888 100644
Binary files a/img/logo.png and b/img/logo.png differ
"""

GIT_BINARY = """\
diff --git a/blob.bin b/blob.bin
index 7777777..8888888 100644
GIT binary patch
literal 4
LcmZQzWMT#Y01f~L

literal 0
HcmV?d00001

"""

MODE_ONLY = """\
diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""


class TestParseHappyPaths(unittest.TestCase):
    def test_modified_file_counts_all_hunks(self) -> None:
        stat = parse_patch_stat(MODIFY)
        self.assertEqual(
            stat.files,
            (FileStat("src/app.py", "src/app.py", MODIFIED, additions=3, deletions=2),),
        )
        self.assertEqual(stat.files[0].changes, 5)
        self.assertFalse(stat.files[0].renamed)

    def test_added_file(self) -> None:
        (item,) = parse_patch_stat(ADD).files
        self.assertEqual(item, FileStat("docs/new.md", "", ADDED, 2, 0))

    def test_deleted_file(self) -> None:
        (item,) = parse_patch_stat(DELETE).files
        self.assertEqual(item, FileStat("old.txt", "old.txt", DELETED, 0, 3))

    def test_rename_with_edits(self) -> None:
        stat = parse_patch_stat(RENAME)
        self.assertEqual(stat.files, (FileStat("lib/b.py", "lib/a.py", RENAMED, 1, 1),))
        self.assertTrue(stat.files[0].renamed)
        self.assertEqual(stat.renames, (("lib/a.py", "lib/b.py"),))

    def test_pure_rename_has_no_line_changes(self) -> None:
        (item,) = parse_patch_stat(PURE_RENAME).files
        self.assertEqual(item, FileStat("two.txt", "one.txt", RENAMED, 0, 0))

    def test_copy_is_not_a_rename(self) -> None:
        stat = parse_patch_stat(COPY)
        self.assertEqual(stat.files, (FileStat("copy.cfg", "base.cfg", COPIED, 0, 0),))
        self.assertEqual(stat.renames, ())

    def test_binary_entries(self) -> None:
        for text, path in ((BINARY, "img/logo.png"), (GIT_BINARY, "blob.bin")):
            with self.subTest(path=path):
                (item,) = parse_patch_stat(text).files
                self.assertEqual(item, FileStat(path, path, MODIFIED, 0, 0, binary=True))

    def test_mode_change_only(self) -> None:
        (item,) = parse_patch_stat(MODE_ONLY).files
        self.assertEqual(item, FileStat("run.sh", "run.sh", MODIFIED, 0, 0))

    def test_multi_file_totals_and_sorted_output(self) -> None:
        stat = parse_patch_stat(RENAME + DELETE + MODIFY + ADD)
        self.assertEqual(
            [item.path for item in stat.files],
            ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"],
        )
        self.assertEqual(stat.additions, 6)
        self.assertEqual(stat.deletions, 6)

    def test_output_is_independent_of_entry_order(self) -> None:
        self.assertEqual(
            parse_patch_stat(MODIFY + ADD + BINARY),
            parse_patch_stat(BINARY + ADD + MODIFY),
        )

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(
            parse_patch_stat(MODIFY.replace("\n", "\r\n")),
            parse_patch_stat(MODIFY),
        )

    def test_missing_trailing_newline(self) -> None:
        self.assertEqual(parse_patch_stat(DELETE.rstrip("\n")), parse_patch_stat(DELETE))

    def test_path_with_spaces(self) -> None:
        text = (
            "diff --git a/my dir/b c.txt b/my dir/b c.txt\n"
            "--- a/my dir/b c.txt\t\n"
            "+++ b/my dir/b c.txt\t\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (item,) = parse_patch_stat(text).files
        self.assertEqual(item, FileStat("my dir/b c.txt", "my dir/b c.txt", MODIFIED, 1, 1))

    def test_lines_that_look_like_headers_inside_hunk(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\n"
            "--- a/n.txt\n"
            "+++ b/n.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/fake\n"
            "+++ b/fake\n"
            " ctx\n"
        )
        (item,) = parse_patch_stat(text).files
        self.assertEqual((item.additions, item.deletions), (1, 1))


class TestParseEdgeCases(unittest.TestCase):
    def test_empty_and_whitespace_input(self) -> None:
        for text in ("", "\n", "  \n\t\n"):
            with self.subTest(text=text):
                stat = parse_patch_stat(text)
                self.assertEqual(stat, PatchStat(files=()))
                self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_hunk_with_zero_old_count(self) -> None:
        text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -3,0 +4 @@\n+inserted\n"
        (item,) = parse_patch_stat(text).files
        self.assertEqual((item.additions, item.deletions), (1, 0))

    def test_blank_line_counts_as_context(self) -> None:
        text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n\n-x\n+y\n"
        (item,) = parse_patch_stat(text).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_header_paths_differ_without_rename_lines(self) -> None:
        text = "diff --git a/x.txt b/y.txt\n"
        (item,) = parse_patch_stat(text).files
        self.assertEqual(item, FileStat("y.txt", "x.txt", RENAMED, 0, 0))


class TestParseErrors(unittest.TestCase):
    def assert_malformed(self, text: str, fragment: str) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat(text)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (None, b"diff --git a/f b/f\n", 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_patch_stat(value)  # type: ignore[arg-type]

    def test_text_before_first_header(self) -> None:
        self.assert_malformed("From: someone\n" + MODIFY, "line 1: expected a 'diff --git'")

    def test_malformed_diff_git_headers(self) -> None:
        for header in ("diff --git x y", "diff --git a/only", 'diff --git "a/q" "b/q"'):
            with self.subTest(header=header):
                with self.assertRaises(PatchStatError):
                    parse_patch_stat(header + "\n")

    def test_unknown_header_line(self) -> None:
        self.assert_malformed("diff --git a/f b/f\nweird header\n", "line 2: unexpected header")

    def test_bad_side_prefix(self) -> None:
        self.assert_malformed("diff --git a/f b/f\n--- f\n", "line 2: expected 'a/'")

    def test_malformed_hunk_header(self) -> None:
        self.assert_malformed("diff --git a/f b/f\n@@ -x +1 @@\n+a\n", "malformed hunk header")

    def test_empty_hunk(self) -> None:
        self.assert_malformed("diff --git a/f b/f\n@@ -1,0 +1,0 @@\n", "hunk has no lines")

    def test_truncated_hunk(self) -> None:
        self.assert_malformed("diff --git a/f b/f\n@@ -1,2 +1,2 @@\n-a\n", "truncated hunk")

    def test_hunk_exceeding_counts(self) -> None:
        self.assert_malformed(
            "diff --git a/f b/f\n@@ -1 +1,2 @@\n-a\n-b\n", "exceeds its header counts"
        )

    def test_unexpected_marker_in_hunk(self) -> None:
        self.assert_malformed(
            "diff --git a/f b/f\n@@ -1 +1 @@\n*a\n", "line 3: unexpected line in hunk"
        )

    def test_garbage_after_hunk(self) -> None:
        self.assert_malformed(
            "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n+extra\n", "line 5: unexpected line after"
        )

    def test_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "/abs/path", "a/../../x", "nul\0byte"):
            with self.subTest(path=path):
                self.assert_malformed(f"diff --git a/{path} b/{path}\n", "unsafe path")

    def test_empty_path(self) -> None:
        self.assert_malformed("diff --git a/ b/\n", "empty path")

    def test_duplicate_entries(self) -> None:
        self.assert_malformed(MODIFY + MODIFY, "duplicate entry for 'src/app.py'")


class TestCheckAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFY + ADD + RENAME + DELETE)

    def test_all_paths_allowed(self) -> None:
        allowed = ["src/app.py", "docs/", "lib/", "old.txt"]
        self.assertEqual(check_allowlist(self.stat, allowed), ())

    def test_reports_sorted_offending_paths(self) -> None:
        self.assertEqual(
            check_allowlist(self.stat, ["src/"]),
            ("docs/new.md", "lib/a.py", "lib/b.py", "old.txt"),
        )

    def test_both_sides_of_rename_are_checked(self) -> None:
        self.assertEqual(
            check_allowlist(parse_patch_stat(RENAME), ["lib/b.py"]),
            ("lib/a.py",),
        )

    def test_exact_entry_is_not_a_prefix(self) -> None:
        self.assertEqual(
            check_allowlist(parse_patch_stat(MODIFY), ["src/app"]),
            ("src/app.py",),
        )
        self.assertEqual(
            check_allowlist(parse_patch_stat(MODIFY), ["src"]),
            ("src/app.py",),
        )

    def test_empty_allowlist_and_empty_patch(self) -> None:
        self.assertEqual(check_allowlist(parse_patch_stat(""), []), ())
        self.assertEqual(
            check_allowlist(parse_patch_stat(ADD), ()),
            ("docs/new.md",),
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFY, ["src/"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, "src/")
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, {"src/"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, [None])  # type: ignore[list-item]

    def test_invalid_allowlist_entries(self) -> None:
        for entry in ("", "/", "/abs", "../up/", "a/../b"):
            with self.subTest(entry=entry):
                with self.assertRaises(PatchStatError):
                    check_allowlist(self.stat, [entry])


if __name__ == "__main__":
    unittest.main()
