import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_054 import (
    FileStat,
    PatchStat,
    PatchStatError,
    find_disallowed_paths,
    is_path_allowed,
    parse_patch_stat,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import json
+import re

"""

ADD = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+text
\\ No newline at end of file
"""

DELETE = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
index 4444444..0000000
--- a/old.txt
+++ /dev/null
@@ -1 +0,0 @@
-gone
"""

RENAME = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -2,2 +2,2 @@
-x = 1
+x = 2
 y = 3
"""

PURE_RENAME = """\
diff --git a/x/one.txt b/y/one.txt
similarity index 100%
rename from x/one.txt
rename to y/one.txt
"""


class TestParseHappyPaths(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        stat = parse_patch_stat(MODIFY)
        self.assertEqual(stat.files, (FileStat("src/app.py", 2, 1, "modified"),))
        self.assertEqual(stat.files[0].changes, 3)

    def test_added_file_with_no_newline_marker(self) -> None:
        (item,) = parse_patch_stat(ADD).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions),
                         ("docs/new.md", "added", 2, 0))

    def test_deleted_file_reports_old_path(self) -> None:
        (item,) = parse_patch_stat(DELETE).files
        self.assertEqual((item.path, item.status, item.deletions), ("old.txt", "deleted", 1))
        self.assertIsNone(item.old_path)

    def test_rename_with_edits(self) -> None:
        (item,) = parse_patch_stat(RENAME).files
        self.assertEqual(item, FileStat("lib/b.py", 1, 1, "renamed", old_path="lib/a.py"))
        self.assertTrue(item.is_rename)

    def test_pure_rename_without_hunks(self) -> None:
        stat = parse_patch_stat(PURE_RENAME)
        self.assertEqual(stat.renames, (FileStat("y/one.txt", 0, 0, "renamed", "x/one.txt"),))

    def test_copy_detection(self) -> None:
        text = (
            "diff --git a/a.cfg b/b.cfg\n"
            "similarity index 100%\n"
            "copy from a.cfg\n"
            "copy to b.cfg\n"
        )
        (item,) = parse_patch_stat(text).files
        self.assertEqual((item.status, item.old_path, item.is_rename), ("copied", "a.cfg", False))

    def test_empty_new_file_without_hunks(self) -> None:
        text = "diff --git a/empty b/empty\nnew file mode 100644\nindex 0000000..e69de29\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("empty", 0, 0, "added"),))

    def test_mode_only_change(self) -> None:
        text = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("run.sh", 0, 0, "modified"),))

    def test_binary_files(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "index 7777777..8888888 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
            "diff --git a/blob.bin b/blob.bin\n"
            "index 9999999..aaaaaaa 100644\n"
            "GIT binary patch\n"
            "literal 4\n"
            "LcmZQzWMT#Y01f~L\n"
            "\n"
            "literal 0\n"
            "HcmV?d00001\n"
        )
        stat = parse_patch_stat(text)
        self.assertEqual([item.path for item in stat.files], ["blob.bin", "img.png"])
        self.assertTrue(all(item.binary for item in stat.files))
        self.assertEqual(stat.total_additions + stat.total_deletions, 0)

    def test_multiple_hunks_and_totals(self) -> None:
        text = (
            "diff --git a/m.txt b/m.txt\n"
            "--- a/m.txt\n"
            "+++ b/m.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-a\n"
            "+A\n"
            " b\n"
            "@@ -10 +10,2 @@\n"
            " j\n"
            "+k\n"
        )
        stat = parse_patch_stat(text + MODIFY)
        self.assertEqual(stat.files[0], FileStat("m.txt", 2, 1, "modified"))
        self.assertEqual((stat.total_additions, stat.total_deletions), (4, 2))

    def test_blank_context_line_and_timestamps(self) -> None:
        text = (
            "diff --git a/t.txt b/t.txt\n"
            "--- a/t.txt\t2024-01-01 00:00:00\n"
            "+++ b/t.txt\t2024-01-02 00:00:00\n"
            "@@ -1,3 +1,3 @@\n"
            "\n"
            "-old\n"
            "+new\n"
            " end\n"
        )
        self.assertEqual(parse_patch_stat(text).files, (FileStat("t.txt", 1, 1, "modified"),))

    def test_content_resembling_headers_is_counted(self) -> None:
        text = (
            "diff --git a/h.txt b/h.txt\n"
            "--- a/h.txt\n"
            "+++ b/h.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/fake\n"
            "+++ b/fake\n"
            " diff --git a/x b/x\n"
        )
        self.assertEqual(parse_patch_stat(text).files, (FileStat("h.txt", 1, 1, "modified"),))

    def test_path_containing_b_separator(self) -> None:
        text = "diff --git a/dir b/x.txt b/dir b/x.txt\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch_stat(text).files[0].path, "dir b/x.txt")

    def test_preamble_is_ignored(self) -> None:
        text = "commit abc123\nAuthor: Someone\n\n    message\n\n" + MODIFY
        self.assertEqual(parse_patch_stat(text), parse_patch_stat(MODIFY))


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        stat = parse_patch_stat("")
        self.assertEqual(stat, PatchStat(()))
        self.assertEqual((stat.total_additions, stat.total_deletions), (0, 0))
        self.assertEqual(stat.touched_paths(), ())

    def test_preamble_only(self) -> None:
        self.assertEqual(parse_patch_stat("just some text\n").files, ())

    def test_zero_count_hunk_side(self) -> None:
        text = "diff --git a/z b/z\n--- a/z\n+++ b/z\n@@ -3,0 +4 @@\n+inserted\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("z", 1, 0, "modified"),))

    def test_output_sorted_regardless_of_input_order(self) -> None:
        forward = parse_patch_stat(MODIFY + ADD + DELETE + RENAME)
        backward = parse_patch_stat(RENAME + DELETE + ADD + MODIFY)
        self.assertEqual(forward, backward)
        self.assertEqual(
            [item.path for item in forward.files],
            ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"],
        )

    def test_touched_paths_include_rename_source(self) -> None:
        stat = parse_patch_stat(RENAME + MODIFY)
        self.assertEqual(stat.touched_paths(), ("lib/a.py", "lib/b.py", "src/app.py"))

    def test_crlf_line_endings(self) -> None:
        text = MODIFY.replace("\n", "\r\n")
        self.assertEqual(parse_patch_stat(text), parse_patch_stat(MODIFY))

    def test_results_are_frozen(self) -> None:
        stat = parse_patch_stat(MODIFY)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.files[0].additions = 9  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.files = ()  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, message: str) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat(text)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for bad in (None, b"diff", ["diff"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_patch_stat(bad)  # type: ignore[arg-type]

    def test_malformed_diff_git_header(self) -> None:
        self.assert_error("diff --git foo bar\n", "line 1: malformed diff --git header")
        self.assert_error("diff --git a/x\n", "malformed diff --git header")

    def test_quoted_paths_rejected(self) -> None:
        self.assert_error('diff --git "a/t\\tx" "b/t\\tx"\n', "quoted paths are not supported")

    def test_unsafe_paths_rejected(self) -> None:
        for path in ("../etc/passwd", "a/../../x", "./x", "dir//x"):
            with self.subTest(path=path):
                self.assert_error(f"diff --git a/{path} b/{path}\n", "unsafe or empty path")
        self.assert_error("diff --git a//abs b//abs\n", "unsafe or empty path")

    def test_unsafe_rename_target(self) -> None:
        text = "diff --git a/a b/b\nrename from a\nrename to ../b\n"
        self.assert_error(text, "line 3: unsafe or empty path")

    def test_hunk_too_short(self) -> None:
        self.assert_error(MODIFY.rstrip("\n").rsplit("\n", 1)[0] + "\n",
                          "unexpected end of input inside hunk")

    def test_hunk_ended_by_next_file(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n-x\n" + MODIFY
        self.assert_error(text, "line 6: hunk ended early")

    def test_hunk_exceeds_counts(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y\n+z\n"
        self.assert_error(text, "line 7: unexpected line after hunk")
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,0 +1 @@\n x\n"
        self.assert_error(text, "line 5: hunk exceeds header line counts")

    def test_invalid_hunk_line(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n?junk\n"
        self.assert_error(text, "line 5: invalid hunk line")

    def test_hunk_before_file_headers(self) -> None:
        text = "diff --git a/a b/a\n@@ -1 +1 @@\n-x\n+y\n"
        self.assert_error(text, "line 2: hunk before ---/+++ headers")

    def test_malformed_hunk_header(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -x +1 @@\n"
        self.assert_error(text, "line 4: unrecognized header line")

    def test_unknown_header_line(self) -> None:
        self.assert_error("diff --git a/a b/a\nweird stuff\n", "line 2: unrecognized header line")

    def test_header_order_and_duplicates(self) -> None:
        self.assert_error("diff --git a/a b/a\n+++ b/a\n", "line 2: unexpected +++ header")
        self.assert_error("diff --git a/a b/a\n--- a/a\n--- a/a\n", "duplicate --- header")
        self.assert_error(
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n+++ b/a\n", "unexpected +++ header"
        )

    def test_header_path_without_prefix(self) -> None:
        self.assert_error("diff --git a/a b/a\n--- a\n", "line 2: expected path prefixed with 'a/'")

    def test_both_sides_dev_null(self) -> None:
        text = "diff --git a/a b/a\n--- /dev/null\n+++ /dev/null\n"
        self.assert_error(text, "line 1: both sides are /dev/null")

    def test_incomplete_rename_or_copy(self) -> None:
        self.assert_error("diff --git a/a b/b\nrename from a\n", "incomplete rename metadata")
        self.assert_error("diff --git a/a b/b\ncopy to b\n", "incomplete copy metadata")

    def test_duplicate_file_entry(self) -> None:
        self.assert_error(MODIFY + MODIFY, "duplicate file entry: src/app.py")

    def test_error_does_not_echo_content(self) -> None:
        secret = "hunter2"
        text = f"diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n?{secret}\n"
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat(text)
        self.assertNotIn(secret, str(ctx.exception))


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFY + ADD + DELETE + RENAME)

    def test_all_allowed(self) -> None:
        allow = ["src/", "docs/*.md", "old.txt", "lib/"]
        self.assertEqual(find_disallowed_paths(self.stat, allow), ())

    def test_disallowed_sorted_and_rename_source_checked(self) -> None:
        self.assertEqual(
            find_disallowed_paths(self.stat, ("src/", "lib/b.py")),
            ("docs/new.md", "lib/a.py", "old.txt"),
        )

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(find_disallowed_paths(self.stat, []), self.stat.touched_paths())

    def test_empty_patch_has_no_violations(self) -> None:
        self.assertEqual(find_disallowed_paths(PatchStat(), []), ())

    def test_accepts_generator(self) -> None:
        allow = (p for p in ["**", "*"])
        self.assertEqual(find_disallowed_paths(self.stat, allow), ())

    def test_is_path_allowed(self) -> None:
        self.assertTrue(is_path_allowed("src/app.py", ["src/"]))
        self.assertFalse(is_path_allowed("srcx/app.py", ["src/"]))
        self.assertFalse(is_path_allowed("src", ["src/"]))
        self.assertTrue(is_path_allowed("a/b.py", ["a/*.py"]))
        self.assertFalse(is_path_allowed("A/b.py", ["a/*.py"]))
        self.assertTrue(is_path_allowed("exact[1].txt", ["exact[1].txt"]))

    def test_invalid_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, "src/")
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, ["src/", 3])  # type: ignore[list-item]
        for bad in ("", "   ", "/abs"):
            with self.subTest(bad=bad), self.assertRaises(PatchStatError):
                find_disallowed_paths(self.stat, [bad])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            find_disallowed_paths(MODIFY, ["src/"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            is_path_allowed(None, ["src/"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
