import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_234 import (
    FileStat,
    PatchStat,
    PatchStatError,
    disallowed_paths,
    parse_patch,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@
 import os
-import sys
+import sys  # noqa
+import re
 import json
 def main():
@@ -10 +11 @@ def main():
-    return 0
+    return 1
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
@@ -1,3 +0,0 @@
-one
-two
-three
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
 keep
-old
+new
"""

PURE_RENAME = """\
diff --git a/x.txt b/y.txt
similarity index 100%
rename from x.txt
rename to y.txt
"""


class TestParsePatch(unittest.TestCase):
    def test_modified_file_counts_all_hunks(self) -> None:
        stat = parse_patch(MODIFY)
        self.assertEqual(stat.files, (FileStat("src/app.py", "modified", 3, 2),))
        self.assertFalse(stat.files[0].is_rename)

    def test_added_file_with_no_newline_marker(self) -> None:
        self.assertEqual(parse_patch(ADD).files, (FileStat("docs/new.md", "added", 2, 0),))

    def test_deleted_file_uses_old_path(self) -> None:
        self.assertEqual(parse_patch(DELETE).files, (FileStat("old.txt", "deleted", 0, 3),))

    def test_rename_with_edits(self) -> None:
        (stat,) = parse_patch(RENAME).files
        self.assertEqual(stat, FileStat("lib/b.py", "renamed", 1, 1, old_path="lib/a.py"))
        self.assertTrue(stat.is_rename)

    def test_pure_rename_has_no_line_changes(self) -> None:
        self.assertEqual(
            parse_patch(PURE_RENAME).files,
            (FileStat("y.txt", "renamed", 0, 0, old_path="x.txt"),),
        )

    def test_binary_file(self) -> None:
        patch = (
            "diff --git a/img.png b/img.png\n"
            "index 7777777..8888888 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        self.assertEqual(
            parse_patch(patch).files, (FileStat("img.png", "modified", 0, 0, binary=True),)
        )

    def test_mode_change_only(self) -> None:
        patch = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch(patch).files, (FileStat("run.sh", "modified", 0, 0),))

    def test_path_with_spaces_and_b_segment(self) -> None:
        patch = "diff --git a/x b/y b/x b/y\nnew file mode 100644\n"
        self.assertEqual(parse_patch(patch).files, (FileStat("x b/y", "added", 0, 0),))

    def test_marker_paths_strip_timestamps(self) -> None:
        patch = (
            "diff --git a/f b/f\n"
            "--- a/f\t2024-01-01 00:00:00\n"
            "+++ b/f\t2024-01-02 00:00:00\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(parse_patch(patch).files, (FileStat("f", "modified", 1, 1),))

    def test_content_lines_resembling_headers_are_counted(self) -> None:
        patch = (
            "diff --git a/f b/f\n"
            "--- a/f\n+++ b/f\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/f\n"
            "-diff --git a/z b/z\n"
            "+++ b/f\n"
            "+@@ -1 +1 @@\n"
        )
        self.assertEqual(parse_patch(patch).files, (FileStat("f", "modified", 2, 2),))

    def test_multiple_files_sorted_by_path(self) -> None:
        stat = parse_patch(RENAME + MODIFY + DELETE + ADD)
        self.assertEqual(
            [f.path for f in stat.files], ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"]
        )
        self.assertEqual((stat.additions, stat.deletions), (6, 6))
        self.assertEqual([f.path for f in stat.renames], ["lib/b.py"])

    def test_output_is_deterministic_regardless_of_input_order(self) -> None:
        self.assertEqual(parse_patch(ADD + DELETE), parse_patch(DELETE + ADD))

    def test_preamble_before_first_diff_is_ignored(self) -> None:
        patch = "From abc Mon Sep 17 00:00:00 2001\nSubject: [PATCH] fix\n---\n" + DELETE
        self.assertEqual(parse_patch(patch), parse_patch(DELETE))

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_patch(MODIFY.replace("\n", "\r\n")), parse_patch(MODIFY))

    def test_empty_and_preamble_only_inputs(self) -> None:
        for text in ("", "\n", "just a message\n"):
            with self.subTest(text=text):
                stat = parse_patch(text)
                self.assertEqual(stat, PatchStat(()))
                self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_zero_length_hunk_sides(self) -> None:
        patch = "diff --git a/f b/f\n@@ -3,0 +4,1 @@\n+x\n@@ -7,1 +7,0 @@\n-y\n"
        self.assertEqual(parse_patch(patch).files, (FileStat("f", "modified", 1, 1),))

    def test_results_are_frozen(self) -> None:
        stat = parse_patch(MODIFY)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.files[0].additions = 9  # type: ignore[misc]


class TestParsePatchErrors(unittest.TestCase):
    def assert_error(self, text: str, message: str) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch(text)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for value in (None, b"diff", ["diff"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch(value)  # type: ignore[arg-type]

    def test_hunk_before_diff_header(self) -> None:
        self.assert_error("@@ -1 +1 @@\n-a\n+b\n", "line 1: hunk before any diff header")

    def test_malformed_hunk_header(self) -> None:
        self.assert_error("diff --git a/f b/f\n@@ -x +1 @@\n", "line 2: malformed hunk header")

    def test_truncated_hunk(self) -> None:
        self.assert_error("diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\n", "hunk is truncated")

    def test_hunk_followed_by_foreign_line(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\ngarbage\n b\n"
        self.assert_error(patch, "line 4: unexpected line in hunk")

    def test_empty_line_inside_hunk_is_rejected(self) -> None:
        self.assert_error("diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\n\n", "unexpected line in hunk")

    def test_hunk_exceeding_declared_counts(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,1 +1,2 @@\n-a\n-b\n"
        self.assert_error(patch, "hunk exceeds its declared line counts")

    def test_extra_lines_after_hunk(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        self.assert_error(patch, "line 5: unexpected line in file header")

    def test_malformed_diff_header(self) -> None:
        for header in ("diff --git f g", "diff --git a/f", "diff --git a/ b/"):
            with self.subTest(header=header):
                self.assert_error(header + "\n", "line 1:")

    def test_bad_marker_prefix(self) -> None:
        self.assert_error("diff --git a/f b/f\n--- f\n", "path must start with 'a/'")
        self.assert_error("diff --git a/f b/f\n+++ a/f\n", "path must start with 'b/'")

    def test_incomplete_rename(self) -> None:
        self.assert_error("diff --git a/a b/b\nrename from a\n", "incomplete rename header")

    def test_empty_rename_path(self) -> None:
        self.assert_error("diff --git a/a b/b\nrename from \nrename to b\n", "empty path")

    def test_added_and_deleted(self) -> None:
        patch = "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n"
        self.assert_error(patch, "file is both added and deleted")

    def test_duplicate_file(self) -> None:
        self.assert_error(DELETE + DELETE, "duplicate entry for 'old.txt'")


class TestDisallowedPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFY + RENAME + ADD)

    def test_all_allowed(self) -> None:
        self.assertEqual(disallowed_paths(self.stat, ["src/*", "lib/*", "docs/*.md"]), ())

    def test_reports_sorted_disallowed_paths(self) -> None:
        self.assertEqual(
            disallowed_paths(self.stat, ("lib/b.py",)), ("docs/new.md", "lib/a.py", "src/app.py")
        )

    def test_rename_requires_both_sides(self) -> None:
        allowlist = ["src/*", "docs/*", "lib/b.py"]
        self.assertEqual(disallowed_paths(self.stat, allowlist), ("lib/a.py",))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertIn("src/app.py", disallowed_paths(self.stat, ["SRC/*"]))

    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertEqual(len(disallowed_paths(self.stat, [])), 4)

    def test_empty_patch_has_nothing_disallowed(self) -> None:
        self.assertEqual(disallowed_paths(parse_patch(""), []), ())

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(MODIFY, ["*"])  # type: ignore[arg-type]
        for allowlist in ("src/*", None, {"src/*"}):
            with self.subTest(allowlist=allowlist), self.assertRaises(TypeError):
                disallowed_paths(self.stat, allowlist)  # type: ignore[arg-type]
        for allowlist in ([""], ["src/*", 3]):
            with self.subTest(allowlist=allowlist), self.assertRaises(PatchStatError):
                disallowed_paths(self.stat, allowlist)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
