import unittest

from repo_ready.d28c_git_patch_stat_124 import (
    FileStat,
    PatchStat,
    PatchStatError,
    find_disallowed_paths,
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
+import sys  # noqa
+import json
 print(os)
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

PURE_RENAME = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 100%
rename from lib/a.py
rename to lib/b.py
"""

RENAME_WITH_EDIT = """\
diff --git a/pkg/util.py b/pkg/helpers.py
similarity index 80%
rename from pkg/util.py
rename to pkg/helpers.py
index 5555555..6666666 100644
--- a/pkg/util.py
+++ b/pkg/helpers.py
@@ -2 +2 @@
-x = 1
+x = 2
"""


def stat_of(text: str) -> FileStat:
    (item,) = parse_patch_stat(text).files
    return item


class TestParsePatchStat(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        self.assertEqual(
            stat_of(MODIFY),
            FileStat(path="src/app.py", status="modified", additions=2, deletions=1),
        )

    def test_added_and_deleted_files(self) -> None:
        self.assertEqual(stat_of(ADD), FileStat(path="docs/new.md", status="added", additions=2))
        self.assertEqual(stat_of(DELETE), FileStat(path="old.txt", status="deleted", deletions=3))

    def test_pure_rename_has_no_line_changes(self) -> None:
        item = stat_of(PURE_RENAME)
        self.assertEqual(item, FileStat(path="lib/b.py", status="renamed", old_path="lib/a.py"))
        self.assertTrue(item.is_rename)
        self.assertEqual(item.touched_paths, ("lib/a.py", "lib/b.py"))

    def test_rename_with_edit_and_default_hunk_counts(self) -> None:
        item = stat_of(RENAME_WITH_EDIT)
        self.assertEqual((item.path, item.old_path), ("pkg/helpers.py", "pkg/util.py"))
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_rename_detected_from_headers_without_metadata(self) -> None:
        diff = "diff --git a/x.py b/y.py\n--- a/x.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(stat_of(diff).status, "renamed")

    def test_copy(self) -> None:
        diff = (
            "diff --git a/a.py b/c.py\nsimilarity index 100%\n"
            "copy from a.py\ncopy to c.py\n"
        )
        item = stat_of(diff)
        self.assertEqual((item.status, item.path, item.old_path), ("copied", "c.py", "a.py"))
        self.assertFalse(item.is_rename)

    def test_multi_file_output_is_sorted_with_totals(self) -> None:
        stat = parse_patch_stat(MODIFY + DELETE + ADD + PURE_RENAME)
        self.assertEqual(
            [item.path for item in stat.files],
            ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"],
        )
        self.assertEqual((stat.additions, stat.deletions), (4, 4))
        self.assertEqual([item.path for item in stat.renames], ["lib/b.py"])
        self.assertEqual(stat, parse_patch_stat(PURE_RENAME + ADD + DELETE + MODIFY))

    def test_empty_input(self) -> None:
        stat = parse_patch_stat("")
        self.assertEqual(stat, PatchStat())
        self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_binary_and_mode_only_changes(self) -> None:
        binary = (
            "diff --git a/img.png b/img.png\nindex 1..2 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        mode = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(stat_of(binary), FileStat(path="img.png", status="modified", binary=True))
        self.assertEqual(stat_of(mode), FileStat(path="run.sh", status="modified"))

    def test_paths_with_spaces(self) -> None:
        diff = (
            "diff --git a/my file.txt b/my file.txt\n"
            "--- a/my file.txt\n+++ b/my file.txt\n@@ -1 +1,2 @@\n a\n+b\n"
        )
        self.assertEqual(stat_of(diff).path, "my file.txt")

    def test_no_newline_marker_and_crlf(self) -> None:
        diff = (
            "diff --git a/a b/a\r\n--- a/a\r\n+++ b/a\r\n@@ -1 +1 @@\r\n"
            "-x\r\n\\ No newline at end of file\r\n+y\r\n\\ No newline at end of file\r\n"
        )
        self.assertEqual((stat_of(diff).additions, stat_of(diff).deletions), (1, 1))

    def test_multiple_hunks_and_content_resembling_headers(self) -> None:
        diff = (
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n"
            "@@ -1,2 +1,2 @@\n--- not a header\n++++ not a header\n ctx\n"
            "@@ -10 +10,0 @@\n-gone\n"
        )
        self.assertEqual((stat_of(diff).additions, stat_of(diff).deletions), (1, 2))

    def test_timestamp_suffix_in_file_headers(self) -> None:
        diff = "diff --git a/a b/a\n--- a/a\t2024-01-01\n+++ b/a\t2024-01-02\n@@ -1 +1 @@\n-x\n+y\n"
        self.assertEqual(stat_of(diff).path, "a")


class TestParsePatchStatErrors(unittest.TestCase):
    def assert_rejected(self, diff: str, message: str) -> None:
        with self.assertRaisesRegex(PatchStatError, message):
            parse_patch_stat(diff)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch_stat(value)

    def test_rejects_preamble(self) -> None:
        self.assert_rejected("From abc\n" + MODIFY, "line 1: expected 'diff --git'")

    def test_rejects_malformed_headers(self) -> None:
        cases = {
            "diff --git x y\n": "malformed 'diff --git'",
            'diff --git "a/q" "b/q"\n': "quoted paths",
            "diff --git a/a b/a\n--- a/a\n+++ c/a\n": "expected path starting with 'b/'",
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @\n": "malformed hunk header",
            "diff --git a/a b/a\n@@ -1 +1 @@\n-x\n+y\n": "hunk before",
            "diff --git a/a b/a\nsomething odd\n": "line 2: unrecognised diff line",
            "diff --git a/a b/a\n+++ b/a\n": "unrecognised diff line",
        }
        for diff, message in cases.items():
            with self.subTest(diff=diff):
                self.assert_rejected(diff, message)

    def test_rejects_unsafe_paths(self) -> None:
        for path in ("../etc/passwd", "a//b", "./a", "a/../b"):
            with self.subTest(path=path):
                self.assert_rejected(f"diff --git a/{path} b/{path}\n", "unsafe or empty path")
        self.assert_rejected("diff --git a/x b/x\nrename from /abs\nrename to x\n", "unsafe")

    def test_rejects_hunk_count_mismatches(self) -> None:
        head = "diff --git a/a b/a\n--- a/a\n+++ b/a\n"
        self.assert_rejected(head + "@@ -1 +1 @@\n-x\n-y\n", "more lines than its header")
        self.assert_rejected(head + "@@ -1,2 +1,2 @@\n x\n", "ends inside a hunk")
        self.assert_rejected(head + "@@ -1 +1 @@\n-x\n+y\n+z\n", "line 7: unexpected line after hunk")
        self.assert_rejected(head + "@@ -1 +1 @@\n-x\nbogus\n", "invalid hunk line")
        self.assert_rejected(head + "@@ -1 +1 @@\n-x\n\n", "invalid hunk line")

    def test_rejects_boundary_hunk_ranges(self) -> None:
        head = "diff --git a/a b/a\n--- a/a\n+++ b/a\n"
        self.assert_rejected(head + "@@ -0,0 +0,0 @@\n", "empty hunk")
        self.assert_rejected(head + "@@ -0,1 +1 @@\n-x\n+y\n", "starts at line 0")

    def test_rejects_inconsistent_metadata(self) -> None:
        cases = {
            "diff --git a/a b/b\nrename from a\n": "incomplete rename",
            "diff --git a/a b/b\ncopy to b\n": "incomplete copy",
            "diff --git a/a b/b\nrename from a\nrename to c\n": "disagree",
            "diff --git a/a b/a\n--- /dev/null\n+++ /dev/null\n": "both added and deleted",
            "diff --git a/a b/b\nnew file mode 100644\nrename from a\nrename to b\n": "cannot add",
            "diff --git a/a b/a\nBinary files a/a and b/a differ\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y\n": "binary",
        }
        for diff, message in cases.items():
            with self.subTest(diff=diff):
                self.assert_rejected(diff, message)

    def test_rejects_duplicate_files(self) -> None:
        self.assert_rejected(MODIFY + MODIFY, "appears more than once")


class TestFindDisallowedPaths(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFY + ADD + DELETE + RENAME_WITH_EDIT)

    def test_all_allowed(self) -> None:
        allowlist = ["src/", "docs/*.md", "old.txt", "pkg/"]
        self.assertEqual(find_disallowed_paths(self.stat, allowlist), ())

    def test_violations_are_sorted_and_include_rename_sources(self) -> None:
        self.assertEqual(
            find_disallowed_paths(self.stat, ["src/", "pkg/helpers.py"]),
            ("docs/new.md", "old.txt", "pkg/util.py"),
        )

    def test_empty_allowlist_and_empty_patch(self) -> None:
        self.assertEqual(
            find_disallowed_paths(self.stat, []),
            ("docs/new.md", "old.txt", "pkg/helpers.py", "pkg/util.py", "src/app.py"),
        )
        self.assertEqual(find_disallowed_paths(PatchStat(), []), ())

    def test_directory_prefix_does_not_match_sibling_names(self) -> None:
        stat = parse_patch_stat("diff --git a/srcx/a b/srcx/a\nold mode 100644\nnew mode 100755\n")
        self.assertEqual(find_disallowed_paths(stat, ["src/"]), ("srcx/a",))
        self.assertEqual(find_disallowed_paths(stat, ["src*"]), ())

    def test_pattern_matching_is_case_sensitive(self) -> None:
        self.assertIn("src/app.py", find_disallowed_paths(self.stat, ["SRC/"]))

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            find_disallowed_paths({"files": ()}, [])
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, "src/")
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, [3])
        for pattern in ("", "  ", " src/", "/src", "../x", "a//b", "/"):
            with self.subTest(pattern=pattern), self.assertRaises(PatchStatError):
                find_disallowed_paths(self.stat, [pattern])


if __name__ == "__main__":
    unittest.main()
