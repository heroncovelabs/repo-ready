import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_174 import (
    FileStat,
    PatchStat,
    PatchStatError,
    find_disallowed_paths,
    parse_patch_stat,
)

MODIFIED = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import re
+import json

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
@@ -1 +0,0 @@
-gone
"""

RENAMED = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -2,2 +2,2 @@
 keep
-x = 1
+x = 2
"""

PURE_RENAME = """\
diff --git a/x y.txt b/z.txt
similarity index 100%
rename from x y.txt
rename to z.txt
"""

BINARY = """\
diff --git a/img.png b/img.png
index 7777777..8888888 100644
Binary files a/img.png and b/img.png differ
"""

MODE_ONLY = """\
diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""


class TestParseHappyPaths(unittest.TestCase):
    def test_modified_file_counts_all_hunks(self) -> None:
        stat = parse_patch_stat(MODIFIED)
        self.assertEqual(stat.files, (FileStat("src/app.py", 3, 2, "modified"),))
        self.assertEqual((stat.additions, stat.deletions), (3, 2))

    def test_added_file_with_no_newline_marker(self) -> None:
        self.assertEqual(
            parse_patch_stat(ADDED).files, (FileStat("docs/new.md", 2, 0, "added"),)
        )

    def test_deleted_file(self) -> None:
        self.assertEqual(
            parse_patch_stat(DELETED).files, (FileStat("old.txt", 0, 1, "deleted"),)
        )

    def test_rename_with_changes(self) -> None:
        (item,) = parse_patch_stat(RENAMED).files
        self.assertEqual(item, FileStat("lib/b.py", 1, 1, "renamed", old_path="lib/a.py"))
        self.assertTrue(item.is_rename)
        self.assertEqual(item.paths, ("lib/a.py", "lib/b.py"))

    def test_pure_rename_with_space_in_path(self) -> None:
        stat = parse_patch_stat(PURE_RENAME)
        self.assertEqual(stat.files, (FileStat("z.txt", 0, 0, "renamed", old_path="x y.txt"),))
        self.assertEqual(stat.renames, stat.files)

    def test_binary_and_mode_only_sections(self) -> None:
        stat = parse_patch_stat(BINARY + MODE_ONLY)
        self.assertEqual(
            stat.files,
            (
                FileStat("img.png", 0, 0, "modified", binary=True),
                FileStat("run.sh", 0, 0, "modified"),
            ),
        )

    def test_header_split_prefers_matching_paths(self) -> None:
        diff = "diff --git a/a b/c b/a b/c\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch_stat(diff).files[0].path, "a b/c")

    def test_file_header_timestamps_are_ignored(self) -> None:
        diff = MODIFIED.replace("--- a/src/app.py", "--- a/src/app.py\t2024-01-01")
        self.assertEqual(parse_patch_stat(diff).files[0].additions, 3)

    def test_counted_lines_may_look_like_headers(self) -> None:
        diff = (
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
            "@@ -1,2 +1,2 @@\n--- a/x\n-@@ -1 +1 @@\n+++ b/x\n+diff --git a/y b/y\n"
        )
        self.assertEqual(parse_patch_stat(diff).files, (FileStat("f", 2, 2, "modified"),))


class TestEdgeCases(unittest.TestCase):
    def test_empty_and_whitespace_input(self) -> None:
        for text in ("", "\n", "  \n\t\n"):
            with self.subTest(text=text):
                stat = parse_patch_stat(text)
                self.assertEqual(stat, PatchStat(()))
                self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_output_sorted_by_path_and_deterministic(self) -> None:
        diff = RENAMED + MODIFIED + DELETED + ADDED
        first = parse_patch_stat(diff)
        self.assertEqual(
            [item.path for item in first.files],
            ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"],
        )
        self.assertEqual(first, parse_patch_stat(ADDED + DELETED + MODIFIED + RENAMED))
        self.assertEqual((first.additions, first.deletions), (6, 4))

    def test_zero_count_hunk_sides(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -5,0 +6,1 @@\n+inserted\n"
        self.assertEqual(parse_patch_stat(diff).files[0].additions, 1)

    def test_empty_context_line_counts_as_context(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n\n-a\n+b\n"
        self.assertEqual(parse_patch_stat(diff).files, (FileStat("f", 1, 1, "modified"),))

    def test_crlf_line_endings(self) -> None:
        stat = parse_patch_stat(DELETED.replace("\n", "\r\n"))
        self.assertEqual(stat.files, (FileStat("old.txt", 0, 1, "deleted"),))

    def test_results_are_frozen(self) -> None:
        item = parse_patch_stat(DELETED).files[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.additions = 5  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, diff: str, message: str) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat(diff)
        self.assertIn(message, str(ctx.exception))
        self.assertIsInstance(ctx.exception, ValueError)

    def test_non_string_input(self) -> None:
        for value in (None, b"diff", 3, ["diff"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_patch_stat(value)  # type: ignore[arg-type]

    def test_text_before_first_header(self) -> None:
        self.assert_error("Subject: hi\n" + MODIFIED, "line 1: expected 'diff --git' header")

    def test_malformed_git_headers(self) -> None:
        cases = {
            "diff --git x y\n": "malformed 'diff --git' header",
            "diff --git a/one\n": "ambiguous or malformed",
            "diff --git a/p b/q b/r\n": "ambiguous or malformed",
            'diff --git "a/q" "b/q"\n': "quoted paths are not supported",
            "diff --git a/../x b/../x\n": "unsafe or empty path",
            "diff --git a//x b//x\n": "unsafe or empty path",
        }
        for diff, message in cases.items():
            with self.subTest(diff=diff):
                self.assert_error(diff, message)

    def test_unknown_metadata_line(self) -> None:
        self.assert_error("diff --git a/f b/f\ncopy from f\n", "line 2: unrecognised diff header line")

    def test_malformed_hunk_headers(self) -> None:
        prefix = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        cases = {
            "@@ -1 +1\n-a\n+b\n": "malformed hunk header",
            "@@ -x +1 @@\n": "malformed hunk header",
            "@@ -0,0 +0,0 @@\n": "empty hunk",
            "@@ -0,1 +1 @@\n-a\n+b\n": "line 0 with a non-zero count",
        }
        for hunk, message in cases.items():
            with self.subTest(hunk=hunk):
                self.assert_error(prefix + hunk, message)

    def test_truncated_hunk(self) -> None:
        self.assert_error(MODIFIED.rsplit("+new", 1)[0], "line 11: hunk is truncated")

    def test_hunk_lines_exceeding_counts(self) -> None:
        prefix = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        self.assert_error(prefix + "@@ -1 +1 @@\n-a\n-b\n", "line 6: line does not fit")
        self.assert_error(prefix + "@@ -1 +1,2 @@\n-a\n x\n+b\n", "line 6: line does not fit")
        self.assert_error(prefix + "@@ -1 +1 @@\n-a\n?b\n", "line 6: line does not fit")

    def test_trailing_garbage_after_hunk(self) -> None:
        self.assert_error(DELETED + "junk\n", "line 8: unexpected line after hunk")

    def test_hunk_without_file_headers(self) -> None:
        self.assert_error("diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n", "hunk before '---'/'+++'")

    def test_hunk_in_binary_section(self) -> None:
        self.assert_error(
            "diff --git a/f b/f\nBinary files a/f and b/f differ\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n",
            "hunk in a binary file section",
        )

    def test_inconsistent_file_headers(self) -> None:
        cases = {
            "--- a/f\n--- a/f\n": "duplicate '---' header",
            "+++ b/f\n": "'+++' header without preceding '---'",
            "--- a/f\n": "'---' header without '+++'",
            "--- f\n+++ b/f\n": "must start with 'a/'",
            "--- a/f\n+++ b/g\n": "do not match 'diff --git' header",
            "--- /dev/null\n+++ b/f\n": "'---' header disagrees with file mode",
            "--- a/f\n+++ /dev/null\n": "'+++' header disagrees with file mode",
        }
        for body, message in cases.items():
            with self.subTest(body=body):
                self.assert_error("diff --git a/f b/f\n" + body, message)

    def test_inconsistent_rename_metadata(self) -> None:
        self.assert_error("diff --git a/a b/b\nrename from a\n", "incomplete rename metadata")
        self.assert_error(
            "diff --git a/a b/b\nrename from a\nrename to c\n", "rename metadata does not match"
        )
        self.assert_error(
            "diff --git a/a b/b\nnew file mode 100644\n", "added or deleted file cannot be renamed"
        )

    def test_inconsistent_file_modes(self) -> None:
        self.assert_error(
            "diff --git a/f b/f\nnew file mode 100644\ndeleted file mode 100644\n",
            "both added and deleted",
        )
        self.assert_error(
            ADDED.replace("@@ -0,0 +1,2 @@", "@@ -1 +1,2 @@\n-x"), "added file has deleted lines"
        )
        self.assert_error(
            DELETED.replace("@@ -1 +0,0 @@", "@@ -1 +1 @@\n+x"), "deleted file has added lines"
        )

    def test_duplicate_paths(self) -> None:
        self.assert_error(MODIFIED + MODIFIED, "'src/app.py' appears in more than one")
        clash = "diff --git a/lib/a.py b/lib/a.py\nold mode 100644\nnew mode 100755\n"
        self.assert_error(RENAMED + clash, "'lib/a.py' appears in more than one")


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFIED + RENAMED + ADDED)

    def test_all_allowed(self) -> None:
        self.assertEqual(find_disallowed_paths(self.stat, ["src/*.py", "lib/", "docs/*"]), ())

    def test_violations_sorted_and_include_rename_source(self) -> None:
        self.assertEqual(
            find_disallowed_paths(self.stat, ["lib/b.py"]),
            ("docs/new.md", "lib/a.py", "src/app.py"),
        )

    def test_directory_pattern_is_prefix_not_substring(self) -> None:
        stat = parse_patch_stat(MODE_ONLY.replace("run.sh", "libx/run.sh"))
        self.assertEqual(find_disallowed_paths(stat, ["lib/"]), ("libx/run.sh",))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertIn("src/app.py", find_disallowed_paths(self.stat, ["SRC/*", "lib/", "docs/"]))

    def test_empty_patch_and_empty_allowlist(self) -> None:
        self.assertEqual(find_disallowed_paths(PatchStat(()), []), ())
        self.assertEqual(len(find_disallowed_paths(self.stat, ())), 4)

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            find_disallowed_paths(self.stat, "src/*")
        with self.assertRaises(TypeError):
            find_disallowed_paths({"files": ()}, ["*"])  # type: ignore[arg-type]
        for bad in ([""], ["  "], [None], ["*", 3]):
            with self.subTest(bad=bad):
                with self.assertRaises(PatchStatError):
                    find_disallowed_paths(self.stat, bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
