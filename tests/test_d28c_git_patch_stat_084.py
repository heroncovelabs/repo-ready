import unittest

from repo_ready.d28c_git_patch_stat_084 import (
    FileStat,
    PatchStat,
    PatchStatError,
    check_allowlist,
    parse_patch_stat,
)

MODIFIED = """\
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

ADDED = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+text
"""

DELETED = """\
diff --git a/legacy.txt b/legacy.txt
deleted file mode 100644
index 4444444..0000000
--- a/legacy.txt
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAMED = """\
diff --git a/lib/old_name.py b/lib/new_name.py
similarity index 90%
rename from lib/old_name.py
rename to lib/new_name.py
index 5555555..6666666 100644
--- a/lib/old_name.py
+++ b/lib/new_name.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 3
"""

PURE_RENAME = """\
diff --git a/a.txt b/b.txt
similarity index 100%
rename from a.txt
rename to b.txt
"""


class TestParsePatchStat(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n", "From abc\nSubject: [PATCH] nothing\n"):
            with self.subTest(text=text):
                stat = parse_patch_stat(text)
                self.assertEqual(stat, PatchStat())
                self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_modified_file_counts_all_hunks(self) -> None:
        stat = parse_patch_stat(MODIFIED)
        self.assertEqual(stat.files, (FileStat("src/app.py", 3, 2, "modified"),))
        self.assertEqual(stat.files[0].changes, 5)

    def test_added_and_deleted_files(self) -> None:
        stat = parse_patch_stat(ADDED + DELETED)
        self.assertEqual(
            stat.files,
            (
                FileStat("docs/new.md", 2, 0, "added"),
                FileStat("legacy.txt", 0, 3, "deleted"),
            ),
        )

    def test_rename_with_edits(self) -> None:
        stat = parse_patch_stat(RENAMED)
        self.assertEqual(stat.files, (FileStat("lib/new_name.py", 1, 1, "renamed", old_path="lib/old_name.py"),))
        self.assertTrue(stat.files[0].is_rename)
        self.assertEqual(stat.renames, (("lib/old_name.py", "lib/new_name.py"),))

    def test_pure_rename_without_hunks(self) -> None:
        stat = parse_patch_stat(PURE_RENAME)
        self.assertEqual(stat.files, (FileStat("b.txt", 0, 0, "renamed", old_path="a.txt"),))

    def test_copy_is_not_a_rename(self) -> None:
        text = "diff --git a/a.py b/c.py\nsimilarity index 100%\ncopy from a.py\ncopy to c.py\n"
        stat = parse_patch_stat(text)
        self.assertEqual(stat.files, (FileStat("c.py", 0, 0, "copied", old_path="a.py"),))
        self.assertEqual(stat.renames, ())

    def test_output_is_sorted_and_deterministic(self) -> None:
        combined = DELETED + RENAMED + MODIFIED + ADDED
        stat = parse_patch_stat(combined)
        self.assertEqual(stat.paths, ("docs/new.md", "legacy.txt", "lib/new_name.py", "src/app.py"))
        self.assertEqual(stat, parse_patch_stat(ADDED + MODIFIED + RENAMED + DELETED))
        self.assertEqual((stat.additions, stat.deletions), (6, 6))

    def test_mode_change_only(self) -> None:
        text = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("run.sh", 0, 0, "modified"),))

    def test_binary_file(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "new file mode 100644\n"
            "index 0000000..7777777\n"
            "GIT binary patch\n"
            "literal 4\n"
            "LcmZQzWMT\n"
            "\n"
        )
        self.assertEqual(parse_patch_stat(text).files, (FileStat("img.png", 0, 0, "added", binary=True),))
        text = "diff --git a/x.bin b/x.bin\nindex 1..2 100644\nBinary files a/x.bin and b/x.bin differ\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("x.bin", 0, 0, "modified", binary=True),))

    def test_no_newline_marker_crlf_and_blank_context(self) -> None:
        text = (
            "diff --git a/f b/f\r\n"
            "--- a/f\r\n"
            "+++ b/f\r\n"
            "@@ -1,3 +1,3 @@\r\n"
            " one\r\n"
            "\r\n"
            "-two\r\n"
            "\\ No newline at end of file\r\n"
            "+two\r\n"
            "\\ No newline at end of file"
        )
        self.assertEqual(parse_patch_stat(text).files, (FileStat("f", 1, 1, "modified"),))

    def test_lines_that_look_like_headers_inside_hunks(self) -> None:
        text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n--- a/x\n+++ b/x\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("f", 1, 1, "modified"),))

    def test_path_containing_b_separator(self) -> None:
        text = "diff --git a/dir b/x.py b/dir b/x.py\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch_stat(text).paths, ("dir b/x.py",))

    def test_format_patch_preamble_and_signature(self) -> None:
        text = "From 0123 Mon Sep 17 00:00:00 2001\nSubject: [PATCH] fix\n---\n f | 2 +-\n\n" + MODIFIED + "-- \n2.43.0\n"
        self.assertEqual(parse_patch_stat(text).paths, ("src/app.py",))

    def test_zero_count_boundary(self) -> None:
        text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -3,0 +4,1 @@\n+inserted\n@@ -9,1 +9,0 @@\n-removed\n"
        self.assertEqual(parse_patch_stat(text).files, (FileStat("f", 1, 1, "modified"),))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff --git a/f b/f"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch_stat(value)

    def test_rejects_malformed_diffs(self) -> None:
        header = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        cases = {
            "hunk before file": "@@ -1 +1 @@\n-a\n+b\n",
            "hunk without file headers": "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n",
            "truncated hunk": header + "@@ -1,2 +1,2 @@\n-a\n+b\n",
            "too many old lines": header + "@@ -1 +1,2 @@\n-a\n-b\n+c\n",
            "extra line after hunk": header + "@@ -1 +1 @@\n-a\n+b\n+c\n",
            "invalid hunk line": header + "@@ -1 +1 @@\n*a\n+b\n",
            "unknown header": "diff --git a/f b/f\nweird header\n",
            "bad diff --git": "diff --git f g\n",
            "missing b side": "diff --git a/f\n",
            "quoted path": 'diff --git "a/f\\t" "b/f\\t"\n',
            "absolute path": "diff --git a//etc/x b//etc/x\n",
            "parent escape": "diff --git a/../x b/../x\n",
            "bad --- prefix": "diff --git a/f b/f\n--- f\n+++ b/f\n",
            "incomplete rename": "diff --git a/a b/b\nrename from a\n",
            "incomplete copy": "diff --git a/a b/b\ncopy to b\n",
            "rename and copy": "diff --git a/a b/b\nrename from a\nrename to b\ncopy from a\ncopy to b\n",
            "new and deleted": "diff --git a/f b/f\nnew file mode 100644\ndeleted file mode 100644\n",
            "both dev null": "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n",
            "new file with deletions": "diff --git a/f b/f\nnew file mode 100644\n--- /dev/null\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n",
            "deleted file with additions": "diff --git a/f b/f\ndeleted file mode 100644\n--- a/f\n+++ /dev/null\n@@ -1 +1 @@\n-a\n+b\n",
            "duplicate file": header + "@@ -1 +1 @@\n-a\n+b\n" + header + "@@ -5 +5 @@\n-c\n+d\n",
            "stray no-newline marker": "diff --git a/f b/f\n\\ No newline at end of file\n",
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(PatchStatError):
                parse_patch_stat(text)


class TestFileStat(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "dir/"},
            {"additions": -1},
            {"deletions": True},
            {"additions": 1.0},
            {"status": "changed"},
            {"status": "renamed"},
            {"old_path": "x"},
            {"binary": 1},
        ]
        for overrides in cases:
            kwargs = {"path": "f", "additions": 0, "deletions": 0, "status": "modified", **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(PatchStatError):
                FileStat(**kwargs)


class TestCheckAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFIED + ADDED + RENAMED + DELETED)

    def test_all_allowed(self) -> None:
        allowed = ["src/", "docs/*.md", "legacy.txt", "lib/*"]
        self.assertEqual(check_allowlist(self.stat, allowed), ())

    def test_reports_sorted_violations(self) -> None:
        self.assertEqual(
            check_allowlist(self.stat, ("src/*.py",)),
            ("docs/new.md", "legacy.txt", "lib/new_name.py", "lib/old_name.py"),
        )

    def test_rename_requires_both_sides(self) -> None:
        stat = parse_patch_stat(RENAMED)
        self.assertEqual(check_allowlist(stat, ["lib/new_name.py"]), ("lib/old_name.py",))
        self.assertEqual(check_allowlist(stat, ["lib/old_name.py"]), ("lib/new_name.py",))

    def test_copy_checks_only_destination(self) -> None:
        stat = parse_patch_stat("diff --git a/a.py b/c.py\ncopy from a.py\ncopy to c.py\n")
        self.assertEqual(check_allowlist(stat, ["c.py"]), ())

    def test_directory_prefix_is_not_a_name_prefix(self) -> None:
        stat = parse_patch_stat("diff --git a/srcx/f b/srcx/f\nold mode 100644\nnew mode 100755\n")
        self.assertEqual(check_allowlist(stat, ["src/"]), ("srcx/f",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(check_allowlist(PatchStat(), []), ())
        self.assertEqual(len(check_allowlist(self.stat, [])), 5)
        self.assertEqual(check_allowlist(self.stat, iter(["*"])), ())

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist("src/app.py", ["*"])
        for allowed in ("src/", b"src/", [3]):
            with self.subTest(allowed=allowed), self.assertRaises(TypeError):
                check_allowlist(self.stat, allowed)
        for pattern in ("", "  ", " src/", "/abs/"):
            with self.subTest(pattern=pattern), self.assertRaises(PatchStatError):
                check_allowlist(self.stat, [pattern])


if __name__ == "__main__":
    unittest.main()
