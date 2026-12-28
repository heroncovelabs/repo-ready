import unittest

from repo_ready.d28c_git_patch_stat_144 import (
    FileStat,
    PatchStat,
    PatchStatError,
    check_allowlist,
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
+import re
+import json
 print(os)
@@ -10 +11 @@
-old
+new
"""

ADDED = """\
diff --git a/docs/new file.md b/docs/new file.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new file.md
@@ -0,0 +1,2 @@
+hello
+world
\\ No newline at end of file
"""

DELETED = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
index 4444444..0000000
--- a/old.txt
+++ /dev/null
@@ -1 +0,0 @@
-bye
"""

RENAMED = """\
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
diff --git a/x/one.py b/y/one.py
similarity index 100%
rename from x/one.py
rename to y/one.py
"""

BINARY = """\
diff --git a/img/logo.png b/img/logo.png
index 7777777..8888888 100644
Binary files a/img/logo.png and b/img/logo.png differ
"""

MODE_ONLY = """\
diff --git a/run me.sh b/run me.sh
old mode 100644
new mode 100755
"""


class TestParsePatch(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        stat = parse_patch(MODIFIED)
        self.assertEqual(stat.files, (FileStat("src/app.py", 3, 2, "modified"),))
        self.assertEqual(stat.files[0].changes, 5)
        self.assertEqual((stat.additions, stat.deletions), (3, 2))

    def test_added_file_with_no_newline_marker(self) -> None:
        self.assertEqual(parse_patch(ADDED).files, (FileStat("docs/new file.md", 2, 0, "added"),))

    def test_deleted_file(self) -> None:
        self.assertEqual(parse_patch(DELETED).files, (FileStat("old.txt", 0, 1, "deleted"),))

    def test_rename_with_edits(self) -> None:
        stat = parse_patch(RENAMED)
        self.assertEqual(stat.files, (FileStat("lib/b.py", 1, 1, "renamed", old_path="lib/a.py"),))
        self.assertEqual(stat.renames, (("lib/a.py", "lib/b.py"),))

    def test_pure_rename_without_hunks(self) -> None:
        self.assertEqual(parse_patch(PURE_RENAME).files, (FileStat("y/one.py", 0, 0, "renamed", "x/one.py"),))

    def test_binary_and_mode_only_changes(self) -> None:
        stat = parse_patch(BINARY + MODE_ONLY)
        self.assertEqual(
            stat.files,
            (
                FileStat("img/logo.png", 0, 0, "modified", binary=True),
                FileStat("run me.sh", 0, 0, "modified"),
            ),
        )

    def test_output_sorted_by_path_regardless_of_input_order(self) -> None:
        forward = parse_patch(MODIFIED + ADDED + DELETED + RENAMED)
        backward = parse_patch(RENAMED + DELETED + ADDED + MODIFIED)
        self.assertEqual(forward, backward)
        self.assertEqual([item.path for item in forward.files], ["docs/new file.md", "lib/b.py", "old.txt", "src/app.py"])
        self.assertEqual((forward.additions, forward.deletions), (6, 4))

    def test_empty_inputs(self) -> None:
        for text in ("", "\n\n", "  \n"):
            with self.subTest(text=text):
                stat = parse_patch(text)
                self.assertEqual(stat, PatchStat(()))
                self.assertEqual((stat.additions, stat.deletions, stat.renames), (0, 0, ()))

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_patch(MODIFIED.replace("\n", "\r\n")), parse_patch(MODIFIED))

    def test_zero_count_boundaries(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -0,0 +1 @@\n+only\n@@ -5,0 +6,0 @@\n"
        self.assertEqual(parse_patch(patch).files, (FileStat("f", 1, 0, "modified"),))

    def test_body_lines_that_look_like_headers(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n---- a/x\n+++ b/y\n"
        self.assertEqual(parse_patch(patch).files, (FileStat("f", 1, 1, "modified"),))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff --git a/f b/f"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch(value)

    def test_rejects_malformed_patches(self) -> None:
        head = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        cases = {
            "preamble": "hello\n" + MODIFIED,
            "bad diff header": "diff --git f f\n",
            "quoted header": 'diff --git "a/f" "b/f"\n',
            "unknown header": "diff --git a/f b/f\ncopy from f\n",
            "hunk without file headers": "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n",
            "plus before minus": "diff --git a/f b/f\n+++ b/f\n--- a/f\n",
            "duplicate minus": "diff --git a/f b/f\n--- a/f\n--- a/f\n",
            "bad side prefix": "diff --git a/f b/f\n--- f\n+++ b/f\n",
            "truncated hunk": head + "@@ -1,2 +1,2 @@\n-a\n+b\n",
            "overlong hunk": head + "@@ -1 +1 @@\n-a\n-b\n+c\n",
            "invalid hunk line": head + "@@ -1 +1 @@\n-a\n*b\n",
            "trailing garbage": head + "@@ -1 +1 @@\n-a\n+b\nnot a diff line\n",
            "both dev null": "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n",
            "added without mode": "diff --git a/f b/f\n--- /dev/null\n+++ b/f\n@@ -0,0 +1 @@\n+x\n",
            "new and deleted": "diff --git a/f b/f\nnew file mode 100644\ndeleted file mode 100644\n",
            "half rename": "diff --git a/f b/g\nrename from f\n",
            "rename mismatch": "diff --git a/f b/g\nrename from f\nrename to g\n--- a/f\n+++ b/h\n",
            "ambiguous header": "diff --git a/x b/y b/z\n",
            "unsafe path": "diff --git a/../etc b/../etc\n--- a/../etc\n+++ b/../etc\n",
            "empty segment": "diff --git a/a//b b/a//b\n--- a/a//b\n+++ b/a//b\n",
            "duplicate file": MODIFIED + MODIFIED,
        }
        for name, patch in cases.items():
            with self.subTest(name), self.assertRaises(PatchStatError):
                parse_patch(patch)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(PatchStatError, ValueError))


class TestCheckAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFIED + ADDED + DELETED + RENAMED)

    def test_everything_allowed(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ["src/", "docs/*", "lib/", "old.txt"]), ())

    def test_reports_sorted_violations(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ["src/*.py"]), ("docs/new file.md", "lib/a.py", "lib/b.py", "old.txt"))

    def test_rename_requires_both_sides(self) -> None:
        self.assertEqual(check_allowlist(parse_patch(RENAMED), ["lib/b.py"]), ("lib/a.py",))

    def test_directory_prefix_is_not_a_name_prefix(self) -> None:
        stat = parse_patch("diff --git a/srcx/f b/srcx/f\nold mode 100644\nnew mode 100755\n")
        self.assertEqual(check_allowlist(stat, ["src/"]), ("srcx/f",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(check_allowlist(PatchStat(()), []), ())
        self.assertEqual(check_allowlist(parse_patch(DELETED), ()), ("old.txt",))

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(check_allowlist(self.stat, (p for p in ["*"])), ())

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFIED, ["*"])
        for allowed in ("src/", b"src/", [3]):
            with self.subTest(allowed=allowed), self.assertRaises(TypeError):
                check_allowlist(self.stat, allowed)
        for pattern in ("", "  ", "/abs", "src\\x"):
            with self.subTest(pattern=pattern), self.assertRaises(PatchStatError):
                check_allowlist(self.stat, [pattern])


if __name__ == "__main__":
    unittest.main()
