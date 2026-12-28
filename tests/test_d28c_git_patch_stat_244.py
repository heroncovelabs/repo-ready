import unittest

from repo_ready.d28c_git_patch_stat_244 import (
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
@@ -1,4 +1,5 @@
 import os
-import sys
+import re
+import json

 def main():
@@ -10 +11 @@ def main():
-    return 1
+    return 0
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
\\ No newline at end of file
"""

DELETED = """\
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

RENAMED = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -2,2 +2,2 @@
 x = 1
-y = 2
+y = 3
"""

PURE_RENAME = """\
diff --git a/my file.txt b/your file.txt
similarity index 100%
rename from my file.txt
rename to your file.txt
"""

BINARY = """\
diff --git a/img.png b/img.png
index 7777777..8888888 100644
Binary files a/img.png and b/img.png differ
"""


class TestParsePatch(unittest.TestCase):
    def test_modified_file_counts_lines_across_hunks(self) -> None:
        stat = parse_patch(MODIFIED)
        self.assertEqual(
            stat.files,
            (FileStat(old_path="src/app.py", new_path="src/app.py", status="modified", additions=3, deletions=2),),
        )
        self.assertEqual((stat.additions, stat.deletions), (3, 2))
        self.assertEqual(stat.renames, ())

    def test_added_file_with_no_newline_marker(self) -> None:
        (only,) = parse_patch(ADDED).files
        self.assertEqual((only.old_path, only.new_path, only.status), (None, "docs/new.md", "added"))
        self.assertEqual((only.additions, only.deletions), (2, 0))
        self.assertEqual(only.path, "docs/new.md")

    def test_deleted_file(self) -> None:
        (only,) = parse_patch(DELETED).files
        self.assertEqual((only.old_path, only.new_path, only.status), ("old.txt", None, "deleted"))
        self.assertEqual((only.additions, only.deletions), (0, 3))
        self.assertEqual(only.path, "old.txt")
        self.assertEqual(only.paths, ("old.txt",))

    def test_rename_with_edits(self) -> None:
        (only,) = parse_patch(RENAMED).files
        self.assertTrue(only.is_rename)
        self.assertEqual((only.old_path, only.new_path, only.similarity), ("lib/a.py", "lib/b.py", 90))
        self.assertEqual((only.additions, only.deletions), (1, 1))
        self.assertEqual(only.paths, ("lib/a.py", "lib/b.py"))

    def test_pure_rename_with_spaces_in_paths(self) -> None:
        (only,) = parse_patch(PURE_RENAME).files
        self.assertEqual((only.old_path, only.new_path), ("my file.txt", "your file.txt"))
        self.assertEqual((only.status, only.similarity, only.additions, only.deletions), ("renamed", 100, 0, 0))

    def test_rename_inferred_from_file_headers(self) -> None:
        patch = "diff --git a/x.py b/y.py\n--- a/x.py\n+++ b/y.py\n@@ -1 +1 @@\n-a\n+b\n"
        (only,) = parse_patch(patch).files
        self.assertEqual((only.status, only.old_path, only.new_path), ("renamed", "x.py", "y.py"))

    def test_copy_detection(self) -> None:
        patch = "diff --git a/a.py b/c.py\nsimilarity index 75%\ncopy from a.py\ncopy to c.py\n"
        (only,) = parse_patch(patch).files
        self.assertEqual((only.status, only.old_path, only.new_path, only.similarity), ("copied", "a.py", "c.py", 75))
        self.assertFalse(only.is_rename)

    def test_binary_and_mode_only_changes(self) -> None:
        mode = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        stat = parse_patch(BINARY + mode)
        self.assertEqual([f.path for f in stat.files], ["img.png", "run.sh"])
        self.assertTrue(stat.files[0].binary)
        self.assertFalse(stat.files[1].binary)
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_output_is_sorted_and_deterministic(self) -> None:
        patch = MODIFIED + RENAMED + DELETED + ADDED
        stat = parse_patch(patch)
        self.assertEqual([f.path for f in stat.files], ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"])
        self.assertEqual(stat, parse_patch(ADDED + DELETED + RENAMED + MODIFIED))
        self.assertEqual((stat.additions, stat.deletions), (6, 6))
        self.assertEqual([f.path for f in stat.renames], ["lib/b.py"])

    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "  \n\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_patch(text), PatchStat(files=()))
        self.assertEqual((PatchStat().additions, PatchStat().deletions), (0, 0))

    def test_crlf_and_blank_context_lines(self) -> None:
        patch = "diff --git a/f b/f\r\n--- a/f\r\n+++ b/f\r\n@@ -1,3 +1,3 @@\r\n a\r\n\r\n-b\r\n+c\r\n"
        (only,) = parse_patch(patch).files
        self.assertEqual((only.additions, only.deletions), (1, 1))

    def test_form_feed_inside_line_is_not_a_line_break(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\x0cb\n+c\n"
        self.assertEqual(parse_patch(patch).files[0].deletions, 1)

    def test_boundary_hunk_counts(self) -> None:
        zero = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -0,0 +0,0 @@\n"
        self.assertEqual(parse_patch(zero).files[0].additions, 0)
        large = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,0 +1,500 @@\n" + "+x\n" * 500
        self.assertEqual(parse_patch(large).files[0].additions, 500)

    def test_marker_lines_in_hunks_not_counted(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n--a\n\\ No newline at end of file\n++b\n"
        (only,) = parse_patch(patch).files
        self.assertEqual((only.additions, only.deletions), (1, 1))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff --git a/x b/x"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch(value)

    def test_rejects_malformed_patches(self) -> None:
        header = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        cases = {
            "preamble": "hello\n" + header,
            "hunk outside file": "@@ -1 +1 @@\n-a\n+b\n",
            "bad hunk header": header + "@@ -x +1 @@\n",
            "truncated at eof": header + "@@ -1,2 +1,2 @@\n a\n",
            "truncated before next file": header + "@@ -1,2 +1 @@\n-a\n" + BINARY,
            "too many removals": header + "@@ -1 +1,2 @@\n-a\n-b\n",
            "garbage in hunk": header + "@@ -1 +1 @@\n?a\n",
            "trailing junk after hunk": header + "@@ -1 +1 @@\n-a\n+b\nextra\n",
            "unknown header": "diff --git a/f b/f\nweird header\n",
            "bad diff header": "diff --git f g\n",
            "no b side": "diff --git a/f\n",
            "duplicate header": "diff --git a/f b/f\nnew file mode 100644\nnew file mode 100644\n",
            "similarity over 100": "diff --git a/a b/b\nsimilarity index 101%\nrename from a\nrename to b\n",
            "similarity not percent": "diff --git a/a b/b\nsimilarity index 90\nrename from a\nrename to b\n",
            "incomplete rename": "diff --git a/a b/b\nrename from a\n",
            "incomplete copy": "diff --git a/a b/b\ncopy to b\n",
            "minus without plus": "diff --git a/f b/f\n--- a/f\n",
            "new and deleted": "diff --git a/f b/f\nnew file mode 100644\ndeleted file mode 100644\n",
            "both dev null": "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n",
            "wrong minus prefix": "diff --git a/f b/f\n--- f\n+++ b/f\n",
            "absolute path": "diff --git a//etc/passwd b//etc/passwd\n",
            "parent escape": "diff --git a/../x b/../x\n",
            "quoted path": 'diff --git a/x b/x\nrename from "a\\tb"\nrename to x\n',
            "ambiguous paths": "diff --git a/p b/q b/r\n",
            "duplicate file": header + header,
        }
        for name, patch in cases.items():
            with self.subTest(name=name), self.assertRaises(PatchStatError):
                parse_patch(patch)


class TestFileStat(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"old_path": "a", "new_path": "a", "status": "changed"},
            {"old_path": None, "new_path": None, "status": "added"},
            {"old_path": "a", "new_path": "a", "status": "modified", "additions": -1},
            {"old_path": "a", "new_path": "a", "status": "modified", "deletions": True},
            {"old_path": "a", "new_path": "b", "status": "renamed", "similarity": 101},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(PatchStatError):
                FileStat(**kwargs)


class TestCheckAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFIED + RENAMED + ADDED + DELETED)

    def test_all_allowed(self) -> None:
        allow = ["src/", "lib/*.py", "docs/*.md", "old.txt"]
        self.assertEqual(check_allowlist(self.stat, allow), ())

    def test_reports_sorted_violations(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ("src/",)), ("docs/new.md", "lib/a.py", "lib/b.py", "old.txt"))

    def test_rename_requires_both_sides(self) -> None:
        stat = parse_patch(RENAMED)
        self.assertEqual(check_allowlist(stat, ["lib/b.py"]), ("lib/a.py",))

    def test_directory_entry_requires_full_segment(self) -> None:
        stat = parse_patch("diff --git a/srcx/f b/srcx/f\nold mode 100644\nnew mode 100755\n")
        self.assertEqual(check_allowlist(stat, ["src/"]), ("srcx/f",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(check_allowlist(PatchStat(), []), ())
        self.assertEqual(len(check_allowlist(self.stat, [])), 5)

    def test_rejects_invalid_arguments(self) -> None:
        type_cases = [
            (MODIFIED, ["src/"]),
            (self.stat, "src/"),
            (self.stat, None),
            (self.stat, [1]),
        ]
        for stat, allow in type_cases:
            with self.subTest(allow=allow), self.assertRaises(TypeError):
                check_allowlist(stat, allow)
        for entry in ("", " ", " src/", "/etc/", "../x", "a/../b"):
            with self.subTest(entry=entry), self.assertRaises(PatchStatError):
                check_allowlist(self.stat, [entry])


if __name__ == "__main__":
    unittest.main()
