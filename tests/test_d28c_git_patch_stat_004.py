import unittest

from repo_ready.d28c_git_patch_stat_004 import (
    FileStat,
    PatchStat,
    PatchStatError,
    check_allowlist,
    is_path_allowed,
    parse_patch,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@ def main():
 import os
-import sys
+import sys as system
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
+text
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
diff --git a/my dir/one.txt b/my dir/two.txt
similarity index 100%
rename from my dir/one.txt
rename to my dir/two.txt
"""

COPY = """\
diff --git a/a.cfg b/b.cfg
similarity index 100%
copy from a.cfg
copy to b.cfg
"""

BINARY = """\
diff --git a/img/logo.png b/img/logo.png
index 7777777..8888888 100644
Binary files a/img/logo.png and b/img/logo.png differ
"""


class TestParsePatch(unittest.TestCase):
    def test_modified_file_counts_lines(self) -> None:
        patch = parse_patch(MODIFY)
        self.assertEqual(patch.files, (FileStat("src/app.py", additions=3, deletions=2),))
        self.assertEqual((patch.additions, patch.deletions), (3, 2))
        self.assertEqual(patch.renames, ())

    def test_added_and_deleted_files(self) -> None:
        patch = parse_patch(ADD + DELETE)
        self.assertEqual(
            patch.files,
            (
                FileStat("docs/new.md", additions=2, status="added"),
                FileStat("old.txt", deletions=3, status="deleted"),
            ),
        )

    def test_rename_with_edits(self) -> None:
        (stat,) = parse_patch(RENAME).files
        self.assertEqual(stat, FileStat("lib/b.py", 1, 1, "renamed", old_path="lib/a.py"))
        self.assertTrue(stat.is_rename)
        self.assertEqual(stat.touched_paths, ("lib/a.py", "lib/b.py"))

    def test_pure_rename_with_spaces_in_path(self) -> None:
        patch = parse_patch(PURE_RENAME)
        self.assertEqual(patch.renames, (FileStat("my dir/two.txt", status="renamed", old_path="my dir/one.txt"),))

    def test_copy_is_not_a_rename(self) -> None:
        (stat,) = parse_patch(COPY).files
        self.assertEqual((stat.path, stat.old_path, stat.status), ("b.cfg", "a.cfg", "copied"))
        self.assertFalse(stat.is_rename)

    def test_binary_file(self) -> None:
        self.assertEqual(parse_patch(BINARY).files, (FileStat("img/logo.png", binary=True),))

    def test_output_sorted_by_path_regardless_of_input_order(self) -> None:
        forward = parse_patch(MODIFY + ADD + DELETE + RENAME)
        backward = parse_patch(RENAME + DELETE + ADD + MODIFY)
        self.assertEqual(forward, backward)
        self.assertEqual([f.path for f in forward.files], ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"])

    def test_empty_and_blank_input(self) -> None:
        for text in ("", "\n", "  \n\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_patch(text), PatchStat())
        self.assertEqual((PatchStat().additions, PatchStat().deletions), (0, 0))

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(parse_patch(MODIFY.replace("\n", "\r\n")), parse_patch(MODIFY))

    def test_lines_resembling_headers_inside_hunk_are_content(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n--- a/y\n-diff --git a/q b/q\n++++ b/y\n+@@ -1 +1 @@\n"
        self.assertEqual(parse_patch(text).files, (FileStat("x", additions=2, deletions=2),))

    def test_no_newline_marker_and_blank_context(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n\n-b\n"
            "\\ No newline at end of file\n+c\n\\ No newline at end of file\n"
        )
        self.assertEqual(parse_patch(text).files, (FileStat("x", additions=1, deletions=1),))

    def test_header_with_spaces_and_identical_halves(self) -> None:
        text = "diff --git a/a b/c b/a b/c\nindex 1..2 100644\n--- a/a b/c\n+++ b/a b/c\n@@ -1 +1 @@\n-1\n+2\n"
        self.assertEqual(parse_patch(text).files, (FileStat("a b/c", additions=1, deletions=1),))

    def test_mode_change_only(self) -> None:
        text = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch(text).files, (FileStat("run.sh"),))

    def test_hunk_header_default_counts(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -5 +5,0 @@\n-gone\n"
        self.assertEqual(parse_patch(text).files, (FileStat("x", deletions=1),))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch(value)

    def test_rejects_malformed_patches(self) -> None:
        header = "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
        cases = {
            "content before header": "@@ -1 +1 @@\n-a\n+b\n",
            "malformed hunk header": header + "@@ -1 +1\n-a\n",
            "combined diff hunk": header + "@@@ -1 -1 +1 @@@\n",
            "empty hunk": header + "@@ -0,0 +0,0 @@\n",
            "truncated hunk": header + "@@ -1,2 +1,2 @@\n-a\n+b\n",
            "too many removals": header + "@@ -1 +1,2 @@\n-a\n-b\n",
            "bad hunk line prefix": header + "@@ -1 +1 @@\n*a\n",
            "trailing content after hunk": header + "@@ -1 +1 @@\n-a\n+b\n+c\n",
            "unknown header line": "diff --git a/x b/x\nsomething odd\n",
            "quoted path": 'diff --git "a/x y" "b/x y"\n',
            "missing b path": "diff --git a/x c/x\n",
            "absolute path": "diff --git a//etc/passwd b//etc/passwd\n",
            "parent traversal": "diff --git a/../x b/../x\n",
            "bad minus prefix": "diff --git a/x b/x\n--- x\n",
            "paths differ without rename": "diff --git a/x b/y\n",
            "incomplete rename": "diff --git a/x b/y\nrename from x\n",
            "rename and copy": "diff --git a/x b/y\nrename from x\nrename to y\ncopy from x\ncopy to y\n",
            "rename and new file": "diff --git a/x b/y\nnew file mode 100644\nrename from x\nrename to y\n",
            "added and deleted": "diff --git a/x b/x\nnew file mode 100644\ndeleted file mode 100644\n",
            "ambiguous path": "diff --git a/p b/q b/r\n",
            "duplicate file": MODIFY + MODIFY,
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(PatchStatError):
                parse_patch(text)

    def test_error_reports_line_number(self) -> None:
        with self.assertRaisesRegex(PatchStatError, r"^line 5: "):
            parse_patch("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n?\n")


class TestRecords(unittest.TestCase):
    def test_rejects_invalid_file_stat(self) -> None:
        cases = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a/../b"},
            {"path": 3},
            {"path": "x", "additions": -1},
            {"path": "x", "deletions": True},
            {"path": "x", "additions": 1.0},
            {"path": "x", "status": "moved"},
            {"path": "x", "status": "renamed"},
            {"path": "x", "status": "copied", "old_path": ""},
            {"path": "x", "old_path": "y"},
            {"path": "x", "binary": "no"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(PatchStatError):
                FileStat(**kwargs)

    def test_boundary_counts_accepted(self) -> None:
        self.assertEqual(FileStat("x", additions=0, deletions=10**9).deletions, 10**9)

    def test_rejects_invalid_patch_stat(self) -> None:
        cases = [
            [FileStat("a")],
            ("a",),
            (FileStat("b"), FileStat("a")),
            (FileStat("a"), FileStat("a", additions=1)),
        ]
        for files in cases:
            with self.subTest(files=files), self.assertRaises(PatchStatError):
                PatchStat(files)

    def test_touched_paths_for_simple_file(self) -> None:
        self.assertEqual(FileStat("x").touched_paths, ("x",))


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.patch = parse_patch(MODIFY + ADD + DELETE + RENAME)

    def test_everything_allowed(self) -> None:
        self.assertEqual(check_allowlist(self.patch, ["src/", "docs/*.md", "lib/*", "old.txt"]), ())

    def test_reports_sorted_violations_including_rename_source(self) -> None:
        self.assertEqual(check_allowlist(self.patch, ["src/", "lib/b.py"]), ("docs/new.md", "lib/a.py", "old.txt"))

    def test_empty_allowlist_and_empty_patch(self) -> None:
        self.assertEqual(check_allowlist(self.patch, []), ("docs/new.md", "lib/a.py", "lib/b.py", "old.txt", "src/app.py"))
        self.assertEqual(check_allowlist(PatchStat(), []), ())

    def test_accepts_any_iterable(self) -> None:
        self.assertEqual(check_allowlist(self.patch, iter(("*",))), ())

    def test_is_path_allowed(self) -> None:
        self.assertTrue(is_path_allowed("src/pkg/mod.py", ["src/"]))
        self.assertFalse(is_path_allowed("srcx/mod.py", ["src/"]))
        self.assertTrue(is_path_allowed("src/pkg/mod.py", ["src/*.py"]))
        self.assertFalse(is_path_allowed("SRC/mod.py", ["src/*"]))
        self.assertFalse(is_path_allowed("a.py", []))

    def test_rejects_invalid_allowlist(self) -> None:
        for allowlist in (["src/", ""], [" src/"], ["/abs/"], [None]):
            with self.subTest(allowlist=allowlist), self.assertRaises(PatchStatError):
                check_allowlist(self.patch, allowlist)
        for allowlist in ("src/", None, 5):
            with self.subTest(allowlist=allowlist), self.assertRaises(TypeError):
                check_allowlist(self.patch, allowlist)

    def test_rejects_invalid_patch_and_path(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist([FileStat("x")], ["*"])
        with self.assertRaises(PatchStatError):
            is_path_allowed("../x", ["*"])


if __name__ == "__main__":
    unittest.main()
