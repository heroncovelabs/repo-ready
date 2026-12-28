import unittest

from repo_ready.d28c_git_patch_stat_204 import (
    AllowlistReport,
    FileStat,
    GitPatchStatError,
    PatchStat,
    check_allowlist,
    parse_patch,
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
-old
+new
"""

PURE_RENAME = """\
diff --git a/x/one.txt b/y/one.txt
similarity index 100%
rename from x/one.txt
rename to y/one.txt
"""

COPIED = """\
diff --git a/src/base.py b/src/copy.py
similarity index 100%
copy from src/base.py
copy to src/copy.py
"""

BINARY = """\
diff --git a/img/logo.png b/img/logo.png
index 7777777..8888888 100644
Binary files a/img/logo.png and b/img/logo.png differ
"""

MODE_ONLY = """\
diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""


class TestParsePatch(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        stat = parse_patch(MODIFIED)
        self.assertEqual(
            stat.files,
            (FileStat(path="src/app.py", status="modified", additions=2, deletions=1),),
        )
        self.assertEqual((stat.additions, stat.deletions), (2, 1))

    def test_added_file_with_no_newline_marker(self) -> None:
        (item,) = parse_patch(ADDED).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions), ("docs/new.md", "added", 2, 0))
        self.assertIsNone(item.old_path)

    def test_deleted_file(self) -> None:
        (item,) = parse_patch(DELETED).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions), ("old.txt", "deleted", 0, 1))

    def test_rename_with_changes(self) -> None:
        stat = parse_patch(RENAMED)
        (item,) = stat.files
        self.assertEqual(
            item,
            FileStat(path="lib/b.py", status="renamed", additions=1, deletions=1, old_path="lib/a.py", similarity=90),
        )
        self.assertTrue(item.is_rename)
        self.assertEqual(stat.renames, (item,))
        self.assertEqual(stat.paths, ("lib/a.py", "lib/b.py"))

    def test_pure_rename_without_hunks(self) -> None:
        (item,) = parse_patch(PURE_RENAME).files
        self.assertEqual((item.path, item.old_path, item.status), ("y/one.txt", "x/one.txt", "renamed"))
        self.assertEqual((item.additions, item.deletions, item.similarity), (0, 0, 100))

    def test_rename_detected_from_file_headers(self) -> None:
        patch = "diff --git a/a.py b/b.py\n--- a/a.py\n+++ b/b.py\n@@ -1 +1 @@\n-x\n+y\n"
        (item,) = parse_patch(patch).files
        self.assertEqual((item.status, item.old_path, item.similarity), ("renamed", "a.py", None))

    def test_copy_is_not_a_rename(self) -> None:
        stat = parse_patch(COPIED)
        (item,) = stat.files
        self.assertEqual((item.path, item.old_path, item.status), ("src/copy.py", "src/base.py", "copied"))
        self.assertFalse(item.is_rename)
        self.assertEqual(stat.renames, ())

    def test_binary_and_mode_only_changes(self) -> None:
        stat = parse_patch(BINARY + MODE_ONLY)
        self.assertEqual(
            stat.files,
            (
                FileStat(path="img/logo.png", status="modified", binary=True),
                FileStat(path="run.sh", status="modified"),
            ),
        )

    def test_output_sorted_and_deterministic(self) -> None:
        patch = MODIFIED + DELETED + ADDED + RENAMED
        stat = parse_patch(patch)
        self.assertEqual([item.path for item in stat.files], ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"])
        self.assertEqual((stat.additions, stat.deletions), (5, 3))
        self.assertEqual(stat, parse_patch(RENAMED + ADDED + DELETED + MODIFIED))

    def test_empty_and_blank_inputs(self) -> None:
        for text in ("", "\n", "\n\n  \n"):
            with self.subTest(text=text):
                self.assertEqual(parse_patch(text), PatchStat())
        empty = PatchStat()
        self.assertEqual((empty.additions, empty.deletions, empty.renames, empty.paths), (0, 0, (), ()))

    def test_crlf_line_endings(self) -> None:
        stat = parse_patch(MODIFIED.replace("\n", "\r\n"))
        self.assertEqual((stat.additions, stat.deletions), (2, 1))

    def test_multiple_hunks_and_default_counts(self) -> None:
        patch = (
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
            "@@ -1 +1 @@\n-a\n+b\n"
            "@@ -10,0 +11,2 @@\n+c\n+d\n"
            "@@ -20,3 +22,0 @@\n-e\n-f\n-g\n"
        )
        (item,) = parse_patch(patch).files
        self.assertEqual((item.additions, item.deletions), (3, 4))

    def test_hunk_lines_resembling_headers_are_content(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n--- a/x\n+++ b/x\n"
        (item,) = parse_patch(patch).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_empty_line_in_hunk_counts_as_context(self) -> None:
        patch = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n\n-a\n+b\n\n"
        (item,) = parse_patch(patch).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_path_with_spaces_and_tab_suffix(self) -> None:
        patch = "diff --git a/my b/file b/my b/file\n--- a/my b/file\t\n+++ b/my b/file\t\n@@ -1 +1 @@\n-a\n+b\n"
        (item,) = parse_patch(patch).files
        self.assertEqual((item.path, item.status), ("my b/file", "modified"))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"diff", ["diff --git a/x b/x"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_patch(value)  # type: ignore[arg-type]

    def test_rejects_malformed_patches(self) -> None:
        header = "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
        cases = {
            "preamble": "From: someone\n" + header,
            "bad git header": "diff --git f f\n",
            "quoted path": 'diff --git "a/x y" "b/x y"\n',
            "hunk before file headers": "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n",
            "short hunk": header + "@@ -1,2 +1,2 @@\n-a\n+b\n",
            "truncated hunk": header + "@@ -1,2 +1,2 @@\n a\n",
            "too many removals": header + "@@ -1 +1,2 @@\n-a\n-b\n+c\n",
            "garbage in hunk": header + "@@ -1 +1 @@\n?a\n+b\n",
            "garbage after hunk": header + "@@ -1 +1 @@\n-a\n+b\ntrailing\n",
            "unknown header": "diff --git a/f b/f\nweird header\n",
            "duplicate minus": "diff --git a/f b/f\n--- a/f\n--- a/f\n",
            "plus without minus": "diff --git a/f b/f\n+++ b/f\n",
            "minus without plus": "diff --git a/f b/f\n--- a/f\n",
            "missing prefix": "diff --git a/f b/f\n--- f\n+++ b/f\n",
            "absolute path": "diff --git a//etc/passwd b//etc/passwd\n",
            "escaping path": "diff --git a/../x b/../x\n",
            "bad similarity": "diff --git a/f b/g\nsimilarity index 101%\nrename from f\nrename to g\n",
            "incomplete rename": "diff --git a/f b/g\nrename from f\n",
            "rename mismatch": "diff --git a/f b/g\nrename from f\nrename to g\n--- a/f\n+++ b/h\n",
            "renamed and copied": "diff --git a/f b/g\nrename from f\nrename to g\ncopy from f\ncopy to g\n",
            "added and deleted": "diff --git a/f b/f\nnew file mode 100644\ndeleted file mode 100644\n",
            "binary payload": "diff --git a/f b/f\nGIT binary patch\nliteral 0\n",
            "duplicate file": MODIFIED + MODIFIED,
        }
        for name, patch in cases.items():
            with self.subTest(name=name), self.assertRaises(GitPatchStatError):
                parse_patch(patch)

    def test_ambiguous_header_needs_file_headers(self) -> None:
        with self.assertRaises(GitPatchStatError):
            parse_patch("diff --git a/x b/y b/z\nold mode 100644\nnew mode 100755\n")
        patch = "diff --git a/x b/y b/z\n--- a/x b/y\n+++ b/z\n@@ -1 +1 @@\n-a\n+b\n"
        (item,) = parse_patch(patch).files
        self.assertEqual((item.path, item.old_path), ("z", "x b/y"))


class TestFileStatValidation(unittest.TestCase):
    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"path": "", "status": "modified"},
            {"path": "f", "status": "changed"},
            {"path": "f", "status": "modified", "additions": -1},
            {"path": "f", "status": "modified", "deletions": True},
            {"path": "f", "status": "modified", "additions": 1.5},
            {"path": "f", "status": "renamed"},
            {"path": "f", "status": "modified", "old_path": "g"},
            {"path": "f", "status": "renamed", "old_path": "g", "similarity": -1},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(GitPatchStatError):
                FileStat(**kwargs)  # type: ignore[arg-type]


class TestCheckAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFIED + ADDED + RENAMED)

    def test_directory_and_glob_patterns(self) -> None:
        report = check_allowlist(self.stat, ["src/", "lib/*.py"])
        self.assertEqual(
            report,
            AllowlistReport(allowed=("lib/a.py", "lib/b.py", "src/app.py"), violations=("docs/new.md",)),
        )
        self.assertFalse(report.ok)

    def test_everything_allowed(self) -> None:
        report = check_allowlist(self.stat, ("docs/new.md", "lib/", "src/*"))
        self.assertTrue(report.ok)
        self.assertEqual(report.violations, ())

    def test_rename_source_must_be_allowed(self) -> None:
        report = check_allowlist(parse_patch(RENAMED), ["lib/b.py"])
        self.assertEqual(report, AllowlistReport(allowed=("lib/b.py",), violations=("lib/a.py",)))

    def test_directory_pattern_is_not_a_bare_prefix(self) -> None:
        report = check_allowlist(parse_patch(MODIFIED), ["sr/", "src"])
        self.assertEqual(report.violations, ("src/app.py",))

    def test_empty_inputs(self) -> None:
        self.assertEqual(check_allowlist(PatchStat(), []), AllowlistReport((), ()))
        self.assertEqual(check_allowlist(self.stat, iter(())).allowed, ())
        self.assertEqual(len(check_allowlist(self.stat, []).violations), 4)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFIED, ["src/"])  # type: ignore[arg-type]
        for patterns in ("src/", None, [3]):
            with self.subTest(patterns=patterns), self.assertRaises(TypeError):
                check_allowlist(self.stat, patterns)  # type: ignore[arg-type]
        for pattern in ("", "  ", " src/", "/abs", "../up", "a/../b"):
            with self.subTest(pattern=pattern), self.assertRaises(GitPatchStatError):
                check_allowlist(self.stat, [pattern])


if __name__ == "__main__":
    unittest.main()
