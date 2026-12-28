import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_074 import (
    FileStat,
    PatchParseError,
    PatchStat,
    check_allowlist,
    is_path_allowed,
    parse_patch,
)

MODIFIED = """\
diff --git a/src/app.py b/src/app.py
index 83db48f..bf269f4 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@ def main():
 import os
-import sys
+import sys  # noqa
+import json
 print(os.name)
@@ -10 +11 @@
-old
+new
"""

ADDED = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..e69de29
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+text
"""

DELETED = """\
diff --git a/old.txt b/old.txt
deleted file mode 100644
index e69de29..0000000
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
index 1111111..2222222 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -1,2 +1,2 @@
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


class TestParseHappyPath(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        stat = parse_patch(MODIFIED)
        self.assertEqual(
            stat.files,
            (FileStat("src/app.py", "src/app.py", 3, 2, "modified"),),
        )
        self.assertEqual((stat.total_additions, stat.total_deletions), (3, 2))
        self.assertEqual(stat.files[0].path, "src/app.py")
        self.assertFalse(stat.files[0].is_rename)

    def test_added_file(self) -> None:
        (file,) = parse_patch(ADDED).files
        self.assertEqual(file, FileStat(None, "docs/new.md", 2, 0, "added"))
        self.assertEqual(file.path, "docs/new.md")

    def test_deleted_file(self) -> None:
        (file,) = parse_patch(DELETED).files
        self.assertEqual(file, FileStat("old.txt", None, 0, 3, "deleted"))
        self.assertEqual(file.path, "old.txt")

    def test_rename_with_changes(self) -> None:
        stat = parse_patch(RENAMED)
        self.assertEqual(stat.files, (FileStat("lib/a.py", "lib/b.py", 1, 1, "renamed"),))
        self.assertTrue(stat.files[0].is_rename)
        self.assertEqual(stat.renames, (("lib/a.py", "lib/b.py"),))

    def test_pure_rename_uses_rename_metadata_for_ambiguous_header(self) -> None:
        (file,) = parse_patch(PURE_RENAME).files
        self.assertEqual(file, FileStat("x y.txt", "z.txt", 0, 0, "renamed"))

    def test_rename_detected_from_file_headers(self) -> None:
        patch = (
            "diff --git a/one b/two\n"
            "--- a/one\n"
            "+++ b/two\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(parse_patch(patch).files[0].status, "renamed")

    def test_copy(self) -> None:
        patch = (
            "diff --git a/a.cfg b/b.cfg\n"
            "similarity index 100%\n"
            "copy from a.cfg\n"
            "copy to b.cfg\n"
        )
        (file,) = parse_patch(patch).files
        self.assertEqual(file, FileStat("a.cfg", "b.cfg", 0, 0, "copied"))
        self.assertFalse(file.is_rename)
        self.assertEqual(parse_patch(patch).renames, ())

    def test_binary_file(self) -> None:
        patch = (
            "diff --git a/img.png b/img.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        (file,) = parse_patch(patch).files
        self.assertEqual(file, FileStat("img.png", "img.png", 0, 0, "modified", binary=True))

    def test_mode_change_only(self) -> None:
        patch = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(
            parse_patch(patch).files, (FileStat("run.sh", "run.sh", 0, 0, "modified"),)
        )

    def test_path_with_space_without_rename(self) -> None:
        patch = "diff --git a/my file b/my file\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(parse_patch(patch).files[0].path, "my file")

    def test_file_header_timestamp_suffix_is_ignored(self) -> None:
        patch = (
            "diff --git a/my file b/my file\n"
            "--- a/my file\t\n"
            "+++ b/my file\t\n"
            "@@ -1 +1,2 @@\n"
            " a\n"
            "+b\n"
        )
        self.assertEqual(parse_patch(patch).files, (FileStat("my file", "my file", 1, 0, "modified"),))

    def test_no_newline_marker_is_not_counted(self) -> None:
        patch = (
            "diff --git a/f b/f\n"
            "--- a/f\n"
            "+++ b/f\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "\\ No newline at end of file\n"
            "+a\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_patch(patch).files[0], FileStat("f", "f", 1, 1, "modified"))

    def test_hunk_body_lines_resembling_headers(self) -> None:
        patch = (
            "diff --git a/f b/f\n"
            "--- a/f\n"
            "+++ b/f\n"
            "@@ -1,2 +1,2 @@\n"
            "--- a/f\n"
            "-diff --git a/x b/x\n"
            "+++ b/f\n"
            "+@@ -1 +1 @@\n"
        )
        self.assertEqual(parse_patch(patch).files[0], FileStat("f", "f", 2, 2, "modified"))

    def test_crlf_line_endings(self) -> None:
        stat = parse_patch(MODIFIED.replace("\n", "\r\n"))
        self.assertEqual((stat.total_additions, stat.total_deletions), (3, 2))


class TestOrderingAndEmpty(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        for text in ("", "\n", "  \n\n"):
            stat = parse_patch(text)
            self.assertEqual(stat, PatchStat(()))
            self.assertEqual((stat.total_additions, stat.total_deletions), (0, 0))
            self.assertEqual(stat.renames, ())

    def test_files_sorted_by_path(self) -> None:
        stat = parse_patch(RENAMED + DELETED + MODIFIED + ADDED)
        self.assertEqual(
            [f.path for f in stat.files],
            ["docs/new.md", "lib/b.py", "old.txt", "src/app.py"],
        )
        self.assertEqual((stat.total_additions, stat.total_deletions), (6, 6))

    def test_deterministic_regardless_of_section_order(self) -> None:
        self.assertEqual(
            parse_patch(MODIFIED + ADDED + DELETED),
            parse_patch(DELETED + ADDED + MODIFIED),
        )

    def test_results_are_frozen(self) -> None:
        stat = parse_patch(MODIFIED)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.files[0].additions = 0  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.files = ()  # type: ignore[misc]


class TestParseErrors(unittest.TestCase):
    def assert_error(self, text: str, line: int, fragment: str) -> None:
        with self.assertRaises(PatchParseError) as ctx:
            parse_patch(text)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(ctx.exception.line_number, line)
        self.assertIn(fragment, str(ctx.exception))
        self.assertTrue(str(ctx.exception).startswith(f"line {line}: "))

    def test_non_string_input(self) -> None:
        for value in (None, b"diff --git a/f b/f\n", ["x"]):
            with self.assertRaises(TypeError):
                parse_patch(value)  # type: ignore[arg-type]

    def test_content_before_first_header(self) -> None:
        self.assert_error("garbage\n" + MODIFIED, 1, "expected 'diff --git' header")

    def test_malformed_git_header(self) -> None:
        self.assert_error("diff --git foo bar\n", 1, "malformed diff --git header")
        self.assert_error("diff --git a/foo\n", 1, "malformed diff --git header")

    def test_quoted_paths_rejected(self) -> None:
        self.assert_error('diff --git "a/f\\tx" "b/f\\tx"\n', 1, "quoted paths")
        patch = 'diff --git a/f b/f\n--- "a/f"\n'
        self.assert_error(patch, 2, "quoted paths")

    def test_bad_file_header_prefix(self) -> None:
        self.assert_error("diff --git a/f b/f\n--- f\n", 2, "expected path starting with 'a/'")
        self.assert_error("diff --git a/f b/f\n--- a/f\n+++ a/f\n", 3, "'b/'")
        self.assert_error("diff --git a/f b/f\n--- a/\n", 2, "'a/'")

    def test_unrecognised_header_line(self) -> None:
        self.assert_error("diff --git a/f b/f\nGIT binary patch\n", 2, "unrecognised line")

    def test_hunk_too_short(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\n"
        self.assert_error(patch, 3, "patch ends inside a hunk")

    def test_hunk_interrupted_by_new_section(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\n" + ADDED
        self.assert_error(patch, 4, "hunk body does not match its header")

    def test_too_many_additions(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        self.assert_error(patch, 5, "unexpected line after hunk")

    def test_counts_exceed_one_side(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,2 +1 @@\n+a\n+b\n"
        self.assert_error(patch, 4, "hunk body does not match its header")

    def test_blank_line_inside_hunk(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1,2 +1,2 @@\n a\n\n b\n"
        self.assert_error(patch, 4, "hunk body does not match its header")

    def test_zero_start_with_nonzero_count(self) -> None:
        patch = "diff --git a/f b/f\n@@ -0,1 +1 @@\n-a\n"
        self.assert_error(patch, 2, "starts at line 0")

    def test_malformed_hunk_header(self) -> None:
        self.assert_error("diff --git a/f b/f\n@@ -a +1 @@\n", 2, "unrecognised line")

    def test_file_header_after_hunk(self) -> None:
        patch = "diff --git a/f b/f\n@@ -1 +1 @@\n-a\n+b\n--- a/f\n"
        self.assert_error(patch, 5, "unexpected line after hunk")

    def test_hunk_in_binary_section(self) -> None:
        patch = "diff --git a/f b/f\nBinary files a/f and b/f differ\n@@ -1 +1 @@\n"
        self.assert_error(patch, 3, "hunk in binary file section")

    def test_incomplete_rename(self) -> None:
        self.assert_error("diff --git a/a b/b\nrename from a\n", 1, "incomplete rename")

    def test_incomplete_copy(self) -> None:
        self.assert_error("diff --git a/a b/b\ncopy to b\n", 1, "incomplete copy")

    def test_both_sides_dev_null(self) -> None:
        patch = "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n"
        self.assert_error(patch, 1, "no path")

    def test_duplicate_file_sections(self) -> None:
        self.assert_error(MODIFIED + MODIFIED, 14, "duplicate file section for 'src/app.py'")


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFIED + ADDED + DELETED + RENAMED)

    def test_all_allowed(self) -> None:
        allowed = ["src/", "docs/*.md", "old.txt", "lib/"]
        self.assertEqual(check_allowlist(self.stat, allowed), ())

    def test_violations_sorted(self) -> None:
        self.assertEqual(
            check_allowlist(self.stat, ("src/",)),
            ("docs/new.md", "lib/a.py", "lib/b.py", "old.txt"),
        )

    def test_rename_requires_both_sides(self) -> None:
        self.assertEqual(
            check_allowlist(parse_patch(RENAMED), ["lib/b.py"]),
            ("lib/a.py",),
        )

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(len(check_allowlist(self.stat, [])), 5)

    def test_empty_patch_has_no_violations(self) -> None:
        self.assertEqual(check_allowlist(parse_patch(""), []), ())

    def test_accepts_generator(self) -> None:
        patterns = (p for p in ["*"])
        self.assertEqual(check_allowlist(self.stat, patterns), ())

    def test_is_path_allowed(self) -> None:
        self.assertTrue(is_path_allowed("src/a/b.py", ["src/"]))
        self.assertFalse(is_path_allowed("srcx/a.py", ["src/"]))
        self.assertFalse(is_path_allowed("src", ["src/"]))
        self.assertTrue(is_path_allowed("a.py", ["*.py"]))
        self.assertFalse(is_path_allowed("A.PY", ["*.py"]))
        self.assertFalse(is_path_allowed("a.py", []))

    def test_invalid_patterns(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, "src/")
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, ["src/", 3])  # type: ignore[list-item]
        for bad in ("", "/"):
            with self.assertRaises(ValueError):
                check_allowlist(self.stat, [bad])

    def test_invalid_stat_and_path(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFIED, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            is_path_allowed(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            is_path_allowed("", ["*"])


if __name__ == "__main__":
    unittest.main()
