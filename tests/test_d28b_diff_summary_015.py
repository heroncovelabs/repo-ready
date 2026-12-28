import dataclasses
import unittest

from repo_ready.d28b_diff_summary_015 import (
    DiffError,
    DiffSummary,
    ExtensionTotals,
    FileDiff,
    diff_summary,
    extension_of,
    parse_file_diffs,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-old = 1
+new = 1
+extra = 2
 print(old)
"""

ADD_FILE = """\
diff --git a/docs/readme.md b/docs/readme.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/readme.md
@@ -0,0 +1,2 @@
+# Title
+text
"""

DELETE_FILE = """\
diff --git a/old/util.py b/old/util.py
deleted file mode 100644
index 4444444..0000000
--- a/old/util.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def f():
-    pass
"""


def _hunk(old: int, new: int, body: str) -> str:
    return f"@@ -1,{old} +1,{new} @@\n{body}"


class TestExtensionOf(unittest.TestCase):
    def test_common_extensions(self) -> None:
        self.assertEqual(extension_of("a/b/c.py"), ".py")
        self.assertEqual(extension_of("archive.tar.gz"), ".gz")

    def test_no_extension_cases(self) -> None:
        self.assertEqual(extension_of("Makefile"), "")
        self.assertEqual(extension_of(".gitignore"), "")
        self.assertEqual(extension_of("dir.d/Makefile"), "")
        self.assertEqual(extension_of("trailing."), ".")

    def test_dotfile_with_extension(self) -> None:
        self.assertEqual(extension_of(".config.yml"), ".yml")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(b"a.py")  # type: ignore[arg-type]


class TestParseHappyPaths(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        (item,) = parse_file_diffs(MODIFY)
        self.assertEqual(item.path, "src/app.py")
        self.assertEqual((item.added, item.removed), (2, 1))
        self.assertEqual(item.old_path, "src/app.py")
        self.assertEqual(item.new_path, "src/app.py")

    def test_added_file_has_no_old_path(self) -> None:
        (item,) = parse_file_diffs(ADD_FILE)
        self.assertIsNone(item.old_path)
        self.assertEqual(item.path, "docs/readme.md")
        self.assertEqual((item.added, item.removed), (2, 0))

    def test_deleted_file_uses_old_path(self) -> None:
        (item,) = parse_file_diffs(DELETE_FILE)
        self.assertIsNone(item.new_path)
        self.assertEqual(item.path, "old/util.py")
        self.assertEqual((item.added, item.removed), (0, 2))

    def test_rename_keeps_both_paths(self) -> None:
        text = (
            "diff --git a/a.txt b/b.txt\n"
            "similarity index 90%\n"
            "rename from a.txt\n"
            "rename to b.txt\n"
            "--- a/a.txt\n"
            "+++ b/b.txt\n"
            "@@ -1 +1 @@\n"
            "-x\n"
            "+y\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.old_path, item.new_path), ("a.txt", "b.txt"))
        self.assertEqual(item.path, "b.txt")

    def test_mode_only_change_counts_zero(self) -> None:
        text = (
            "diff --git a/run.sh b/run.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual(item, FileDiff("run.sh", "run.sh", 0, 0))

    def test_binary_file_counts_zero(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "index 1..2 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.path, item.added, item.removed), ("img.png", 0, 0))

    def test_plain_unified_diff_with_timestamps(self) -> None:
        text = (
            "--- left.txt\t2024-01-01 00:00:00\n"
            "+++ right.txt\t2024-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual(item.path, "right.txt")
        self.assertEqual((item.added, item.removed), (1, 1))

    def test_hunk_without_counts_defaults_to_one(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -3 +3 @@\n-old\n+new\n"
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (1, 1))

    def test_multiple_hunks_are_summed(self) -> None:
        text = (
            "--- a/m.py\n+++ b/m.py\n"
            "@@ -1,2 +1,2 @@\n-a\n+b\n c\n"
            "@@ -10,1 +10,2 @@\n z\n+w\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (2, 1))

    def test_hunk_body_may_look_like_headers(self) -> None:
        # A removed line "-- x" and added line "++ y" are body lines, not headers.
        text = "--- a/h.txt\n+++ b/h.txt\n@@ -1,1 +1,1 @@\n--- x\n+++ y\n"
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (1, 1))

    def test_empty_line_inside_hunk_is_context(self) -> None:
        text = "--- a/e\n+++ b/e\n@@ -1,2 +1,2 @@\n\n-a\n+b\n"
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (1, 1))

    def test_no_newline_marker_is_ignored(self) -> None:
        text = (
            "--- a/n\n+++ b/n\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n"
            "+a\n\\ No newline at end of file\n"
        )
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (1, 1))

    def test_crlf_line_endings(self) -> None:
        text = MODIFY.replace("\n", "\r\n")
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.added, item.removed), (2, 1))

    def test_zero_length_hunk_for_empty_new_file(self) -> None:
        text = "--- /dev/null\n+++ b/empty.txt\n@@ -0,0 +0,0 @@\n"
        (item,) = parse_file_diffs(text)
        self.assertEqual((item.path, item.added, item.removed), ("empty.txt", 0, 0))


class TestOrderingAndEmpty(unittest.TestCase):
    def test_empty_input_yields_empty_summary(self) -> None:
        summary = diff_summary("")
        self.assertEqual(summary, DiffSummary(files=(), added=0, removed=0))
        self.assertEqual(summary.by_extension(), ())

    def test_whitespace_only_input_is_empty(self) -> None:
        self.assertEqual(parse_file_diffs("\n\n  \n"), ())

    def test_files_sorted_by_path_regardless_of_input_order(self) -> None:
        text = ADD_FILE + DELETE_FILE + MODIFY
        paths = [item.path for item in parse_file_diffs(text)]
        self.assertEqual(paths, ["docs/readme.md", "old/util.py", "src/app.py"])
        self.assertEqual(paths, sorted(paths))

    def test_summary_is_deterministic(self) -> None:
        text = MODIFY + ADD_FILE
        self.assertEqual(diff_summary(text), diff_summary(text))

    def test_by_extension_totals_sorted(self) -> None:
        text = MODIFY + ADD_FILE + DELETE_FILE + (
            "diff --git a/Makefile b/Makefile\n"
            "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
        )
        summary = diff_summary(text)
        self.assertEqual(
            summary.by_extension(),
            (
                ExtensionTotals("", 1, 1, 1),
                ExtensionTotals(".md", 1, 2, 0),
                ExtensionTotals(".py", 2, 2, 3),
            ),
        )
        self.assertEqual((summary.added, summary.removed), (5, 4))

    def test_totals_match_sum_of_files(self) -> None:
        summary = diff_summary(MODIFY + DELETE_FILE)
        self.assertEqual(summary.added, sum(f.added for f in summary.files))
        self.assertEqual(summary.removed, sum(f.removed for f in summary.files))


class TestMalformedInput(unittest.TestCase):
    def assertDiffError(self, text: str) -> None:
        with self.assertRaises(DiffError):
            parse_file_diffs(text)

    def test_non_str_input_is_type_error(self) -> None:
        for bad in (None, b"diff", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                diff_summary(bad)  # type: ignore[arg-type]

    def test_unrecognized_line_rejected(self) -> None:
        self.assertDiffError("hello world\n")

    def test_hunk_before_file_header_rejected(self) -> None:
        self.assertDiffError("@@ -1 +1 @@\n-a\n+b\n")

    def test_malformed_hunk_header_rejected(self) -> None:
        self.assertDiffError("--- a/x\n+++ b/x\n@@ nonsense @@\n")

    def test_plus_without_minus_rejected(self) -> None:
        self.assertDiffError("+++ b/x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_unpaired_minus_rejected(self) -> None:
        self.assertDiffError("--- a/x\n")

    def test_truncated_hunk_rejected(self) -> None:
        self.assertDiffError("--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n")

    def test_hunk_longer_than_counts_rejected(self) -> None:
        self.assertDiffError("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_unexpected_line_inside_hunk_rejected(self) -> None:
        self.assertDiffError("--- a/x\n+++ b/x\n@@ -1 +1 @@\n?bad\n")

    def test_quoted_path_rejected(self) -> None:
        self.assertDiffError('diff --git "a/x y" "b/x y"\n')

    def test_parent_traversal_rejected(self) -> None:
        self.assertDiffError("--- a/../etc/passwd\n+++ b/../etc/passwd\n@@ -1 +1 @@\n-a\n+b\n")

    def test_absolute_path_rejected(self) -> None:
        self.assertDiffError("--- /abs/x\n+++ /abs/x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_backslash_path_rejected(self) -> None:
        self.assertDiffError("--- a/x\\y\n+++ b/x\\y\n@@ -1 +1 @@\n-a\n+b\n")

    def test_empty_path_segment_rejected(self) -> None:
        self.assertDiffError("--- a/x//y\n+++ b/x//y\n@@ -1 +1 @@\n-a\n+b\n")

    def test_both_sides_dev_null_rejected(self) -> None:
        self.assertDiffError("--- /dev/null\n+++ /dev/null\n@@ -1 +1 @@\n-a\n+b\n")

    def test_metadata_before_any_section_rejected(self) -> None:
        self.assertDiffError("index 1..2 100644\n")

    def test_git_header_without_b_side_rejected(self) -> None:
        self.assertDiffError("diff --git a/x\n")

    def test_duplicate_file_sections_rejected(self) -> None:
        self.assertDiffError(MODIFY + MODIFY)

    def test_malformed_input_raises_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(DiffError, ValueError))


class TestDataclasses(unittest.TestCase):
    def test_results_are_frozen(self) -> None:
        (item,) = parse_file_diffs(MODIFY)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.added = 99  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff_summary(MODIFY).added = 99  # type: ignore[misc]

    def test_file_diff_extension_property(self) -> None:
        (item,) = parse_file_diffs(MODIFY)
        self.assertEqual(item.extension, ".py")


if __name__ == "__main__":
    unittest.main()
