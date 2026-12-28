import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_104 import (
    STATUSES,
    FileStat,
    PatchFormatError,
    PatchStat,
    disallowed_paths,
    is_path_allowed,
    parse_git_patch,
)

MODIFIED = (
    "diff --git a/src/a.py b/src/a.py\n"
    "index 1111..2222 100644\n"
    "--- a/src/a.py\n"
    "+++ b/src/a.py\n"
    "@@ -1,3 +1,4 @@\n"
    " x\n"
    "-y\n"
    "+z\n"
    "+w\n"
    " end\n"
)


class TestHappyPaths(unittest.TestCase):
    def test_empty_text_yields_no_files(self) -> None:
        stat = parse_git_patch("")
        self.assertEqual(stat, PatchStat(files=()))
        self.assertEqual((stat.total_additions, stat.total_deletions), (0, 0))
        self.assertEqual(stat.paths, ())

    def test_preamble_without_files_is_ignored(self) -> None:
        self.assertEqual(parse_git_patch("Subject: hello\n\nbody text\n").files, ())

    def test_modified_file_counts_additions_and_deletions(self) -> None:
        stat = parse_git_patch(MODIFIED)
        self.assertEqual(
            stat.files,
            (FileStat(path="src/a.py", status="modified", additions=2, deletions=1),),
        )

    def test_added_file_from_dev_null(self) -> None:
        text = (
            "diff --git a/new.txt b/new.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.txt\n"
            "@@ -0,0 +1,2 @@\n"
            "+one\n"
            "+two\n"
        )
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions), ("new.txt", "added", 2, 0))

    def test_deleted_file_reports_old_path(self) -> None:
        text = (
            "diff --git a/gone.py b/gone.py\n"
            "deleted file mode 100644\n"
            "--- a/gone.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-1\n"
            "-2\n"
        )
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions), ("gone.py", "deleted", 0, 2))

    def test_rename_detection_with_similarity(self) -> None:
        text = (
            "diff --git a/old.py b/new.py\n"
            "similarity index 90%\n"
            "rename from old.py\n"
            "rename to new.py\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (item,) = parse_git_patch(text).files
        self.assertEqual(item.status, "renamed")
        self.assertTrue(item.is_rename)
        self.assertEqual(item.path, "new.py")
        self.assertEqual(item.old_path, "old.py")
        self.assertEqual(item.similarity, 90)
        self.assertEqual(item.touched_paths, ("new.py", "old.py"))
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_pure_rename_without_hunks(self) -> None:
        text = "diff --git a/a b/b\nsimilarity index 100%\nrename from a\nrename to b\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.path, item.old_path, item.similarity), ("b", "a", 100))
        self.assertEqual((item.additions, item.deletions), (0, 0))

    def test_copy_is_not_a_rename(self) -> None:
        text = "diff --git a/a.py b/b.py\nsimilarity index 80%\ncopy from a.py\ncopy to b.py\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual(item.status, "copied")
        self.assertFalse(item.is_rename)
        self.assertEqual(item.old_path, "a.py")

    def test_binary_file_has_zero_counts(self) -> None:
        text = "diff --git a/img.png b/img.png\nBinary files a/img.png and b/img.png differ\n"
        (item,) = parse_git_patch(text).files
        self.assertTrue(item.binary)
        self.assertEqual((item.additions, item.deletions), (0, 0))

    def test_git_binary_patch_marks_binary(self) -> None:
        text = "diff --git a/x.bin b/x.bin\nGIT binary patch\nliteral 0\n"
        (item,) = parse_git_patch(text).files
        self.assertTrue(item.binary)

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        text = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.status, item.additions, item.deletions), ("modified", 0, 0))

    def test_quoted_path_is_unescaped(self) -> None:
        text = (
            'diff --git "a/t\\tab.txt" "b/t\\tab.txt"\n'
            "new file mode 100644\n"
            "--- /dev/null\n"
            '+++ "b/t\\tab.txt"\n'
            "@@ -0,0 +1 @@\n"
            "+hi\n"
        )
        (item,) = parse_git_patch(text).files
        self.assertEqual(item.path, "t\tab.txt")

    def test_quoted_octal_utf8_path_is_decoded(self) -> None:
        text = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            '--- "a/caf\\303\\251.txt"\n'
            '+++ "b/caf\\303\\251.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        (item,) = parse_git_patch(text).files
        self.assertEqual(item.path, "caf\u00e9.txt")

    def test_path_with_spaces_unquoted(self) -> None:
        text = "diff --git a/my file.txt b/my file.txt\n--- a/my file.txt\n+++ b/my file.txt\n@@ -1 +1 @@\n-a\n+b\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual(item.path, "my file.txt")

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = "--- a/p.py\t2024-01-01 00:00:00\n+++ b/p.py\t2024-01-02 00:00:00\n@@ -1 +1,2 @@\n-a\n+b\n+c\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.path, item.status, item.additions, item.deletions), ("p.py", "modified", 2, 1))

    def test_multiple_files_in_one_patch(self) -> None:
        stat = parse_git_patch(MODIFIED + "diff --git a/b.txt b/b.txt\n--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-q\n+r\n")
        self.assertEqual(stat.paths, ("b.txt", "src/a.py"))
        self.assertEqual((stat.total_additions, stat.total_deletions), (3, 2))

    def test_hunk_header_without_counts_defaults_to_one(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_no_newline_marker_is_not_counted(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_removed_line_starting_with_dashes_counts_as_deletion(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1 @@\n--- old heading\n-x\n+y\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.additions, item.deletions), (1, 2))

    def test_blank_line_inside_hunk_is_context(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n\n-x\n+y\n"
        (item,) = parse_git_patch(text).files
        self.assertEqual((item.additions, item.deletions), (1, 1))

    def test_header_after_hunk_is_not_swallowed(self) -> None:
        text = (
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n"
            "diff --git a/b b/b\nnew file mode 100644\n--- /dev/null\n+++ b/b\n@@ -0,0 +1 @@\n+c\n"
        )
        stat = parse_git_patch(text)
        self.assertEqual([(f.path, f.status) for f in stat.files], [("a", "modified"), ("b", "added")])


class TestOrdering(unittest.TestCase):
    def test_files_sorted_by_path_regardless_of_input_order(self) -> None:
        blocks = [
            "diff --git a/z b/z\n--- a/z\n+++ b/z\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/m b/m\n--- a/m\n+++ b/m\n@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n",
        ]
        self.assertEqual(parse_git_patch("".join(blocks)).paths, ("a", "m", "z"))

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_git_patch(MODIFIED), parse_git_patch(MODIFIED))

    def test_duplicate_paths_sorted_by_old_path(self) -> None:
        text = (
            "diff --git a/y b/t\nsimilarity index 90%\nrename from y\nrename to t\n"
            "diff --git a/x b/t\nsimilarity index 90%\nrename from x\nrename to t\n"
        )
        stat = parse_git_patch(text)
        self.assertEqual([f.old_path for f in stat.files], ["x", "y"])
        self.assertEqual(stat.paths, ("t",))

    def test_totals_sum_all_records(self) -> None:
        stat = parse_git_patch(MODIFIED + MODIFIED.replace("src/a.py", "src/b.py"))
        self.assertEqual((stat.total_additions, stat.total_deletions), (4, 2))


class TestMalformedInput(unittest.TestCase):
    def test_non_string_text_is_type_error(self) -> None:
        for bad in (None, b"diff --git a/a b/a\n", ["x"], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_git_patch(bad)  # type: ignore[arg-type]

    def test_truncated_hunk_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,3 +1,3 @@\n-x\n+y\n"
        with self.assertRaisesRegex(PatchFormatError, "ends inside a hunk"):
            parse_git_patch(text)

    def test_hunk_line_after_hunk_end_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y\n+z\n"
        with self.assertRaisesRegex(PatchFormatError, "outside any hunk"):
            parse_git_patch(text)

    def test_hunk_with_too_many_lines_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1 @@\n-x\n+y\n+z\n"
        with self.assertRaisesRegex(PatchFormatError, "more lines"):
            parse_git_patch(text)

    def test_malformed_hunk_header_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ nonsense @@\n"
        with self.assertRaisesRegex(PatchFormatError, "malformed hunk header"):
            parse_git_patch(text)

    def test_hunk_before_any_file_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "before any file header"):
            parse_git_patch("@@ -1 +1 @@\n-a\n+b\n")

    def test_unexpected_line_inside_hunk_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n-x\nzzz\n"
        with self.assertRaisesRegex(PatchFormatError, "unexpected hunk line"):
            parse_git_patch(text)

    def test_unterminated_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "unterminated"):
            parse_git_patch('diff --git "a/x b/x\n')

    def test_invalid_escape_in_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "invalid escape"):
            parse_git_patch('diff --git "a/\\q" "b/\\q"\n')

    def test_octal_escape_out_of_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "out of range"):
            parse_git_patch('diff --git "a/\\777" "b/\\777"\n')

    def test_non_utf8_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "UTF-8"):
            parse_git_patch('diff --git "a/\\377" "b/\\377"\n')

    def test_dangling_backslash_in_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "malformed|dangling|unterminated"):
            parse_git_patch('diff --git "a/x\\" "b/x"\n')

    def test_malformed_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "malformed diff header"):
            parse_git_patch("diff --git onlyone\n")

    def test_malformed_similarity_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "similarity"):
            parse_git_patch("diff --git a/a b/b\nsimilarity index abc\nrename from a\nrename to b\n")

    def test_similarity_above_100_is_rejected(self) -> None:
        with self.assertRaisesRegex(PatchFormatError, "above 100"):
            parse_git_patch("diff --git a/a b/b\nsimilarity index 101%\nrename from a\nrename to b\n")

    def test_absolute_path_in_header_is_rejected(self) -> None:
        text = "diff --git a//etc/passwd b//etc/passwd\n--- a//etc/passwd\n+++ b//etc/passwd\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PatchFormatError):
            parse_git_patch(text)

    def test_parent_traversal_in_header_is_rejected(self) -> None:
        text = "diff --git a/../x b/../x\n--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaisesRegex(PatchFormatError, "normalised"):
            parse_git_patch(text)

    def test_windows_drive_path_is_rejected(self) -> None:
        text = "diff --git a/C:x b/C:x\n--- a/C:x\n+++ b/C:x\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaisesRegex(PatchFormatError, "relative"):
            parse_git_patch(text)


class TestValueObjects(unittest.TestCase):
    def test_statuses_constant(self) -> None:
        self.assertEqual(STATUSES, ("added", "deleted", "modified", "renamed", "copied"))

    def test_file_stat_is_frozen(self) -> None:
        item = FileStat(path="a", status="modified")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.path = "b"  # type: ignore[misc]

    def test_unknown_status_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", status="changed")  # type: ignore[arg-type]

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path=["a"], status="modified")  # type: ignore[arg-type]

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(PatchFormatError):
            FileStat(path="", status="modified")

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(PatchFormatError):
            FileStat(path="/etc/x", status="modified")

    def test_dot_dot_path_is_rejected(self) -> None:
        with self.assertRaises(PatchFormatError):
            FileStat(path="a/../b", status="modified")

    def test_nul_in_path_is_rejected(self) -> None:
        with self.assertRaises(PatchFormatError):
            FileStat(path="a\x00b", status="modified")

    def test_negative_count_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", status="modified", additions=-1)

    def test_float_count_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status="modified", deletions=1.0)  # type: ignore[arg-type]

    def test_bool_count_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status="modified", additions=True)  # type: ignore[arg-type]

    def test_rename_requires_old_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="b", status="renamed")

    def test_modified_cannot_have_different_old_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="b", status="modified", old_path="a")

    def test_similarity_must_be_int_in_range(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="b", status="renamed", old_path="a", similarity=50.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FileStat(path="b", status="renamed", old_path="a", similarity=101)

    def test_binary_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status="modified", binary=1)  # type: ignore[arg-type]

    def test_patch_stat_rejects_non_tuple_and_foreign_items(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(files=[FileStat(path="a", status="modified")])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            PatchStat(files=("a",))  # type: ignore[arg-type]


class TestAllowlist(unittest.TestCase):
    def test_exact_file_match(self) -> None:
        self.assertTrue(is_path_allowed("src/a.py", ["src/a.py"]))

    def test_directory_with_and_without_slash(self) -> None:
        self.assertTrue(is_path_allowed("src/deep/a.py", ["src"]))
        self.assertTrue(is_path_allowed("src/deep/a.py", ["src/"]))

    def test_sibling_with_same_prefix_is_not_allowed(self) -> None:
        self.assertFalse(is_path_allowed("src2/a.py", ["src"]))

    def test_glob_pattern(self) -> None:
        self.assertTrue(is_path_allowed("tests/test_x.py", ["tests/test_*.py"]))
        self.assertFalse(is_path_allowed("tests/conftest.txt", ["tests/test_*.py"]))

    def test_match_is_case_sensitive(self) -> None:
        self.assertFalse(is_path_allowed("SRC/a.py", ["src"]))

    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertFalse(is_path_allowed("a.py", []))

    def test_unsafe_path_is_rejected_by_check(self) -> None:
        with self.assertRaises(PatchFormatError):
            is_path_allowed("../a.py", ["src"])

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed(None, ["src"])  # type: ignore[arg-type]

    def test_allowlist_must_not_be_a_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("src", "src")  # type: ignore[arg-type]

    def test_allowlist_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("src", None)  # type: ignore[arg-type]

    def test_allowlist_entries_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("src", [["src"]])  # type: ignore[list-item]

    def test_empty_allowlist_entry_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            is_path_allowed("src", [""])
        with self.assertRaises(ValueError):
            is_path_allowed("src", ["   "])

    def test_absolute_allowlist_entry_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            is_path_allowed("src", ["/src"])

    def test_traversal_allowlist_entry_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            is_path_allowed("src", ["src/../x"])


class TestDisallowedPaths(unittest.TestCase):
    def test_reports_only_paths_outside_allowlist(self) -> None:
        stat = parse_git_patch(
            MODIFIED + "diff --git a/docs/x.md b/docs/x.md\n--- a/docs/x.md\n+++ b/docs/x.md\n@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(disallowed_paths(stat, ["src"]), ("docs/x.md",))

    def test_empty_when_everything_allowed(self) -> None:
        self.assertEqual(disallowed_paths(parse_git_patch(MODIFIED), ["src/a.py"]), ())

    def test_renaming_out_of_allowed_directory_is_reported(self) -> None:
        text = "diff --git a/src/a.py b/docs/a.py\nsimilarity index 95%\nrename from src/a.py\nrename to docs/a.py\n"
        stat = parse_git_patch(text)
        self.assertEqual(disallowed_paths(stat, ["src"]), ("docs/a.py",))
        self.assertEqual(disallowed_paths(stat, ["docs"]), ("src/a.py",))

    def test_deleted_file_is_checked(self) -> None:
        text = "diff --git a/secret/k b/secret/k\ndeleted file mode 100644\n--- a/secret/k\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n"
        self.assertEqual(disallowed_paths(parse_git_patch(text), ["src"]), ("secret/k",))

    def test_output_is_sorted_and_unique(self) -> None:
        stat = parse_git_patch(
            "diff --git a/z b/z\n--- a/z\n+++ b/z\n@@ -1 +1 @@\n-a\n+b\n"
            "diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -1 +1 @@\n-a\n+b\n"
            "diff --git a/b b/b\n--- a/b\n+++ b/b\n@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(disallowed_paths(stat, []), ("b", "z"))

    def test_rejects_non_patch_stat(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(["a"], ["src"])  # type: ignore[arg-type]

    def test_rejects_invalid_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(PatchStat(), "src")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
