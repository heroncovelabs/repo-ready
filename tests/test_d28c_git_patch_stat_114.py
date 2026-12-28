import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_114 import (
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
@@ -1,3 +1,3 @@
 keep
-old
+new
 tail
"""

ADDED = """\
diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+one
+two
"""

DELETED = """\
diff --git a/gone.txt b/gone.txt
deleted file mode 100644
index 4444444..0000000
--- a/gone.txt
+++ /dev/null
@@ -1,3 +0,0 @@
-a
-b
-c
"""

RENAMED = """\
diff --git a/old.txt b/new.txt
similarity index 90%
rename from old.txt
rename to new.txt
index 5555555..6666666 100644
--- a/old.txt
+++ b/new.txt
@@ -1,2 +1,2 @@
 same
-x
+y
"""

COPIED = """\
diff --git a/base.txt b/copy.txt
similarity index 100%
copy from base.txt
copy to copy.txt
"""

BINARY = """\
diff --git a/logo.png b/logo.png
index 7777777..8888888 100644
Binary files a/logo.png and b/logo.png differ
"""


def stat_of(*chunks: str) -> PatchStat:
    return parse_patch_stat("".join(chunks))


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_string_has_no_files(self) -> None:
        result = parse_patch_stat("")
        self.assertEqual(result, PatchStat(files=()))
        self.assertEqual(result.files_changed, 0)
        self.assertEqual(result.total_additions, 0)
        self.assertEqual(result.total_deletions, 0)
        self.assertEqual(result.paths, ())

    def test_blank_and_whitespace_only_lines(self) -> None:
        self.assertEqual(parse_patch_stat("\n\n  \n\t\n").files, ())

    def test_single_newline(self) -> None:
        self.assertEqual(parse_patch_stat("\n").files, ())

    def test_zero_length_hunk_is_allowed(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n"
        stat = parse_patch_stat(text)
        self.assertEqual(stat.files[0].additions, 0)
        self.assertEqual(stat.files[0].deletions, 0)

    def test_hunk_counts_default_to_one(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -7 +7 @@\n-a\n+b\n"
        stat = parse_patch_stat(text)
        self.assertEqual((stat.total_additions, stat.total_deletions), (1, 1))

    def test_large_counts_are_handled_as_integers(self) -> None:
        # Huge hunk counts are plain ints; a body shorter than them is truncated.
        text = (
            "diff --git a/big b/big\n--- a/big\n+++ b/big\n"
            "@@ -1,99999999999999999999 +1,99999999999999999999 @@\n"
            "+x\n"
        )
        with self.assertRaisesRegex(PatchStatError, "hunk ends"):
            parse_patch_stat(text)


class TestHappyPaths(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        stat = stat_of(MODIFIED)
        self.assertEqual(
            stat.files,
            (
                FileStat(
                    path="src/app.py",
                    old_path="src/app.py",
                    new_path="src/app.py",
                    status="modified",
                    additions=1,
                    deletions=1,
                    binary=False,
                ),
            ),
        )

    def test_added_file(self) -> None:
        file = stat_of(ADDED).files[0]
        self.assertEqual(file.status, "added")
        self.assertIsNone(file.old_path)
        self.assertEqual(file.new_path, "new.txt")
        self.assertEqual((file.additions, file.deletions), (2, 0))

    def test_deleted_file_uses_old_path_as_primary(self) -> None:
        file = stat_of(DELETED).files[0]
        self.assertEqual(file.status, "deleted")
        self.assertEqual(file.path, "gone.txt")
        self.assertIsNone(file.new_path)
        self.assertEqual((file.additions, file.deletions), (0, 3))

    def test_rename_is_detected(self) -> None:
        file = stat_of(RENAMED).files[0]
        self.assertEqual(file.status, "renamed")
        self.assertEqual(file.old_path, "old.txt")
        self.assertEqual(file.new_path, "new.txt")
        self.assertEqual(file.path, "new.txt")
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_pure_rename_without_hunks(self) -> None:
        text = (
            "diff --git a/a.txt b/b.txt\nsimilarity index 100%\n"
            "rename from a.txt\nrename to b.txt\n"
        )
        file = stat_of(text).files[0]
        self.assertEqual((file.status, file.additions, file.deletions), ("renamed", 0, 0))

    def test_copy_is_detected(self) -> None:
        file = stat_of(COPIED).files[0]
        self.assertEqual(file.status, "copied")
        self.assertEqual((file.old_path, file.new_path), ("base.txt", "copy.txt"))

    def test_binary_file_has_no_line_counts(self) -> None:
        file = stat_of(BINARY).files[0]
        self.assertTrue(file.binary)
        self.assertEqual(file.status, "modified")
        self.assertEqual((file.additions, file.deletions), (0, 0))

    def test_git_binary_patch_payload_is_skipped(self) -> None:
        text = (
            "diff --git a/blob.bin b/blob.bin\nnew file mode 100644\n"
            "GIT binary patch\nliteral 3\nzcmV+\n\nliteral 0\nHcmV?d00001\n\n"
            "diff --git a/after.txt b/after.txt\n--- a/after.txt\n+++ b/after.txt\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        stat = parse_patch_stat(text)
        self.assertEqual(stat.paths, ("after.txt", "blob.bin"))
        self.assertTrue(stat.files[1].binary)
        self.assertEqual(stat.files[1].status, "added")

    def test_multiple_files_sorted_by_primary_path(self) -> None:
        stat = stat_of(RENAMED, DELETED, MODIFIED, COPIED)
        self.assertEqual(stat.paths, ("copy.txt", "gone.txt", "new.txt", "src/app.py"))
        self.assertEqual(stat.paths, tuple(sorted(stat.paths)))

    def test_order_of_input_does_not_change_result(self) -> None:
        forward = stat_of(MODIFIED, ADDED, DELETED)
        backward = stat_of(DELETED, ADDED, MODIFIED)
        self.assertEqual(forward, backward)

    def test_totals_sum_over_files(self) -> None:
        stat = stat_of(MODIFIED, ADDED, DELETED)
        self.assertEqual(stat.files_changed, 3)
        self.assertEqual(stat.total_additions, 1 + 2)
        self.assertEqual(stat.total_deletions, 1 + 3)

    def test_same_input_yields_equal_results(self) -> None:
        self.assertEqual(stat_of(MODIFIED, RENAMED), stat_of(MODIFIED, RENAMED))

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        text = (
            "diff --git a/t.txt b/t.txt\n--- a/t.txt\n+++ b/t.txt\n"
            "@@ -1,2 +1,2 @@\n--- removed-looking\n+++ added-looking\n"
        )
        file = stat_of(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_no_newline_marker_is_ignored(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\n--- a/n.txt\n+++ b/n.txt\n"
            "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
            "\\ No newline at end of file\n"
        )
        file = stat_of(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_empty_line_inside_hunk_counts_as_context(self) -> None:
        text = (
            "diff --git a/e.txt b/e.txt\n--- a/e.txt\n+++ b/e.txt\n"
            "@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n"
        )
        file = stat_of(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = "--- a/p.txt\n+++ b/p.txt\n@@ -1 +1 @@\n-a\n+b\n"
        file = stat_of(text).files[0]
        self.assertEqual((file.path, file.status), ("p.txt", "modified"))

    def test_plain_diff_with_two_files(self) -> None:
        text = (
            "--- a/x.txt\n+++ b/x.txt\n@@ -1 +1 @@\n-a\n+b\n"
            "--- a/y.txt\n+++ b/y.txt\n@@ -1 +0,0 @@\n-c\n"
        )
        self.assertEqual(stat_of(text).paths, ("x.txt", "y.txt"))

    def test_quoted_path_with_escapes(self) -> None:
        text = (
            'diff --git "a/tab\\there.txt" "b/tab\\there.txt"\n'
            '--- "a/tab\\there.txt"\n+++ "b/tab\\there.txt"\n@@ -1 +1 @@\n-a\n+b\n'
        )
        self.assertEqual(stat_of(text).paths, ("tab\there.txt",))

    def test_quoted_path_with_octal_utf8(self) -> None:
        text = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            '--- "a/caf\\303\\251.txt"\n+++ "b/caf\\303\\251.txt"\n@@ -1 +1 @@\n-a\n+b\n'
        )
        self.assertEqual(stat_of(text).paths, ("caf\u00e9.txt",))

    def test_path_with_spaces(self) -> None:
        text = (
            "diff --git a/my file.txt b/my file.txt\n"
            "--- a/my file.txt\n+++ b/my file.txt\t\n@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(stat_of(text).paths, ("my file.txt",))

    def test_path_with_spaces_in_binary_header(self) -> None:
        text = (
            "diff --git a/a b/c.bin b/a b/c.bin\nBinary files a/a b/c.bin and "
            "b/a b/c.bin differ\n"
        )
        self.assertEqual(stat_of(text).paths, ("a b/c.bin",))

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        text = (
            "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        )
        file = stat_of(text).files[0]
        self.assertEqual((file.status, file.additions, file.deletions), ("modified", 0, 0))

    def test_similarity_index_lines_are_accepted(self) -> None:
        text = (
            "diff --git a/s.txt b/s.txt\ndissimilarity index 60%\n"
            "--- a/s.txt\n+++ b/s.txt\n@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(stat_of(text).paths, ("s.txt",))


class TestMalformedDiffs(unittest.TestCase):
    def assert_malformed(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat(text)
        self.assertIsInstance(ctx.exception, ValueError)
        if fragment:
            self.assertIn(fragment, str(ctx.exception))

    def test_content_before_any_file_header(self) -> None:
        self.assert_malformed("@@ -1 +1 @@\n-a\n+b\n", "line 1")

    def test_unrecognized_line(self) -> None:
        self.assert_malformed("diff --git a/x b/x\nwhatever\n", "unrecognized")

    def test_malformed_hunk_header(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ nonsense @@\n", "hunk header"
        )

    def test_hunk_header_with_negative_count_rejected(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,-2 +1 @@\n", "hunk header"
        )

    def test_too_many_plus_lines(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n+a\n+b\n",
            "more + lines",
        )

    def test_too_many_minus_lines(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n-b\n+c\n",
            "more - lines",
        )

    def test_truncated_hunk(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n+b\n",
            "hunk ends",
        )

    def test_hunk_before_plus_header(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n@@ -1 +1 @@\n-a\n+b\n", "hunk before +++"
        )

    def test_plus_header_without_minus_header(self) -> None:
        self.assert_malformed("diff --git a/x b/x\n+++ b/x\n", "unexpected +++")

    def test_plain_diff_repeating_same_file_is_duplicate(self) -> None:
        one = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        self.assert_malformed(one + one, "duplicate")

    def test_header_path_disagrees_with_minus_line(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/y\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
            "disagree",
        )

    def test_paths_differ_without_rename_metadata(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/y\n--- a/x\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n",
            "without rename",
        )

    def test_rename_missing_destination(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/y\nrename from x\n", "incomplete rename"
        )

    def test_rename_missing_source(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/y\nrename to y\n", "incomplete rename"
        )

    def test_rename_to_same_path(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\nrename from x\nrename to x\n", "same path"
        )

    def test_copy_missing_destination(self) -> None:
        self.assert_malformed("diff --git a/x b/y\ncopy from x\n", "incomplete copy")

    def test_absolute_path_rejected(self) -> None:
        self.assert_malformed(
            "diff --git a/etc/passwd b/etc/passwd\n--- a//etc/passwd\n+++ b//etc/passwd\n",
            "repository-relative",
        )

    def test_parent_segment_rejected(self) -> None:
        self.assert_malformed("diff --git a/../x b/../x\n", "dot segment")

    def test_dot_segment_rejected(self) -> None:
        self.assert_malformed("diff --git a/./x b/./x\n", "dot segment")

    def test_windows_drive_path_rejected(self) -> None:
        self.assert_malformed("diff --git a/C:/x b/C:/x\n", "repository-relative")

    def test_header_without_a_prefix(self) -> None:
        self.assert_malformed("diff --git x y\n", "a/")

    def test_header_without_b_separator(self) -> None:
        self.assert_malformed("diff --git a/x\n", "b/ path")

    def test_minus_line_without_a_prefix(self) -> None:
        self.assert_malformed("--- x\n+++ b/x\n", "prefix")

    def test_unterminated_quoted_path(self) -> None:
        self.assert_malformed('diff --git "a/x b/x\n', "unterminated")

    def test_garbage_after_quoted_path(self) -> None:
        self.assert_malformed('diff --git "a/x"zz "b/x"\n', "garbage")

    def test_invalid_escape_in_quoted_path(self) -> None:
        self.assert_malformed('diff --git "a/\\q" "b/\\q"\n', "invalid escape")

    def test_dangling_escape_in_quoted_path(self) -> None:
        self.assert_malformed('diff --git "a/x\\" "b/x"\n', "garbage")

    def test_quoted_path_not_utf8(self) -> None:
        self.assert_malformed(
            'diff --git "a/\\377" "b/\\377"\n', "not UTF-8"
        )

    def test_malformed_index_line(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\nindex zz..yy\n", "malformed index"
        )

    def test_malformed_file_mode(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\nnew file mode 999\n", "file mode"
        )

    def test_hunk_line_with_bad_prefix(self) -> None:
        self.assert_malformed(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n?a\n", "invalid hunk line"
        )

    def test_duplicate_file_entries(self) -> None:
        self.assert_malformed(MODIFIED + MODIFIED, "duplicate")

    def test_file_section_without_any_path(self) -> None:
        self.assert_malformed("diff --git a/x b/x\nnew file mode 100644\n" "--- /dev/null\n+++ /dev/null\n", "no path")

    def test_deleted_file_with_additions_would_be_counted_not_rejected(self) -> None:
        # A deleted file has no new side, so every hunk line is a deletion.
        text = (
            "diff --git a/d b/d\ndeleted file mode 100644\n"
            "--- a/d\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n"
        )
        self.assertEqual(stat_of(text).files[0].deletions, 1)

    def test_error_names_line_number_not_contents(self) -> None:
        with self.assertRaises(PatchStatError) as ctx:
            parse_patch_stat("diff --git a/x b/x\nsecret-looking-line\n")
        self.assertIn("line 2", str(ctx.exception))
        self.assertNotIn("secret-looking-line", str(ctx.exception))


class TestInvalidArguments(unittest.TestCase):
    def test_none_is_not_a_patch(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_stat(None)  # type: ignore[arg-type]

    def test_bytes_is_not_a_patch(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_stat(b"diff --git a/x b/x\n")  # type: ignore[arg-type]

    def test_list_is_not_a_patch(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_stat([MODIFIED])  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Text(str):
            pass

        with self.assertRaises(TypeError):
            parse_patch_stat(Text(MODIFIED))


class TestFileStatValidation(unittest.TestCase):
    def make(self, **overrides: object) -> FileStat:
        values: dict[str, object] = {
            "path": "a",
            "old_path": "a",
            "new_path": "a",
            "status": "modified",
            "additions": 0,
            "deletions": 0,
            "binary": False,
        }
        values.update(overrides)
        return FileStat(**values)  # type: ignore[arg-type]

    def test_valid_record_is_accepted(self) -> None:
        self.assertEqual(self.make().path, "a")

    def test_unknown_status(self) -> None:
        with self.assertRaises(ValueError):
            self.make(status="unknown")

    def test_negative_additions(self) -> None:
        with self.assertRaises(ValueError):
            self.make(additions=-1)

    def test_bool_is_not_a_count(self) -> None:
        with self.assertRaises(ValueError):
            self.make(deletions=True)

    def test_float_is_not_a_count(self) -> None:
        with self.assertRaises(ValueError):
            self.make(additions=1.0)

    def test_binary_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            self.make(binary=0)

    def test_path_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            self.make(path=["a"])

    def test_old_path_must_be_str_or_none(self) -> None:
        with self.assertRaises(TypeError):
            self.make(old_path=1)

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.make().path = "b"  # type: ignore[misc]


class TestCheckAllowlist(unittest.TestCase):
    def test_exact_entry_allows_only_that_path(self) -> None:
        self.assertEqual(check_allowlist(["a.py", "b.py"], ["a.py"]), ("b.py",))

    def test_directory_prefix_entry(self) -> None:
        self.assertEqual(
            check_allowlist(["src/x.py", "srcx.py", "docs/a.md"], ["src/"]),
            ("docs/a.md", "srcx.py"),
        )

    def test_glob_entry(self) -> None:
        self.assertEqual(
            check_allowlist(["a.txt", "a.md"], ["*.txt"]), ("a.md",)
        )

    def test_glob_with_question_mark_and_bracket(self) -> None:
        self.assertEqual(
            check_allowlist(["v1.py", "v2.py", "v10.py"], ["v[12].py"]), ("v10.py",)
        )

    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertEqual(check_allowlist(["a", "b"], []), ("a", "b"))

    def test_empty_paths_allow_everything_trivially(self) -> None:
        self.assertEqual(check_allowlist([], ["a"]), ())

    def test_result_is_sorted_and_unique(self) -> None:
        self.assertEqual(
            check_allowlist(["z", "m", "z", "a"], ["none"]), ("a", "m", "z")
        )

    def test_accepts_patch_stat_paths(self) -> None:
        stat = stat_of(MODIFIED, RENAMED)
        self.assertEqual(check_allowlist(stat.paths, ["src/"]), ("new.txt",))

    def test_accepts_generators(self) -> None:
        self.assertEqual(
            check_allowlist((p for p in ["a", "b"]), (e for e in ["a"])), ("b",)
        )

    def test_path_must_be_str_even_when_allowlist_empty(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist([1], [])

    def test_path_list_inside_paths_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["a", ["b"]], ["a"])

    def test_entry_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["a"], [1])

    def test_str_is_not_an_iterable_of_paths(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist("abc", ["a"])

    def test_str_is_not_an_allowlist(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["a"], "a")

    def test_none_paths_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(None, ["a"])  # type: ignore[arg-type]

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist([""], ["a"])

    def test_absolute_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(["/etc/passwd"], ["a"])

    def test_traversing_path_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(["../outside"], ["a"])

    def test_empty_entry_rejected_even_with_no_paths(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist([], [""])

    def test_absolute_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(["a"], ["/a"])

    def test_traversing_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(["a"], ["x/../a"])

    def test_nul_entry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(["a"], ["a\x00"])


if __name__ == "__main__":
    unittest.main()
