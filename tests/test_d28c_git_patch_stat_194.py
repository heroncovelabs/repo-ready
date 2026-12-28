import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_194 import (
    STATUSES,
    FileStat,
    PatchStat,
    disallowed_paths,
    git_patch_stat,
)

MODIFY = """\
diff --git a/src/a.py b/src/a.py
index 1111111..2222222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,3 +1,4 @@
 keep
-old
+new
+more
 end
"""

ADD = """\
diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+one
+two
"""

DELETE = """\
diff --git a/gone.md b/gone.md
deleted file mode 100644
index 4444444..0000000
--- a/gone.md
+++ /dev/null
@@ -1,2 +0,0 @@
-first
-second
"""

RENAME = """\
diff --git a/old name.txt b/new name.txt
similarity index 90%
rename from old name.txt
rename to new name.txt
index 5555555..6666666 100644
--- a/old name.txt
+++ b/new name.txt
@@ -1 +1 @@
-x
+y
"""

COPY = """\
diff --git a/base.txt b/copy.txt
similarity index 100%
copy from base.txt
copy to copy.txt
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


def _stat(*sections: str) -> PatchStat:
    return git_patch_stat("".join(sections))


class TestHappyPaths(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        patch = _stat(MODIFY)
        self.assertEqual(
            patch.files,
            (FileStat("src/a.py", None, "modified", 2, 1, 1, False),),
        )
        self.assertEqual((patch.additions, patch.deletions), (2, 1))

    def test_added_file(self) -> None:
        patch = _stat(ADD)
        self.assertEqual(patch.files[0].status, "added")
        self.assertEqual(patch.files[0].path, "new.txt")
        self.assertIsNone(patch.files[0].old_path)
        self.assertEqual((patch.files[0].additions, patch.files[0].deletions), (2, 0))

    def test_deleted_file_reports_old_path(self) -> None:
        patch = _stat(DELETE)
        self.assertEqual(patch.files[0].status, "deleted")
        self.assertEqual(patch.files[0].path, "gone.md")
        self.assertEqual((patch.files[0].additions, patch.files[0].deletions), (0, 2))

    def test_rename_detected_with_spaces(self) -> None:
        patch = _stat(RENAME)
        file = patch.files[0]
        self.assertEqual(file.status, "renamed")
        self.assertEqual(file.path, "new name.txt")
        self.assertEqual(file.old_path, "old name.txt")
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_copy_detected(self) -> None:
        file = _stat(COPY).files[0]
        self.assertEqual((file.status, file.path, file.old_path), ("copied", "copy.txt", "base.txt"))
        self.assertEqual((file.additions, file.deletions, file.hunks), (0, 0, 0))

    def test_binary_file_flagged_with_zero_counts(self) -> None:
        file = _stat(BINARY).files[0]
        self.assertTrue(file.binary)
        self.assertEqual((file.additions, file.deletions), (0, 0))

    def test_mode_only_change_is_modified_with_no_hunks(self) -> None:
        file = _stat(MODE_ONLY).files[0]
        self.assertEqual((file.status, file.path, file.hunks), ("modified", "run.sh", 0))

    def test_multiple_sections_totals_sum(self) -> None:
        patch = _stat(MODIFY, ADD, DELETE)
        self.assertEqual((patch.additions, patch.deletions), (4, 3))

    def test_statuses_constant_matches_output(self) -> None:
        self.assertEqual(STATUSES, ("added", "deleted", "modified", "renamed", "copied"))

    def test_hunk_header_without_counts_defaults_to_one(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -3 +3 @@ def f():\n-a\n+b\n"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.deletions, file.hunks), (1, 1, 1))

    def test_hunk_body_lines_that_look_like_headers_are_counted_as_content(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n--- a/y\n+++ b/y\n"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_no_newline_marker_is_ignored(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n\\ No newline at end of file\n"
            "+b\n\\ No newline at end of file\n"
        )
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_empty_context_line_counts_as_context(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n\n-a\n+b\n"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_crlf_content_is_counted(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\r\n+b\r\n"
        self.assertEqual(git_patch_stat(text).files[0].additions, 1)

    def test_quoted_path_with_escapes(self) -> None:
        text = (
            'diff --git "a/tab\\there.txt" "b/tab\\there.txt"\n'
            '--- "a/tab\\there.txt"\n+++ "b/tab\\there.txt"\n@@ -1 +1 @@\n-a\n+b\n'
        )
        self.assertEqual(git_patch_stat(text).files[0].path, "tab\there.txt")

    def test_quoted_path_with_octal_utf8_escape(self) -> None:
        # "é" is UTF-8 0xC3 0xA9, which git writes as octal escapes.
        text = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            "--- a/caf\u00e9.txt\n+++ b/caf\u00e9.txt\n"
        )
        self.assertEqual(git_patch_stat(text).files[0].path, "caf\u00e9.txt")

    def test_trailing_tab_on_file_header_is_stripped(self) -> None:
        text = "diff --git a/s p.txt b/s p.txt\n--- a/s p.txt\t\n+++ b/s p.txt\t\n"
        self.assertEqual(git_patch_stat(text).files[0].path, "s p.txt")

    def test_plain_unified_diff_without_git_header_is_accepted(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.path, file.status), ("x", "modified"))

    def test_plain_unified_diff_new_file_from_dev_null(self) -> None:
        text = "--- /dev/null\n+++ b/n.txt\n@@ -0,0 +1 @@\n+z\n"
        self.assertEqual(git_patch_stat(text).files[0].status, "added")

    def test_binary_patch_body_is_skipped(self) -> None:
        text = (
            "diff --git a/b.bin b/b.bin\nGIT binary patch\nliteral 3\nzcmXabc\n\n"
            + ADD
        )
        patch = git_patch_stat(text)
        self.assertEqual([f.path for f in patch.files], ["b.bin", "new.txt"])
        self.assertTrue(patch.files[0].binary)

    def test_empty_diff_yields_empty_result(self) -> None:
        self.assertEqual(git_patch_stat(""), PatchStat((), 0, 0))

    def test_whitespace_only_lines_outside_sections_are_ignored(self) -> None:
        self.assertEqual(git_patch_stat("\n\n  \n").files, ())

    def test_zero_length_hunk_for_added_file(self) -> None:
        file = _stat(ADD).files[0]
        self.assertEqual(file.hunks, 1)

    def test_paths_property_is_sorted(self) -> None:
        patch = _stat(RENAME, MODIFY, DELETE)
        self.assertEqual(patch.paths, ("gone.md", "new name.txt", "src/a.py"))

    def test_touched_paths_include_both_sides_of_rename(self) -> None:
        file = _stat(RENAME).files[0]
        self.assertEqual(file.touched_paths(), ("new name.txt", "old name.txt"))

    def test_touched_paths_single_for_plain_file(self) -> None:
        self.assertEqual(_stat(MODIFY).files[0].touched_paths(), ("src/a.py",))


class TestDeterminism(unittest.TestCase):
    def test_same_input_gives_identical_output(self) -> None:
        text = MODIFY + ADD + DELETE + RENAME
        self.assertEqual(git_patch_stat(text), git_patch_stat(text))

    def test_output_order_independent_of_section_order(self) -> None:
        a = _stat(MODIFY, ADD, DELETE, RENAME)
        b = _stat(RENAME, DELETE, ADD, MODIFY)
        self.assertEqual(a.files, b.files)

    def test_files_sorted_by_path(self) -> None:
        patch = _stat(MODIFY, ADD)
        self.assertEqual([f.path for f in patch.files], ["new.txt", "src/a.py"])

    def test_result_is_frozen(self) -> None:
        patch = _stat(MODIFY)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            patch.additions = 99  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            patch.files[0].status = "x"  # type: ignore[misc]

    def test_files_is_tuple(self) -> None:
        self.assertIsInstance(_stat(MODIFY).files, tuple)


class TestBoundaryValues(unittest.TestCase):
    def test_large_hunk_counts(self) -> None:
        body = "".join(f"+line{i}\n" for i in range(5000))
        text = f"diff --git a/big b/big\n--- /dev/null\n+++ b/big\n@@ -0,0 +1,5000 @@\n{body}"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.status), (5000, "added"))

    def test_very_large_line_numbers_in_header(self) -> None:
        big = 10**18
        text = f"diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -{big},1 +{big},1 @@\n-a\n+b\n"
        file = git_patch_stat(text).files[0]
        self.assertEqual((file.additions, file.deletions), (1, 1))

    def test_zero_count_hunk_consumes_no_body(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -5,0 +6,0 @@\n"
        self.assertEqual(git_patch_stat(text).files[0].hunks, 1)

    def test_single_character_path(self) -> None:
        text = "diff --git a/z b/z\n--- a/z\n+++ b/z\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(git_patch_stat(text).files[0].path, "z")

    def test_hidden_file_name_with_dots_is_allowed(self) -> None:
        text = "diff --git a/.github/x..y b/.github/x..y\n--- a/.github/x..y\n+++ b/.github/x..y\n"
        self.assertEqual(git_patch_stat(text).files[0].path, ".github/x..y")


class TestMalformedInput(unittest.TestCase):
    def assertMalformed(self, text: str) -> None:
        with self.assertRaises(ValueError):
            git_patch_stat(text)

    def test_non_string_input_is_type_error(self) -> None:
        for bad in (None, b"diff", 1, ["diff"], ("x",)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                git_patch_stat(bad)  # type: ignore[arg-type]

    def test_content_before_any_header_rejected(self) -> None:
        self.assertMalformed("hello world\n" + MODIFY)

    def test_hunk_before_header_rejected(self) -> None:
        self.assertMalformed("@@ -1 +1 @@\n-a\n+b\n")

    def test_unknown_line_inside_section_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\nwhat is this\n")

    def test_truncated_hunk_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n+b\n")

    def test_hunk_with_extra_added_line_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_hunk_with_extra_removed_line_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n-b\n+c\n")

    def test_hunk_with_extra_context_line_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n a\n b\n")

    def test_combined_diff_hunk_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@@ -1 -1 +1 @@@\n-a\n+b\n")

    def test_non_numeric_hunk_header_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -a +1 @@\n")

    def test_plus_header_without_minus_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n+++ b/x\n")

    def test_header_without_a_b_prefixes_rejected(self) -> None:
        self.assertMalformed("diff --git x y\n")

    def test_header_missing_second_path_rejected(self) -> None:
        self.assertMalformed("diff --git a/x\n")

    def test_header_ambiguous_split_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/y b/z\n")

    def test_file_header_without_prefix_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- x\n+++ b/x\n")

    def test_absolute_path_rejected(self) -> None:
        self.assertMalformed("diff --git a//etc/passwd b//etc/passwd\n")

    def test_parent_escape_path_rejected(self) -> None:
        self.assertMalformed("diff --git a/../x b/../x\n")

    def test_dot_component_path_rejected(self) -> None:
        self.assertMalformed("diff --git a/./x b/./x\n")

    def test_empty_component_path_rejected(self) -> None:
        self.assertMalformed("diff --git a/x//y b/x//y\n")

    def test_unterminated_quoted_path_rejected(self) -> None:
        self.assertMalformed('diff --git "a/x b/x\n')

    def test_invalid_escape_in_quoted_path_rejected(self) -> None:
        self.assertMalformed('diff --git "a/\\q" "b/\\q"\n')

    def test_invalid_utf8_in_quoted_path_rejected(self) -> None:
        self.assertMalformed('diff --git "a/\\377" "b/\\377"\n')

    def test_truncated_octal_escape_rejected(self) -> None:
        self.assertMalformed('diff --git "a/\\30" "b/\\30"\n')

    def test_trailing_data_after_quoted_path_rejected(self) -> None:
        self.assertMalformed('diff --git "a/x" "b/x"junk\n')

    def test_rename_without_destination_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/y\nrename from x\n")

    def test_copy_without_source_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/y\ncopy to y\n")

    def test_modified_section_with_mismatched_paths_rejected(self) -> None:
        self.assertMalformed("diff --git a/x b/x\n--- a/x\n+++ b/y\n")

    def test_section_with_no_path_rejected(self) -> None:
        self.assertMalformed("--- /dev/null\n+++ /dev/null\n")

    def test_duplicate_destination_path_rejected(self) -> None:
        self.assertMalformed(MODIFY + MODIFY)

    def test_error_message_names_line_number(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 2"):
            git_patch_stat("diff --git a/x b/x\nwhat\n")


class TestDisallowedPaths(unittest.TestCase):
    def test_exact_entry_allows_file(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY), ["src/a.py"]), ())

    def test_directory_prefix_allows_nested_files(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY), ["src/"]), ())

    def test_directory_prefix_is_not_a_plain_string_prefix(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY), ["sr"]), ("src/a.py",))

    def test_directory_prefix_does_not_match_sibling_with_same_stem(self) -> None:
        patch = _stat(MODIFY)
        self.assertEqual(disallowed_paths(patch, ["src"]), ("src/a.py",))

    def test_rejected_paths_are_sorted(self) -> None:
        self.assertEqual(
            disallowed_paths(_stat(MODIFY, ADD, DELETE), ["src/a.py"]),
            ("gone.md", "new.txt"),
        )

    def test_rename_checks_both_sides(self) -> None:
        patch = _stat(RENAME)
        self.assertEqual(
            disallowed_paths(patch, ["new name.txt"]),
            ("old name.txt",),
        )

    def test_rename_allowed_when_both_sides_allowed(self) -> None:
        self.assertEqual(disallowed_paths(_stat(RENAME), ["new name.txt", "old name.txt"]), ())

    def test_copy_checks_source_side(self) -> None:
        self.assertEqual(disallowed_paths(_stat(COPY), ["copy.txt"]), ("base.txt",))

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY, ADD), []), ("new.txt", "src/a.py"))

    def test_empty_patch_has_no_rejections(self) -> None:
        self.assertEqual(disallowed_paths(_stat(), []), ())

    def test_accepts_tuple_allowlist(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY), ("src/",)), ())

    def test_allowlist_generator_is_accepted(self) -> None:
        self.assertEqual(disallowed_paths(_stat(MODIFY), (e for e in ["src/"])), ())

    def test_allowlist_must_not_be_none(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(_stat(MODIFY), None)  # type: ignore[arg-type]

    def test_allowlist_must_not_be_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(_stat(MODIFY), "src/a.py")  # type: ignore[arg-type]

    def test_allowlist_must_not_be_bytes(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(_stat(MODIFY), b"src/")  # type: ignore[arg-type]

    def test_allowlist_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(_stat(MODIFY), 5)  # type: ignore[arg-type]

    def test_allowlist_entries_must_be_str(self) -> None:
        for bad in (None, 1, b"src/", ["src/"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                disallowed_paths(_stat(MODIFY), [bad])  # type: ignore[list-item]

    def test_allowlist_entry_must_be_relative(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(MODIFY), ["/src/a.py"])

    def test_allowlist_entry_must_not_escape(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(MODIFY), ["../src/"])

    def test_allowlist_entry_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(MODIFY), [""])

    def test_allowlist_entry_bare_slash_rejected(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(MODIFY), ["/"])

    def test_allowlist_entry_with_null_byte_rejected(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(MODIFY), ["src\x00/"])

    def test_patch_must_be_patchstat(self) -> None:
        for bad in (None, "diff --git a/x b/x\n", [MODIFY]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                disallowed_paths(bad, ["src/"])  # type: ignore[arg-type]

    def test_invalid_entry_rejected_even_when_no_files_touched(self) -> None:
        with self.assertRaises(ValueError):
            disallowed_paths(_stat(), ["/abs"])

    def test_result_is_tuple_of_str(self) -> None:
        result = disallowed_paths(_stat(MODIFY), [])
        self.assertIsInstance(result, tuple)
        self.assertTrue(all(isinstance(p, str) for p in result))


class TestTypes(unittest.TestCase):
    def test_file_stat_fields(self) -> None:
        names = [f.name for f in dataclasses.fields(FileStat)]
        self.assertEqual(
            names, ["path", "old_path", "status", "additions", "deletions", "hunks", "binary"]
        )

    def test_patch_stat_fields(self) -> None:
        names = [f.name for f in dataclasses.fields(PatchStat)]
        self.assertEqual(names, ["files", "additions", "deletions"])

    def test_counts_are_ints(self) -> None:
        patch = _stat(MODIFY, DELETE)
        for file in patch.files:
            self.assertIs(type(file.additions), int)
            self.assertIs(type(file.deletions), int)
        self.assertIs(type(patch.additions), int)


if __name__ == "__main__":
    unittest.main()
