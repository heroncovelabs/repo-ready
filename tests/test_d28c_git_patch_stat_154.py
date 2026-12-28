import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_154 import (
    AllowlistResult,
    FileStat,
    PatchParseError,
    PatchStat,
    PatchStatError,
    check_allowlist,
    parse_patch,
)


def modify(path: str, body: list[str]) -> str:
    """Build a git-style modified-file section with one hunk of ``body``."""
    old = sum(1 for line in body if line[:1] in (" ", "-"))
    new = sum(1 for line in body if line[:1] in (" ", "+"))
    header = [
        f"diff --git a/{path} b/{path}",
        "index 1111111..2222222 100644",
        f"--- a/{path}",
        f"+++ b/{path}",
        f"@@ -1,{old} +1,{new} @@",
    ]
    return "\n".join(header + body) + "\n"


def added(path: str, body: list[str]) -> str:
    header = [
        f"diff --git a/{path} b/{path}",
        "new file mode 100644",
        "index 0000000..2222222",
        "--- /dev/null",
        f"+++ b/{path}",
        f"@@ -0,0 +1,{len(body)} @@",
    ]
    return "\n".join(header + ["+" + line for line in body]) + "\n"


def deleted(path: str, body: list[str]) -> str:
    header = [
        f"diff --git a/{path} b/{path}",
        "deleted file mode 100644",
        "index 1111111..0000000",
        f"--- a/{path}",
        "+++ /dev/null",
        f"@@ -1,{len(body)} +0,0 @@",
    ]
    return "\n".join(header + ["-" + line for line in body]) + "\n"


class TestEmptyAndTypes(unittest.TestCase):
    def test_empty_text_gives_empty_patch(self) -> None:
        result = parse_patch("")
        self.assertEqual(result, PatchStat(files=()))
        self.assertEqual(result.total_additions, 0)
        self.assertEqual(result.total_deletions, 0)
        self.assertEqual(result.paths, ())

    def test_blank_lines_only_gives_empty_patch(self) -> None:
        self.assertEqual(parse_patch("\n\n\n").files, ())

    def test_bytes_input_is_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch(b"diff --git a/x b/x\n")  # type: ignore[arg-type]

    def test_none_input_is_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch(None)  # type: ignore[arg-type]

    def test_list_input_is_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch([modify("a.txt", ["+x"])])  # type: ignore[arg-type]


class TestCounts(unittest.TestCase):
    def test_modified_file_counts_additions_and_deletions(self) -> None:
        text = modify("a.py", [" keep", "-old", "+new", "+extra"])
        result = parse_patch(text)
        self.assertEqual(
            result.files,
            (FileStat(path="a.py", status="modified", additions=2, deletions=1),),
        )

    def test_added_file_counts_all_lines_as_additions(self) -> None:
        result = parse_patch(added("new.txt", ["one", "two", "three"]))
        self.assertEqual(result.files[0].status, "added")
        self.assertEqual(result.files[0].additions, 3)
        self.assertEqual(result.files[0].deletions, 0)
        self.assertIsNone(result.files[0].old_path)

    def test_deleted_file_counts_all_lines_as_deletions(self) -> None:
        result = parse_patch(deleted("gone.txt", ["a", "b"]))
        self.assertEqual(result.files[0].status, "deleted")
        self.assertEqual(result.files[0].deletions, 2)
        self.assertEqual(result.files[0].additions, 0)

    def test_multiple_hunks_are_summed(self) -> None:
        text = "\n".join(
            [
                "diff --git a/m.txt b/m.txt",
                "index 1..2 100644",
                "--- a/m.txt",
                "+++ b/m.txt",
                "@@ -1,2 +1,2 @@",
                " ctx",
                "-a",
                "+b",
                "@@ -10,1 +10,2 @@",
                "-c",
                "+d",
                "+e",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.additions, stat.deletions), (3, 2))

    def test_hunk_header_without_counts_defaults_to_one(self) -> None:
        text = "\n".join(
            [
                "diff --git a/one.txt b/one.txt",
                "--- a/one.txt",
                "+++ b/one.txt",
                "@@ -1 +1 @@",
                "-x",
                "+y",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_zero_length_hunk_side_is_accepted(self) -> None:
        text = added("zero.txt", ["only"])
        self.assertEqual(parse_patch(text).files[0].additions, 1)

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        # Inside a hunk "+++" and "---" are ordinary content lines.
        text = "\n".join(
            [
                "diff --git a/h.txt b/h.txt",
                "--- a/h.txt",
                "+++ b/h.txt",
                "@@ -1,2 +1,2 @@",
                "--- not a header",
                "+++ not a header either",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_no_newline_marker_is_not_counted(self) -> None:
        text = "\n".join(
            [
                "diff --git a/n.txt b/n.txt",
                "--- a/n.txt",
                "+++ b/n.txt",
                "@@ -1 +1 @@",
                "-old",
                "\\ No newline at end of file",
                "+new",
                "\\ No newline at end of file",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_empty_line_inside_hunk_is_context(self) -> None:
        text = "\n".join(
            [
                "diff --git a/e.txt b/e.txt",
                "--- a/e.txt",
                "+++ b/e.txt",
                "@@ -1,3 +1,3 @@",
                " top",
                "",
                "-bottom",
                "+BOTTOM",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_totals_sum_over_files(self) -> None:
        text = modify("a.txt", ["+1", "+2"]) + deleted("b.txt", ["x"])
        result = parse_patch(text)
        self.assertEqual(result.total_additions, 2)
        self.assertEqual(result.total_deletions, 1)


class TestRenamesAndCopies(unittest.TestCase):
    def test_pure_rename_has_no_hunks(self) -> None:
        text = "\n".join(
            [
                "diff --git a/old.txt b/new.txt",
                "similarity index 100%",
                "rename from old.txt",
                "rename to new.txt",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "renamed")
        self.assertTrue(stat.is_rename)
        self.assertEqual(stat.path, "new.txt")
        self.assertEqual(stat.old_path, "old.txt")
        self.assertEqual(stat.similarity, 100)
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_rename_with_edits_reports_counts(self) -> None:
        text = "\n".join(
            [
                "diff --git a/src/a.py b/src/b.py",
                "similarity index 80%",
                "rename from src/a.py",
                "rename to src/b.py",
                "index 1..2 100644",
                "--- a/src/a.py",
                "+++ b/src/b.py",
                "@@ -1,2 +1,2 @@",
                "-x",
                "+y",
                " z",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "renamed")
        self.assertEqual((stat.additions, stat.deletions), (1, 1))
        self.assertEqual(stat.touched_paths, ("src/a.py", "src/b.py"))

    def test_copy_is_reported_with_source_path(self) -> None:
        text = "\n".join(
            [
                "diff --git a/base.txt b/clone.txt",
                "similarity index 100%",
                "copy from base.txt",
                "copy to clone.txt",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "copied")
        self.assertFalse(stat.is_rename)
        self.assertEqual(stat.old_path, "base.txt")

    def test_rename_from_without_to_is_rejected(self) -> None:
        text = "diff --git a/a b/b\nrename from a\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_copy_to_without_from_is_rejected(self) -> None:
        text = "diff --git a/a b/b\ncopy to b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_rename_plus_new_file_mode_is_rejected(self) -> None:
        text = "\n".join(
            [
                "diff --git a/a b/b",
                "new file mode 100644",
                "rename from a",
                "rename to b",
                "",
            ]
        )
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_similarity_over_100_is_rejected(self) -> None:
        text = "\n".join(
            ["diff --git a/a b/b", "similarity index 101%", "rename from a", "rename to b", ""]
        )
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_dissimilarity_index_is_accepted_and_ignored(self) -> None:
        text = "\n".join(
            ["diff --git a/a b/b", "dissimilarity index 40%", "rename from a", "rename to b", ""]
        )
        self.assertIsNone(parse_patch(text).files[0].similarity)


class TestSpecialFiles(unittest.TestCase):
    def test_binary_file_has_zero_counts(self) -> None:
        text = "\n".join(
            [
                "diff --git a/img.png b/img.png",
                "new file mode 100644",
                "index 0000000..1111111",
                "Binary files /dev/null and b/img.png differ",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "added")
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_git_binary_patch_body_is_skipped(self) -> None:
        text = "\n".join(
            [
                "diff --git a/blob.bin b/blob.bin",
                "index 1..2 100644",
                "GIT binary patch",
                "literal 3",
                "zcmV+ not-real-base85 data",
                "",
                "literal 0",
                "",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "modified")
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        text = "\n".join(
            [
                "diff --git a/run.sh b/run.sh",
                "old mode 100644",
                "new mode 100755",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "modified")
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_empty_file_added_with_no_hunks(self) -> None:
        text = "diff --git a/empty.txt b/empty.txt\nnew file mode 100644\nindex 0000000..e69de29\n"
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.status, "added")
        self.assertEqual(stat.path, "empty.txt")

    def test_timestamp_after_tab_in_file_header_is_ignored(self) -> None:
        text = "\n".join(
            [
                "--- a/t.txt\t2024-01-01 00:00:00",
                "+++ b/t.txt\t2024-01-02 00:00:00",
                "@@ -1 +1 @@",
                "-a",
                "+b",
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual(stat.path, "t.txt")
        self.assertEqual((stat.additions, stat.deletions), (1, 1))

    def test_plain_file_header_without_git_line_is_accepted(self) -> None:
        text = "--- a/p.txt\n+++ b/p.txt\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(parse_patch(text).paths, ("p.txt",))


class TestPathsAndQuoting(unittest.TestCase):
    def test_space_in_unchanged_name_is_split_correctly(self) -> None:
        text = modify("dir with space/a b.txt", ["+x"])
        self.assertEqual(parse_patch(text).paths, ("dir with space/a b.txt",))

    def test_quoted_header_with_octal_utf8_escape(self) -> None:
        # \303\274 is UTF-8 for u-umlaut, as git emits for non-ASCII names.
        text = "\n".join(
            [
                'diff --git "a/\\303\\274ni.txt" "b/\\303\\274ni.txt"',
                "new file mode 100644",
                "--- /dev/null",
                '+++ "b/\\303\\274ni.txt"',
                "@@ -0,0 +1 @@",
                "+x",
                "",
            ]
        )
        self.assertEqual(parse_patch(text).paths, ("\u00fcni.txt",))

    def test_quoted_header_with_tab_and_quote_escapes(self) -> None:
        text = 'diff --git "a/t\\tq\\"" "b/t\\tq\\""\nnew file mode 100644\n'
        self.assertEqual(parse_patch(text).paths, ('t\tq"',))

    def test_quoted_rename_paths(self) -> None:
        text = "\n".join(
            [
                'diff --git "a/old\\tname" "b/new name"',
                "similarity index 100%",
                'rename from "old\\tname"',
                'rename to "new name"',
                "",
            ]
        )
        stat = parse_patch(text).files[0]
        self.assertEqual((stat.old_path, stat.path), ("old\tname", "new name"))

    def test_unterminated_quote_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/x b/x\n')

    def test_unknown_escape_in_quote_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/\\q" "b/\\q"\n')

    def test_short_octal_escape_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/\\30" "b/\\30"\n')

    def test_octal_escape_above_byte_range_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/\\777" "b/\\777"\n')

    def test_invalid_utf8_in_quoted_path_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/\\377" "b/\\377"\n')

    def test_missing_a_prefix_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git x/a.txt b/a.txt\n")

    def test_file_header_without_b_prefix_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("--- a/a.txt\n+++ a.txt\n@@ -1 +1 @@\n-x\n+y\n")

    def test_parent_directory_segment_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(modify("../escape.txt", ["+x"]))

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("--- /abs/a.txt\n+++ b//abs/a.txt\n@@ -1 +1 @@\n-x\n+y\n")

    def test_empty_path_segment_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git a/ b/\n")

    def test_path_with_nul_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/x\\000y" "b/x\\000y"\n')

    def test_ambiguous_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git a/x b/y b/z\n")


class TestMalformedInput(unittest.TestCase):
    def test_hunk_before_file_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("@@ -1 +1 @@\n-x\n+y\n")

    def test_malformed_hunk_header_is_rejected(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ nonsense @@\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_more_lines_than_header_declares_is_rejected(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_truncated_hunk_is_rejected(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_invalid_hunk_line_prefix_is_rejected(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n?bad\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_plus_header_without_minus_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("+++ b/x\n")

    def test_minus_header_without_plus_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("--- a/x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_unexpected_top_level_text_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("hello world\n")

    def test_unexpected_metadata_after_file_header_is_rejected(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\nindex 1..2\n+++ b/x\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_misplaced_backslash_marker_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("\\ No newline at end of file\n")

    def test_paths_differing_without_rename_are_rejected(self) -> None:
        text = "diff --git a/x b/y\n--- a/x\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_git_header_paths_differing_without_rename_are_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git a/x b/y\nold mode 100644\nnew mode 100755\n")

    def test_new_and_deleted_flags_together_are_rejected(self) -> None:
        text = "diff --git a/x b/x\nnew file mode 100644\ndeleted file mode 100644\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_new_file_flag_on_modified_header_is_rejected(self) -> None:
        text = "diff --git a/x b/x\nnew file mode 100644\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_deleted_flag_on_added_header_is_rejected(self) -> None:
        text = "diff --git a/x b/x\ndeleted file mode 100644\n--- /dev/null\n+++ b/x\n@@ -0,0 +1 @@\n+a\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_malformed_mode_line_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git a/x b/x\nnew file mode 999\n")

    def test_file_header_with_both_sides_null_is_rejected(self) -> None:
        text = "--- /dev/null\n+++ /dev/null\n@@ -0,0 +0,0 @@\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_duplicate_file_record_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(modify("dup.txt", ["+a"]) + modify("dup.txt", ["+b"]))

    def test_error_message_names_the_line(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ nope @@\n"
        with self.assertRaisesRegex(PatchParseError, "line 4"):
            parse_patch(text)

    def test_parse_errors_are_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            parse_patch("junk\n")


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_files_sorted_by_path_regardless_of_input_order(self) -> None:
        text = modify("z.txt", ["+1"]) + modify("a.txt", ["+2"]) + added("m/b.txt", ["3"])
        self.assertEqual(parse_patch(text).paths, ("a.txt", "m/b.txt", "z.txt"))

    def test_same_input_gives_equal_output(self) -> None:
        text = modify("a.txt", ["+1", "-2"]) + deleted("b.txt", ["x"])
        self.assertEqual(parse_patch(text), parse_patch(text))

    def test_reordered_sections_give_equal_output(self) -> None:
        first = modify("a.txt", ["+1"])
        second = deleted("b.txt", ["x"])
        self.assertEqual(parse_patch(first + second), parse_patch(second + first))

    def test_result_is_frozen(self) -> None:
        stat = parse_patch(modify("a.txt", ["+1"])).files[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            stat.additions = 9  # type: ignore[misc]


class TestFileStatValidation(unittest.TestCase):
    def test_valid_modified_record(self) -> None:
        stat = FileStat(path="a/b.txt", status="modified", additions=1, deletions=2)
        self.assertEqual(stat.touched_paths, ("a/b.txt",))

    def test_bool_additions_are_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status="modified", additions=True)  # type: ignore[arg-type]

    def test_float_deletions_are_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status="modified", deletions=1.0)  # type: ignore[arg-type]

    def test_negative_additions_are_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="modified", additions=-1)

    def test_huge_counts_are_accepted_without_overflow(self) -> None:
        big = 10**30
        stat = FileStat(path="a", status="modified", additions=big)
        self.assertEqual(stat.additions, big)

    def test_unknown_status_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="changed")  # type: ignore[arg-type]

    def test_non_string_status_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status=["modified"])  # type: ignore[arg-type]

    def test_non_string_path_is_rejected_as_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path=["a"], status="modified")  # type: ignore[arg-type]

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="", status="modified")

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="/etc/passwd", status="modified")

    def test_escaping_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a/../../b", status="modified")

    def test_nul_in_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a\x00b", status="modified")

    def test_newline_in_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a\nb", status="modified")

    def test_renamed_without_old_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="b", status="renamed")

    def test_rename_to_same_path_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="renamed", old_path="a")

    def test_old_path_on_modified_file_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="b", status="modified", old_path="a")

    def test_similarity_out_of_range_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="b", status="renamed", old_path="a", similarity=101)

    def test_similarity_on_modified_file_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="modified", similarity=50)

    def test_added_file_with_deletions_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="added", deletions=1)

    def test_deleted_file_with_additions_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="deleted", additions=1)

    def test_is_rename_only_for_renamed(self) -> None:
        self.assertFalse(FileStat(path="c", status="copied", old_path="a").is_rename)
        self.assertTrue(FileStat(path="c", status="renamed", old_path="a").is_rename)


class TestPatchStatValidation(unittest.TestCase):
    def test_list_of_files_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(files=[FileStat(path="a", status="modified")])  # type: ignore[arg-type]

    def test_non_filestat_item_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(files=("a.txt",))  # type: ignore[arg-type]

    def test_unsorted_files_are_rejected(self) -> None:
        files = (FileStat(path="b", status="modified"), FileStat(path="a", status="modified"))
        with self.assertRaises(PatchStatError):
            PatchStat(files=files)

    def test_duplicate_paths_are_rejected(self) -> None:
        files = (FileStat(path="a", status="modified"), FileStat(path="a", status="deleted"))
        with self.assertRaises(PatchStatError):
            PatchStat(files=files)

    def test_totals_on_constructed_value(self) -> None:
        stat = PatchStat(
            files=(
                FileStat(path="a", status="modified", additions=2, deletions=1),
                FileStat(path="b", status="added", additions=3),
            )
        )
        self.assertEqual((stat.total_additions, stat.total_deletions), (5, 1))


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(
            modify("src/app.py", ["+x"])
            + modify("docs/readme.md", ["+y"])
            + added("src/pkg/mod.py", ["z"])
            + modify("README.md", ["+w"])
        )

    def test_exact_path_match(self) -> None:
        result = check_allowlist(self.stat, ["README.md"])
        self.assertEqual([f.path for f in result.allowed], ["README.md"])
        self.assertEqual(len(result.disallowed), 3)
        self.assertFalse(result.ok)

    def test_star_does_not_cross_directories(self) -> None:
        result = check_allowlist(self.stat, ["src/*.py"])
        self.assertEqual([f.path for f in result.allowed], ["src/app.py"])

    def test_double_star_crosses_directories(self) -> None:
        result = check_allowlist(self.stat, ["src/**"])
        self.assertEqual([f.path for f in result.allowed], ["src/app.py", "src/pkg/mod.py"])

    def test_leading_double_star_matches_any_depth(self) -> None:
        result = check_allowlist(self.stat, ["**/*.py"])
        self.assertEqual([f.path for f in result.allowed], ["src/app.py", "src/pkg/mod.py"])

    def test_double_star_in_middle_matches_zero_directories(self) -> None:
        result = check_allowlist(self.stat, ["src/**/mod.py"])
        self.assertEqual([f.path for f in result.allowed], ["src/pkg/mod.py"])

    def test_question_mark_matches_one_non_slash_character(self) -> None:
        result = check_allowlist(self.stat, ["docs/readme.m?"])
        self.assertEqual([f.path for f in result.allowed], ["docs/readme.md"])

    def test_regex_metacharacters_are_literal(self) -> None:
        result = check_allowlist(self.stat, ["README.md"])
        self.assertNotIn("READMEXmd", [f.path for f in result.allowed])
        result = check_allowlist(self.stat, ["READMEXmd"])
        self.assertEqual(result.allowed, ())

    def test_empty_pattern_list_allows_nothing(self) -> None:
        result = check_allowlist(self.stat, [])
        self.assertEqual(result.allowed, ())
        self.assertEqual(len(result.disallowed), 4)

    def test_all_files_allowed_gives_ok(self) -> None:
        result = check_allowlist(self.stat, ["**"])
        self.assertTrue(result.ok)
        self.assertEqual(result.disallowed, ())

    def test_rename_needs_both_sides_allowed(self) -> None:
        text = "\n".join(
            [
                "diff --git a/src/a.py b/docs/a.py",
                "similarity index 100%",
                "rename from src/a.py",
                "rename to docs/a.py",
                "",
            ]
        )
        result = check_allowlist(parse_patch(text), ["src/**"])
        self.assertEqual(len(result.disallowed), 1)
        self.assertFalse(result.ok)
        result = check_allowlist(parse_patch(text), ["src/**", "docs/**"])
        self.assertTrue(result.ok)

    def test_accepts_iterable_of_file_stats(self) -> None:
        files = [FileStat(path="a.txt", status="modified")]
        result = check_allowlist(files, ["a.txt"])
        self.assertIsInstance(result, AllowlistResult)
        self.assertEqual(result.allowed, tuple(files))

    def test_results_keep_deterministic_order(self) -> None:
        files = [FileStat(path="z", status="modified"), FileStat(path="a", status="modified")]
        result = check_allowlist(files, ["*"])
        self.assertEqual([f.path for f in result.allowed], ["a", "z"])

    def test_result_is_frozen(self) -> None:
        result = check_allowlist([], [])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.allowed = ()  # type: ignore[misc]

    def test_bare_string_patterns_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, "src/*.py")  # type: ignore[arg-type]

    def test_set_patterns_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, {"README.md"})  # type: ignore[arg-type]

    def test_non_string_pattern_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, [["README.md"]])  # type: ignore[list-item]

    def test_empty_pattern_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            check_allowlist(self.stat, [""])

    def test_absolute_pattern_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            check_allowlist(self.stat, ["/src/*"])

    def test_parent_segment_pattern_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            check_allowlist(self.stat, ["src/../*"])

    def test_empty_segment_pattern_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            check_allowlist(self.stat, ["src//*.py"])

    def test_newline_pattern_is_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            check_allowlist(self.stat, ["a\nb"])

    def test_string_files_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist("src/app.py", ["*"])  # type: ignore[arg-type]

    def test_non_filestat_items_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["a.txt"], ["*"])  # type: ignore[list-item]

    def test_none_files_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(None, ["*"])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
