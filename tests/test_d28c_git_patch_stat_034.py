"""Unit tests for repo_ready.d28c_git_patch_stat_034."""

from __future__ import annotations

import unittest

from repo_ready.d28c_git_patch_stat_034 import (
    DisallowedPathError,
    FileStat,
    PatchError,
    PatchParseError,
    PatchStat,
    check_allowlist,
    disallowed_paths,
    is_path_allowed,
    parse_patch,
)


def _modify(path: str, body: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"{body}"
    )


SIMPLE = _modify("a.py", "@@ -1,3 +1,3 @@\n x\n-y\n+z\n w\n")


class TestEmptyAndBasicParsing(unittest.TestCase):
    def test_empty_patch_has_no_files(self) -> None:
        stat = parse_patch("")
        self.assertEqual(stat, PatchStat(files=()))
        self.assertEqual(stat.file_count, 0)
        self.assertEqual(stat.total_additions, 0)
        self.assertEqual(stat.total_deletions, 0)

    def test_blank_lines_between_sections_are_ignored(self) -> None:
        stat = parse_patch("\n\n" + SIMPLE + "\n\n")
        self.assertEqual(stat.file_count, 1)

    def test_modified_file_counts_additions_and_deletions(self) -> None:
        stat = parse_patch(SIMPLE)
        self.assertEqual(
            stat.files,
            (FileStat("a.py", "a.py", "modified", 1, 1),),
        )

    def test_totals_sum_over_files(self) -> None:
        text = SIMPLE + _modify("b.py", "@@ -1 +1,2 @@\n-q\n+q2\n+r\n")
        stat = parse_patch(text)
        self.assertEqual(stat.total_additions, 3)
        self.assertEqual(stat.total_deletions, 2)
        self.assertEqual(stat.file_count, 2)

    def test_added_file_has_no_old_path(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/n.txt\n"
            "@@ -0,0 +1,2 @@\n"
            "+one\n"
            "+two\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("n.txt", None, "added", 2, 0),))

    def test_deleted_file_reports_old_path_as_path(self) -> None:
        text = (
            "diff --git a/gone b/gone\n"
            "deleted file mode 100644\n"
            "--- a/gone\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-a\n"
            "-b\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("gone", "gone", "deleted", 0, 2),))

    def test_empty_added_file_without_hunks(self) -> None:
        text = (
            "diff --git a/empty b/empty\n"
            "new file mode 100644\n"
            "index 0000000..e69de29\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("empty", None, "added", 0, 0),))

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        text = (
            "diff --git a/run.sh b/run.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("run.sh", "run.sh", "modified", 0, 0),))


class TestRenameAndCopy(unittest.TestCase):
    def test_rename_with_changes_records_similarity_and_old_path(self) -> None:
        text = (
            "diff --git a/old.txt b/new.txt\n"
            "similarity index 90%\n"
            "rename from old.txt\n"
            "rename to new.txt\n"
            "index 1..2 100644\n"
            "--- a/old.txt\n"
            "+++ b/new.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "-a\n"
            "+A\n"
            " b\n"
        )
        stat = parse_patch(text)
        f = stat.files[0]
        self.assertEqual(f, FileStat("new.txt", "old.txt", "renamed", 1, 1, False, 90))
        self.assertTrue(f.is_rename)
        self.assertEqual(f.paths, ("old.txt", "new.txt"))

    def test_pure_rename_has_no_hunks(self) -> None:
        text = (
            "diff --git a/x b/y\n"
            "similarity index 100%\n"
            "rename from x\n"
            "rename to y\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("y", "x", "renamed", 0, 0, False, 100),))

    def test_rename_detection_flag_is_false_for_plain_modify(self) -> None:
        stat = parse_patch(SIMPLE)
        self.assertFalse(stat.files[0].is_rename)
        self.assertEqual(stat.files[0].paths, ("a.py",))

    def test_copy_is_reported_as_copied(self) -> None:
        text = (
            "diff --git a/src b/dst\n"
            "similarity index 95%\n"
            "copy from src\n"
            "copy to dst\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files, (FileStat("dst", "src", "copied", 0, 0, False, 95),))

    def test_rename_with_only_from_line_is_rejected(self) -> None:
        text = "diff --git a/x b/y\nrename from x\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_copy_with_only_to_line_is_rejected(self) -> None:
        text = "diff --git a/x b/y\ncopy to y\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_similarity_above_100_is_rejected(self) -> None:
        text = "diff --git a/x b/y\nsimilarity index 101%\nrename from x\nrename to y\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_similarity_at_boundary_100_is_accepted(self) -> None:
        text = "diff --git a/x b/y\nsimilarity index 100%\nrename from x\nrename to y\n"
        self.assertEqual(parse_patch(text).files[0].similarity, 100)


class TestBinaryAndSpecialLines(unittest.TestCase):
    def test_binary_files_line_sets_binary_with_zero_counts(self) -> None:
        text = "diff --git a/img.png b/img.png\nBinary files a/img.png and b/img.png differ\n"
        stat = parse_patch(text)
        self.assertEqual(
            stat.files,
            (FileStat("img.png", "img.png", "modified", 0, 0, binary=True),),
        )

    def test_git_binary_patch_payload_is_skipped(self) -> None:
        text = (
            "diff --git a/b.bin b/b.bin\n"
            "GIT binary patch\n"
            "literal 3\n"
            "zcmXqT0000\n"
            "\n"
            "diff --git a/c.txt b/c.txt\n"
            "--- a/c.txt\n"
            "+++ b/c.txt\n"
            "@@ -1 +1 @@\n"
            "-x\n"
            "+y\n"
        )
        stat = parse_patch(text)
        self.assertEqual([f.path for f in stat.files], ["b.bin", "c.txt"])
        self.assertTrue(stat.files[0].binary)

    def test_binary_section_with_hunks_is_rejected(self) -> None:
        text = (
            "diff --git a/b b/b\n"
            "Binary files a/b and b/b differ\n"
            "--- a/b\n"
            "+++ b/b\n"
            "@@ -1 +1 @@\n"
            "-x\n"
            "+y\n"
        )
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_no_newline_marker_does_not_count_as_a_line(self) -> None:
        text = _modify(
            "a.txt",
            "@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n"
            "\\ No newline at end of file\n",
        )
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (1, 1))

    def test_removed_line_starting_with_dashes_is_counted(self) -> None:
        text = _modify("a.txt", "@@ -1,2 +1 @@\n--- not a header\n-x\n+y\n")
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (1, 2))

    def test_blank_context_line_is_accepted(self) -> None:
        text = _modify("a.txt", "@@ -1,3 +1,3 @@\n\n-a\n+b\n c\n")
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (1, 1))

    def test_hunk_header_without_counts_defaults_to_one(self) -> None:
        text = _modify("a.txt", "@@ -3 +3 @@ def f():\n-a\n+b\n")
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (1, 1))

    def test_multiple_hunks_in_one_file_are_summed(self) -> None:
        text = _modify(
            "a.txt",
            "@@ -1 +1 @@\n-a\n+b\n@@ -10,2 +10,4 @@ ctx\n c\n+d\n+e\n f\n",
        )
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (3, 1))

    def test_zero_length_hunk_at_boundary(self) -> None:
        text = _modify("a.txt", "@@ -0,0 +1 @@\n+a\n")
        stat = parse_patch(text)
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (1, 0))


class TestPaths(unittest.TestCase):
    def test_path_with_spaces_in_unquoted_header(self) -> None:
        text = _modify("dir with space/a b.txt", "@@ -1 +1 @@\n-a\n+b\n")
        stat = parse_patch(text)
        self.assertEqual(stat.files[0].path, "dir with space/a b.txt")

    def test_quoted_path_with_escapes_is_decoded(self) -> None:
        text = (
            'diff --git "a/t\\tab.txt" "b/t\\tab.txt"\n'
            '--- "a/t\\tab.txt"\n'
            '+++ "b/t\\tab.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        stat = parse_patch(text)
        self.assertEqual(stat.files[0].path, "t\tab.txt")

    def test_quoted_path_with_octal_utf8_bytes_is_decoded(self) -> None:
        # "\303\251" is the UTF-8 encoding of "é".
        stat = parse_patch(
            'diff --git "a/caf\\303\\251" "b/caf\\303\\251"\nold mode 100644\nnew mode 100755\n'
        )
        self.assertEqual(stat.files[0].path, "caf\u00e9")

    def test_quoted_path_with_escaped_quote_and_backslash(self) -> None:
        text = (
            'diff --git "a/q\\"x\\\\y" "b/q\\"x\\\\y"\n'
            "old mode 100644\n"
            "new mode 100755\n"
        )
        self.assertEqual(parse_patch(text).files[0].path, 'q"x\\y')

    def test_invalid_utf8_in_quoted_path_is_rejected(self) -> None:
        text = 'diff --git "a/\\377" "b/\\377"\nold mode 1\n'
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_octal_escape_out_of_byte_range_is_rejected(self) -> None:
        text = 'diff --git "a/\\400" "b/\\400"\nold mode 1\n'
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_unknown_escape_in_quoted_path_is_rejected(self) -> None:
        text = 'diff --git "a/\\q" "b/\\q"\nold mode 1\n'
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_unterminated_quoted_path_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch('diff --git "a/x b/x\n')

    def test_absolute_path_is_rejected(self) -> None:
        text = (
            "diff --git a//etc/passwd b//etc/passwd\n"
            "--- a//etc/passwd\n"
            "+++ b//etc/passwd\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_parent_traversal_path_is_rejected(self) -> None:
        text = _modify("../escape.txt", "@@ -1 +1 @@\n-a\n+b\n")
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_rename_to_traversal_path_is_rejected(self) -> None:
        text = "diff --git a/x b/y\nrename from x\nrename to ../y\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_path_with_nul_is_rejected(self) -> None:
        text = "diff --git a/x b/y\nrename from x\nrename to y\x00z\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)


class TestOrdering(unittest.TestCase):
    def test_files_sorted_by_path_regardless_of_patch_order(self) -> None:
        text = _modify("z.py", "@@ -1 +1 @@\n-a\n+b\n") + _modify("a.py", "@@ -1 +1 @@\n-a\n+b\n")
        stat = parse_patch(text)
        self.assertEqual([f.path for f in stat.files], ["a.py", "z.py"])

    def test_output_is_deterministic_for_same_input(self) -> None:
        text = SIMPLE + _modify("b.py", "@@ -1 +1 @@\n-a\n+b\n")
        self.assertEqual(parse_patch(text), parse_patch(text))

    def test_rename_sorted_by_new_path(self) -> None:
        text = (
            "diff --git a/m b/c\nrename from m\nrename to c\n"
            "diff --git a/a b/b\nrename from a\nrename to b\n"
        )
        stat = parse_patch(text)
        self.assertEqual([f.path for f in stat.files], ["b", "c"])

    def test_duplicate_file_entry_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(SIMPLE + SIMPLE)


class TestMalformedPatches(unittest.TestCase):
    def test_non_str_input_raises_type_error(self) -> None:
        for bad in (None, b"diff --git a/x b/x\n", ["diff"], 0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_patch(bad)  # type: ignore[arg-type]

    def test_str_subclass_is_rejected(self) -> None:
        class Sneaky(str):
            pass

        with self.assertRaises(TypeError):
            parse_patch(Sneaky(""))

    def test_content_before_first_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("hello\n" + SIMPLE)

    def test_bad_diff_git_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch("diff --git x y\n")

    def test_malformed_hunk_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ nonsense @@\n"))

    def test_hunk_number_with_too_many_digits_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1 +" + "9" * 19 + " @@\n"))

    def test_truncated_hunk_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1,3 +1,3 @@\n-a\n+b\n"))

    def test_too_many_added_lines_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1 +1 @@\n+a\n+b\n"))

    def test_too_many_deleted_lines_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1 +1 @@\n-a\n-b\n+c\n"))

    def test_too_many_context_lines_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1 +1 @@\n a\n b\n"))

    def test_unexpected_line_inside_hunk_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(_modify("a", "@@ -1 +1 @@\n?bad\n"))

    def test_only_one_file_marker_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_file_header_after_hunks_is_rejected(self) -> None:
        text = _modify("a", "@@ -1 +1 @@\n-a\n+b\n") + "--- a/a\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_file_marker_without_prefix_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- x/a\n+++ b/a\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_modified_file_with_differing_paths_is_rejected(self) -> None:
        text = "diff --git a/a b/a\n--- a/one\n+++ b/two\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_unknown_line_in_section_is_rejected(self) -> None:
        text = "diff --git a/a b/a\nsomething weird\n"
        with self.assertRaises(PatchParseError):
            parse_patch(text)

    def test_parse_error_is_a_patch_error_and_value_error(self) -> None:
        with self.assertRaises(PatchError):
            parse_patch("junk\n")
        with self.assertRaises(ValueError):
            parse_patch("junk\n")


class TestFileStatValidation(unittest.TestCase):
    def test_unknown_status_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", None, "exploded", 0, 0)

    def test_negative_count_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", "a", "modified", -1, 0)

    def test_bool_count_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", "a", "modified", True, 0)

    def test_float_count_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", "a", "modified", 1.0, 0)  # type: ignore[arg-type]

    def test_non_str_path_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat(None, "a", "modified", 0, 0)  # type: ignore[arg-type]

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("", "", "modified", 0, 0)

    def test_old_path_none_is_required_for_added_only(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", None, "modified", 0, 0)
        with self.assertRaises(PatchError):
            FileStat("a", "a", "added", 0, 0)

    def test_binary_must_be_bool(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", "a", "modified", 0, 0, binary=1)  # type: ignore[arg-type]

    def test_similarity_must_be_in_range(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", "a", "renamed", 0, 0, similarity=101)
        with self.assertRaises(PatchError):
            FileStat("a", "a", "renamed", 0, 0, similarity=-1)
        self.assertEqual(FileStat("a", "b", "renamed", 0, 0, similarity=0).similarity, 0)

    def test_patch_stat_requires_tuple_of_file_stats(self) -> None:
        with self.assertRaises(PatchError):
            PatchStat(files=[FileStat("a", "a", "modified", 0, 0)])  # type: ignore[arg-type]
        with self.assertRaises(PatchError):
            PatchStat(files=("a",))  # type: ignore[arg-type]

    def test_paths_for_added_file_has_only_new_path(self) -> None:
        self.assertEqual(FileStat("n", None, "added", 1, 0).paths, ("n",))


class TestAllowlist(unittest.TestCase):
    def test_exact_path_match(self) -> None:
        self.assertTrue(is_path_allowed("a.py", ["a.py"]))
        self.assertFalse(is_path_allowed("b.py", ["a.py"]))

    def test_glob_pattern_match(self) -> None:
        self.assertTrue(is_path_allowed("src/x.py", ["src/*.py"]))
        self.assertFalse(is_path_allowed("src/x.txt", ["src/*.py"]))

    def test_directory_prefix_match(self) -> None:
        self.assertTrue(is_path_allowed("docs/a/b.md", ["docs/"]))
        self.assertFalse(is_path_allowed("docs", ["docs/"]))
        self.assertFalse(is_path_allowed("docsx/a.md", ["docs/"]))

    def test_empty_allowlist_denies_everything(self) -> None:
        self.assertFalse(is_path_allowed("a.py", []))

    def test_allowlist_may_be_a_tuple(self) -> None:
        self.assertTrue(is_path_allowed("a.py", ("a.py",)))

    def test_path_argument_must_be_str(self) -> None:
        for bad in (None, b"a.py", ["a.py"], 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                is_path_allowed(bad, ["a.py"])  # type: ignore[arg-type]

    def test_allowlist_argument_must_not_be_a_bare_string(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("a.py", "a.py")

    def test_allowlist_argument_must_be_iterable(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("a.py", None)  # type: ignore[arg-type]

    def test_allowlist_entries_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            is_path_allowed("a.py", [1])  # type: ignore[list-item]

    def test_allowlist_entries_must_not_be_empty(self) -> None:
        with self.assertRaises(PatchError):
            is_path_allowed("a.py", [""])

    def test_allowlist_entries_must_not_be_absolute(self) -> None:
        with self.assertRaises(PatchError):
            is_path_allowed("a.py", ["/a.py"])

    def test_path_argument_with_traversal_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            is_path_allowed("../a.py", ["*"])

    def test_path_argument_empty_is_rejected(self) -> None:
        with self.assertRaises(PatchError):
            is_path_allowed("", ["*"])


class TestDisallowedPaths(unittest.TestCase):
    def test_returns_sorted_unique_disallowed_paths(self) -> None:
        stat = parse_patch(
            _modify("z.py", "@@ -1 +1 @@\n-a\n+b\n")
            + _modify("a.py", "@@ -1 +1 @@\n-a\n+b\n")
            + _modify("ok/k.py", "@@ -1 +1 @@\n-a\n+b\n")
        )
        self.assertEqual(disallowed_paths(stat, ["ok/"]), ("a.py", "z.py"))

    def test_rename_source_outside_allowlist_is_reported(self) -> None:
        stat = parse_patch("diff --git a/secret b/public/x\nrename from secret\nrename to public/x\n")
        self.assertEqual(disallowed_paths(stat, ["public/"]), ("secret",))

    def test_empty_patch_has_no_disallowed_paths(self) -> None:
        self.assertEqual(disallowed_paths(PatchStat(), []), ())

    def test_patch_argument_must_be_patchstat(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(SIMPLE, ["*"])  # type: ignore[arg-type]

    def test_check_allowlist_returns_patch_when_allowed(self) -> None:
        stat = parse_patch(SIMPLE)
        self.assertIs(check_allowlist(stat, ["a.py"]), stat)

    def test_check_allowlist_raises_with_paths(self) -> None:
        stat = parse_patch(SIMPLE)
        with self.assertRaises(DisallowedPathError) as ctx:
            check_allowlist(stat, ["other.py"])
        self.assertEqual(ctx.exception.paths, ("a.py",))
        self.assertIsInstance(ctx.exception, PatchError)


if __name__ == "__main__":
    unittest.main()
