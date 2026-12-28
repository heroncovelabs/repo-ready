import textwrap
import unittest

from repo_ready.d28c_git_patch_stat_224 import (
    ADDED,
    COPIED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileStat,
    GitPatchStat,
    GitPatchStatError,
    MalformedPatchError,
    check_path_allowlist,
    is_allowed_path,
    parse_git_patch,
)


def patch(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


MODIFY_PATCH = patch(
    """\
    diff --git a/src/a.py b/src/a.py
    index 1111111..2222222 100644
    --- a/src/a.py
    +++ b/src/a.py
    @@ -1,4 +1,5 @@
     keep
    -old one
    -old two
    +new one
    +new two
    +new three
     tail
    """
)


class TestEmptyAndBlankInput(unittest.TestCase):
    def test_empty_string_gives_no_files(self) -> None:
        stat = parse_git_patch("")
        self.assertEqual(stat, GitPatchStat(files=()))
        self.assertEqual(stat.paths, ())
        self.assertEqual(stat.total_additions, 0)
        self.assertEqual(stat.total_deletions, 0)

    def test_blank_lines_only_give_no_files(self) -> None:
        self.assertEqual(parse_git_patch("\n\n\n").files, ())

    def test_crlf_line_endings_are_accepted(self) -> None:
        stat = parse_git_patch(MODIFY_PATCH.replace("\n", "\r\n"))
        self.assertEqual(stat.paths, ("src/a.py",))
        self.assertEqual((stat.files[0].additions, stat.files[0].deletions), (3, 2))


class TestAdditionsAndDeletions(unittest.TestCase):
    def test_modified_file_counts_added_and_removed_lines(self) -> None:
        stat = parse_git_patch(MODIFY_PATCH)
        (entry,) = stat.files
        self.assertEqual(entry.path, "src/a.py")
        self.assertEqual(entry.status, MODIFIED)
        self.assertIsNone(entry.old_path)
        self.assertEqual(entry.additions, 3)
        self.assertEqual(entry.deletions, 2)
        self.assertFalse(entry.binary)

    def test_totals_sum_over_files(self) -> None:
        text = MODIFY_PATCH + patch(
            """\
            diff --git a/b.txt b/b.txt
            --- a/b.txt
            +++ b/b.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        stat = parse_git_patch(text)
        self.assertEqual(stat.total_additions, 4)
        self.assertEqual(stat.total_deletions, 3)

    def test_content_that_looks_like_headers_is_counted_as_content(self) -> None:
        text = patch(
            """\
            diff --git a/x.md b/x.md
            --- a/x.md
            +++ b/x.md
            @@ -1,3 +1,2 @@
            ---- separator
            -+++ looks like header
            +--- also content
             plain
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.additions, entry.deletions), (1, 2))
        self.assertEqual(entry.path, "x.md")

    def test_blank_context_line_inside_hunk_is_context(self) -> None:
        text = patch(
            """\
            diff --git a/n.txt b/n.txt
            --- a/n.txt
            +++ b/n.txt
            @@ -1,3 +1,3 @@
             one

            -two
            +TWO
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.additions, entry.deletions), (1, 1))

    def test_no_newline_marker_is_not_counted(self) -> None:
        text = patch(
            """\
            diff --git a/n.txt b/n.txt
            --- a/n.txt
            +++ b/n.txt
            @@ -1 +1 @@
            -old
            \\ No newline at end of file
            +new
            \\ No newline at end of file
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.additions, entry.deletions), (1, 1))

    def test_multiple_hunks_are_summed(self) -> None:
        text = patch(
            """\
            diff --git a/m.txt b/m.txt
            --- a/m.txt
            +++ b/m.txt
            @@ -1 +1 @@
            -a
            +b
            @@ -10,0 +11,2 @@
            +c
            +d
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.additions, entry.deletions), (3, 1))

    def test_hunk_without_counts_defaults_to_one_line(self) -> None:
        text = patch(
            """\
            diff --git a/d.txt b/d.txt
            --- a/d.txt
            +++ b/d.txt
            @@ -4 +4 @@
            -x
            +y
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.additions, entry.deletions), (1, 1))

    def test_hunk_that_is_shorter_than_header_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/d.txt b/d.txt
            --- a/d.txt
            +++ b/d.txt
            @@ -1,3 +1,3 @@
             only one
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_hunk_longer_than_header_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/d.txt b/d.txt
            --- a/d.txt
            +++ b/d.txt
            @@ -1 +1 @@
            -a
            +b
            +extra
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_unexpected_line_inside_hunk_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/d.txt b/d.txt
            --- a/d.txt
            +++ b/d.txt
            @@ -1,2 +1,2 @@
            -a
            garbage
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_malformed_hunk_header_is_rejected(self) -> None:
        text = patch(
            """\
            diff --git a/d.txt b/d.txt
            --- a/d.txt
            +++ b/d.txt
            @@ nonsense @@
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)


class TestStatuses(unittest.TestCase):
    def test_new_file_is_added(self) -> None:
        text = patch(
            """\
            diff --git a/n.txt b/n.txt
            new file mode 100644
            index 0000000..1111111
            --- /dev/null
            +++ b/n.txt
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, ADDED)
        self.assertEqual(entry.path, "n.txt")
        self.assertEqual((entry.additions, entry.deletions), (2, 0))

    def test_deleted_file_reports_old_path(self) -> None:
        text = patch(
            """\
            diff --git a/gone.txt b/gone.txt
            deleted file mode 100644
            index 1111111..0000000
            --- a/gone.txt
            +++ /dev/null
            @@ -1 +0,0 @@
            -bye
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, DELETED)
        self.assertEqual(entry.path, "gone.txt")
        self.assertEqual((entry.additions, entry.deletions), (0, 1))

    def test_empty_new_file_has_no_hunks(self) -> None:
        text = patch(
            """\
            diff --git a/empty.txt b/empty.txt
            new file mode 100644
            index 0000000..e69de29
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, ADDED)
        self.assertEqual((entry.additions, entry.deletions), (0, 0))

    def test_mode_only_change_is_modified_with_no_lines(self) -> None:
        text = patch(
            """\
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, MODIFIED)
        self.assertEqual((entry.additions, entry.deletions), (0, 0))

    def test_rename_with_changes_reports_source_and_similarity(self) -> None:
        text = patch(
            """\
            diff --git a/old/name.py b/new/name.py
            similarity index 85%
            rename from old/name.py
            rename to new/name.py
            index 1111111..2222222 100644
            --- a/old/name.py
            +++ b/new/name.py
            @@ -1 +1 @@
            -x = 1
            +x = 2
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, RENAMED)
        self.assertEqual(entry.path, "new/name.py")
        self.assertEqual(entry.old_path, "old/name.py")
        self.assertEqual(entry.similarity, 85)
        self.assertEqual((entry.additions, entry.deletions), (1, 1))

    def test_pure_rename_has_no_hunks(self) -> None:
        text = patch(
            """\
            diff --git a/a.txt b/b.txt
            similarity index 100%
            rename from a.txt
            rename to b.txt
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, RENAMED)
        self.assertEqual((entry.path, entry.old_path), ("b.txt", "a.txt"))
        self.assertEqual(entry.similarity, 100)

    def test_copy_is_detected(self) -> None:
        text = patch(
            """\
            diff --git a/src.txt b/dup.txt
            similarity index 100%
            copy from src.txt
            copy to dup.txt
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.status, COPIED)
        self.assertEqual((entry.path, entry.old_path), ("dup.txt", "src.txt"))

    def test_rename_with_only_from_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/a.txt b/b.txt
            rename from a.txt
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_binary_file_counts_zero_lines(self) -> None:
        text = patch(
            """\
            diff --git a/img.png b/img.png
            index 1111111..2222222 100644
            Binary files a/img.png and b/img.png differ
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertTrue(entry.binary)
        self.assertEqual((entry.additions, entry.deletions), (0, 0))

    def test_git_binary_patch_body_is_skipped(self) -> None:
        text = patch(
            """\
            diff --git a/blob.bin b/blob.bin
            index 1111111..2222222 100644
            GIT binary patch
            literal 4
            Lcmb!G00000

            literal 0
            HcmV?d00001

            diff --git a/after.txt b/after.txt
            --- a/after.txt
            +++ b/after.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        stat = parse_git_patch(text)
        self.assertEqual(stat.paths, ("after.txt", "blob.bin"))
        blob = stat.files[1]
        self.assertTrue(blob.binary)


class TestQuotedAndSpecialPaths(unittest.TestCase):
    def test_path_with_spaces_unquoted(self) -> None:
        text = patch(
            """\
            diff --git a/my dir/file name.txt b/my dir/file name.txt
            --- a/my dir/file name.txt
            +++ b/my dir/file name.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.path, "my dir/file name.txt")

    def test_quoted_path_with_escapes_is_decoded(self) -> None:
        text = patch(
            """\
            diff --git "a/tab\\there.txt" "b/tab\\there.txt"
            --- "a/tab\\there.txt"
            +++ "b/tab\\there.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.path, "tab\there.txt")

    def test_quoted_path_with_octal_utf8_bytes_is_decoded(self) -> None:
        # "é" is 0xC3 0xA9 in UTF-8; git writes it as octal escapes.
        text = patch(
            """\
            diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"
            new file mode 100644
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual(entry.path, "caf\u00e9.txt")

    def test_quoted_rename_metadata_is_decoded(self) -> None:
        text = patch(
            """\
            diff --git "a/x\\"y" b/z.txt
            similarity index 100%
            rename from "x\\"y"
            rename to z.txt
            """
        )
        (entry,) = parse_git_patch(text).files
        self.assertEqual((entry.path, entry.old_path), ("z.txt", 'x"y'))

    def test_invalid_octal_escape_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git "a/bad\\9" "b/bad\\9"
            new file mode 100644
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_unterminated_quoted_path_is_malformed(self) -> None:
        text = 'diff --git "a/open b/open\n'
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_quoted_path_with_invalid_utf8_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git "a/bad\\377" "b/bad\\377"
            new file mode 100644
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)


class TestOrderingAndAllowlist(unittest.TestCase):
    def test_files_are_sorted_by_path_regardless_of_input_order(self) -> None:
        text = patch(
            """\
            diff --git a/z.txt b/z.txt
            --- a/z.txt
            +++ b/z.txt
            @@ -1 +1 @@
            -a
            +b
            diff --git a/a.txt b/a.txt
            --- a/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(parse_git_patch(text).paths, ("a.txt", "z.txt"))

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_git_patch(MODIFY_PATCH), parse_git_patch(MODIFY_PATCH))

    def test_allowlist_reports_unlisted_paths_sorted(self) -> None:
        text = MODIFY_PATCH + patch(
            """\
            diff --git a/secret/key.txt b/secret/key.txt
            --- a/secret/key.txt
            +++ b/secret/key.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        stat = parse_git_patch(text)
        self.assertEqual(check_path_allowlist(stat, ["src/*"]), ("secret/key.txt",))

    def test_allowlist_passes_when_everything_matches(self) -> None:
        stat = parse_git_patch(MODIFY_PATCH)
        self.assertEqual(check_path_allowlist(stat, ["src/*.py"]), ())

    def test_rename_source_outside_allowlist_is_reported(self) -> None:
        text = patch(
            """\
            diff --git a/outside.txt b/src/inside.txt
            similarity index 100%
            rename from outside.txt
            rename to src/inside.txt
            """
        )
        stat = parse_git_patch(text)
        self.assertEqual(check_path_allowlist(stat, ["src/*"]), ("outside.txt",))

    def test_allowlist_accepts_plain_path_iterable(self) -> None:
        self.assertEqual(
            check_path_allowlist(["b.txt", "a.txt", "c/d.txt"], ["a.txt"]),
            ("b.txt", "c/d.txt"),
        )

    def test_allowlist_deduplicates_violations(self) -> None:
        self.assertEqual(check_path_allowlist(["x", "x", "y"], ["y"]), ("x",))

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(check_path_allowlist(["a", "b"], []), ("a", "b"))

    def test_empty_path_iterable_has_no_violations(self) -> None:
        self.assertEqual(check_path_allowlist([], ["*"]), ())
        self.assertEqual(check_path_allowlist(GitPatchStat(), ["*"]), ())

    def test_is_allowed_path_matches_glob(self) -> None:
        self.assertTrue(is_allowed_path("docs/guide.md", ["docs/*.md"]))
        self.assertFalse(is_allowed_path("docs/guide.txt", ["docs/*.md"]))
        self.assertFalse(is_allowed_path("docs/guide.md", []))

    def test_is_allowed_path_is_case_sensitive(self) -> None:
        self.assertFalse(is_allowed_path("README.md", ["readme.md"]))


class TestFileStatValidation(unittest.TestCase):
    def test_valid_entry_is_constructed(self) -> None:
        entry = FileStat(path="a.txt", additions=2, deletions=1)
        self.assertEqual(entry.status, MODIFIED)

    def test_path_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path=b"a.txt")  # type: ignore[arg-type]

    def test_path_must_be_safe(self) -> None:
        for bad in ("", "/abs", "a/../b", "./a", "a//b", "a\x00b"):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                FileStat(path=bad)

    def test_status_must_be_known(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", status="unknown")

    def test_counts_must_be_non_negative_ints(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", additions=-1)
        with self.assertRaises(TypeError):
            FileStat(path="a", deletions=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileStat(path="a", additions=True)  # type: ignore[arg-type]

    def test_huge_counts_are_accepted_without_conversion(self) -> None:
        entry = FileStat(path="a", additions=10**30)
        self.assertEqual(entry.additions, 10**30)

    def test_rename_needs_old_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="b", status=RENAMED)

    def test_non_rename_cannot_have_different_old_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="b", status=MODIFIED, old_path="a")

    def test_similarity_bounds(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", similarity=101)
        with self.assertRaises(TypeError):
            FileStat(path="a", similarity="50")  # type: ignore[arg-type]

    def test_binary_entry_cannot_carry_line_counts(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(path="a", binary=True, additions=1)

    def test_binary_flag_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", binary=1)  # type: ignore[arg-type]


class TestGitPatchStatValidation(unittest.TestCase):
    def test_files_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            GitPatchStat(files=[FileStat(path="a")])  # type: ignore[arg-type]

    def test_files_must_hold_file_stats_only(self) -> None:
        with self.assertRaises(TypeError):
            GitPatchStat(files=("a.txt",))  # type: ignore[arg-type]


class TestInvalidInputs(unittest.TestCase):
    def test_parse_rejects_non_str(self) -> None:
        for bad in (None, b"diff", ["diff --git a/x b/x"], 3):
            with self.subTest(value=type(bad).__name__), self.assertRaises(TypeError):
                parse_git_patch(bad)  # type: ignore[arg-type]

    def test_line_before_any_header_is_malformed(self) -> None:
        with self.assertRaises(MalformedPatchError):
            parse_git_patch("random text\n")

    def test_diff_git_header_without_a_prefix_is_malformed(self) -> None:
        with self.assertRaises(MalformedPatchError):
            parse_git_patch("diff --git x/a y/a\n")

    def test_diff_git_header_without_b_side_is_malformed(self) -> None:
        with self.assertRaises(MalformedPatchError):
            parse_git_patch("diff --git a/only\n")

    def test_absolute_path_in_header_is_rejected(self) -> None:
        text = patch(
            """\
            diff --git a//etc/passwd b//etc/passwd
            new file mode 100644
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_parent_traversal_in_file_header_is_rejected(self) -> None:
        text = patch(
            """\
            diff --git a/../escape.txt b/../escape.txt
            --- a/../escape.txt
            +++ b/../escape.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_unknown_metadata_line_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/a b/a
            frobnicate 1
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_duplicate_file_header_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/a.txt b/a.txt
            --- a/a.txt
            --- a/a.txt
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_wrong_prefix_on_file_header_is_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/a.txt b/a.txt
            --- x/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_mismatched_paths_without_rename_are_malformed(self) -> None:
        text = patch(
            """\
            diff --git a/one.txt b/two.txt
            --- a/one.txt
            +++ b/two.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(MalformedPatchError):
            parse_git_patch(text)

    def test_error_is_a_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(MalformedPatchError, GitPatchStatError))
        self.assertTrue(issubclass(GitPatchStatError, ValueError))

    def test_allowlist_rejects_non_str_path(self) -> None:
        with self.assertRaises(TypeError):
            check_path_allowlist([["nested"]], ["*"])

    def test_allowlist_rejects_unsafe_path(self) -> None:
        with self.assertRaises(ValueError):
            check_path_allowlist(["../x"], ["*"])
        with self.assertRaises(ValueError):
            check_path_allowlist(["/abs"], ["*"])

    def test_allowlist_rejects_non_iterable_stat(self) -> None:
        with self.assertRaises(TypeError):
            check_path_allowlist(42, ["*"])  # type: ignore[arg-type]

    def test_allowlist_rejects_string_as_path_collection(self) -> None:
        with self.assertRaises(TypeError):
            check_path_allowlist("a.txt", ["*"])  # type: ignore[arg-type]

    def test_allowlist_rejects_string_patterns(self) -> None:
        with self.assertRaises(TypeError):
            check_path_allowlist(["a"], "a*")  # type: ignore[arg-type]

    def test_allowlist_rejects_non_str_pattern(self) -> None:
        with self.assertRaises(TypeError):
            check_path_allowlist(["a"], [1])  # type: ignore[list-item]

    def test_allowlist_rejects_blank_pattern(self) -> None:
        with self.assertRaises(ValueError):
            check_path_allowlist(["a"], ["  "])

    def test_is_allowed_path_validates_path_and_patterns(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed_path(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            is_allowed_path("", ["*"])
        with self.assertRaises(TypeError):
            is_allowed_path("a", None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
