import dataclasses
import textwrap
import unittest

from repo_ready.d28c_git_patch_stat_184 import (
    ADDED,
    COPIED,
    DELETED,
    MODIFIED,
    RENAMED,
    FileStat,
    PatchParseError,
    PatchStat,
    PatchStatError,
    disallowed_paths,
    is_allowed_path,
    parse_patch,
)


def dedent(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


MODIFIED_DIFF = dedent(
    """
    diff --git a/src/app.py b/src/app.py
    index 1111111..2222222 100644
    --- a/src/app.py
    +++ b/src/app.py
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


class TestParseHappyPaths(unittest.TestCase):
    def test_modified_file_counts_additions_and_deletions(self) -> None:
        stat = parse_patch(MODIFIED_DIFF)
        self.assertEqual(
            stat.files,
            (FileStat(path="src/app.py", status=MODIFIED, additions=3, deletions=2),),
        )
        self.assertEqual(stat.additions, 3)
        self.assertEqual(stat.deletions, 2)

    def test_added_file_from_dev_null(self) -> None:
        diff = dedent(
            """
            diff --git a/new.txt b/new.txt
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/new.txt
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("new.txt", ADDED, 2, 0))
        self.assertIsNone(f.old_path)

    def test_deleted_file_to_dev_null(self) -> None:
        diff = dedent(
            """
            diff --git a/gone.txt b/gone.txt
            deleted file mode 100644
            index 3333333..0000000
            --- a/gone.txt
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -one
            -two
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("gone.txt", DELETED, 0, 2))

    def test_pure_rename_without_hunks(self) -> None:
        diff = dedent(
            """
            diff --git a/old/name.py b/new/name.py
            similarity index 100%
            rename from old/name.py
            rename to new/name.py
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual(f.status, RENAMED)
        self.assertEqual(f.old_path, "old/name.py")
        self.assertEqual(f.path, "new/name.py")
        self.assertEqual((f.additions, f.deletions), (0, 0))
        self.assertTrue(f.is_rename)

    def test_rename_with_edits(self) -> None:
        diff = dedent(
            """
            diff --git a/a.py b/b.py
            similarity index 80%
            rename from a.py
            rename to b.py
            index 1..2 100644
            --- a/a.py
            +++ b/b.py
            @@ -1 +1 @@
            -x
            +y
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.status, f.old_path, f.path), (RENAMED, "a.py", "b.py"))
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_copy_is_reported_as_copied(self) -> None:
        diff = dedent(
            """
            diff --git a/src.py b/dst.py
            similarity index 100%
            copy from src.py
            copy to dst.py
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.status, f.old_path, f.path), (COPIED, "src.py", "dst.py"))

    def test_binary_file_has_zero_counts(self) -> None:
        diff = dedent(
            """
            diff --git a/logo.png b/logo.png
            index 1..2 100644
            Binary files a/logo.png and b/logo.png differ
            """
        )
        (f,) = parse_patch(diff).files
        self.assertTrue(f.binary)
        self.assertEqual((f.additions, f.deletions), (0, 0))

    def test_git_binary_patch_body_is_skipped(self) -> None:
        diff = dedent(
            """
            diff --git a/x.bin b/x.bin
            index 1..2 100644
            GIT binary patch
            literal 4
            zcmV+-0000+++--

            literal 0
            HcmV?d00001

            diff --git a/y.py b/y.py
            --- a/y.py
            +++ b/y.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        stat = parse_patch(diff)
        self.assertEqual([f.path for f in stat.files], ["x.bin", "y.py"])
        self.assertTrue(stat.files[0].binary)
        self.assertEqual((stat.files[1].additions, stat.files[1].deletions), (1, 1))

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        diff = dedent(
            """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.status, f.additions, f.deletions), (MODIFIED, 0, 0))

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        diff = dedent(
            """
            diff --git a/notes.md b/notes.md
            --- a/notes.md
            +++ b/notes.md
            @@ -1,2 +1,2 @@
            ---- old marker
            ++++ new marker
            -plain
            +plain changed
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (2, 2))

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = dedent(
            """
            diff --git a/f.txt b/f.txt
            --- a/f.txt
            +++ b/f.txt
            @@ -1 +1 @@
            -a
            \\ No newline at end of file
            +a
            \\ No newline at end of file
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_hunk_without_counts_defaults_to_one_line(self) -> None:
        diff = dedent(
            """
            diff --git a/f.txt b/f.txt
            --- a/f.txt
            +++ b/f.txt
            @@ -3 +3 @@
            -a
            +b
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_blank_line_inside_hunk_is_context(self) -> None:
        diff = dedent(
            """
            diff --git a/f.txt b/f.txt
            --- a/f.txt
            +++ b/f.txt
            @@ -1,3 +1,3 @@
             a

            -b
            +c
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_quoted_path_with_space_and_escape(self) -> None:
        diff = dedent(
            """
            diff --git "a/my dir/caf\\303\\251.txt" "b/my dir/caf\\303\\251.txt"
            --- "a/my dir/caf\\303\\251.txt"
            +++ "b/my dir/caf\\303\\251.txt"
            @@ -1 +1 @@
            -a
            +b
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual(f.path, "my dir/caf\u00e9.txt")

    def test_unquoted_path_with_spaces(self) -> None:
        diff = dedent(
            """
            diff --git a/with space.txt b/with space.txt
            --- a/with space.txt
            +++ b/with space.txt
            @@ -1 +1 @@
            -a
            +b
            """
        )
        (f,) = parse_patch(diff).files
        self.assertEqual(f.path, "with space.txt")

    def test_timestamp_after_tab_in_file_header_is_ignored(self) -> None:
        diff = "diff --git a/t.txt b/t.txt\n--- a/t.txt\t2024-01-01\n+++ b/t.txt\t2024-01-02\n@@ -1 +1 @@\n-a\n+b\n"
        (f,) = parse_patch(diff).files
        self.assertEqual((f.path, f.additions, f.deletions), ("t.txt", 1, 1))

    def test_files_sorted_by_path_regardless_of_input_order(self) -> None:
        diff = dedent(
            """
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/a/b.py b/a/b.py
            --- a/a/b.py
            +++ b/a/b.py
            @@ -0,0 +1 @@
            +new
            """
        )
        self.assertEqual([f.path for f in parse_patch(diff).files], ["a/b.py", "z.py"])

    def test_parsing_is_deterministic(self) -> None:
        self.assertEqual(parse_patch(MODIFIED_DIFF), parse_patch(MODIFIED_DIFF))

    def test_totals_sum_over_files(self) -> None:
        stat = parse_patch(MODIFIED_DIFF + MODIFIED_DIFF.replace("src/app.py", "lib/x.py"))
        self.assertEqual((stat.additions, stat.deletions), (6, 4))
        self.assertEqual(stat.paths, ("lib/x.py", "src/app.py"))


class TestParseEmptyAndBoundary(unittest.TestCase):
    def test_empty_string_gives_empty_stat(self) -> None:
        self.assertEqual(parse_patch(""), PatchStat(()))

    def test_whitespace_only_gives_empty_stat(self) -> None:
        self.assertEqual(parse_patch("\n  \n\t\n").files, ())

    def test_header_without_hunks_gives_zero_counts(self) -> None:
        (f,) = parse_patch("diff --git a/e.txt b/e.txt\nindex 1..2 100644\n").files
        self.assertEqual((f.status, f.additions, f.deletions), (MODIFIED, 0, 0))

    def test_hunk_with_zero_length_old_side(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -0,0 +1,3 @@\n+a\n+b\n+c\n"
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (3, 0))

    def test_large_counts_are_exact(self) -> None:
        n = 5000
        body = "".join(f"+{i}\n" for i in range(n))
        diff = f"diff --git a/big b/big\n--- /dev/null\n+++ b/big\n@@ -0,0 +1,{n} @@\n{body}"
        (f,) = parse_patch(diff).files
        self.assertEqual(f.additions, n)

    def test_text_without_trailing_newline_is_accepted(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b"
        (f,) = parse_patch(diff).files
        self.assertEqual((f.additions, f.deletions), (1, 1))


class TestParseMalformed(unittest.TestCase):
    def assert_parse_error(self, diff: str) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch(diff)

    def test_content_before_first_header(self) -> None:
        self.assert_parse_error("+stray line\ndiff --git a/f b/f\n")

    def test_unrecognized_line_between_headers(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\nwhatever this is\n")

    def test_malformed_hunk_header(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ nonsense @@\n")

    def test_hunk_with_more_lines_than_header_allows(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_hunk_truncated_before_counts_are_met(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n")

    def test_invalid_hunk_line_marker(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n*a\n+b\n")

    def test_file_header_without_prefix(self) -> None:
        self.assert_parse_error("diff --git a/f b/f\n--- f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n")

    def test_diff_header_without_b_side(self) -> None:
        self.assert_parse_error("diff --git a/only\n")

    def test_absolute_path_is_rejected(self) -> None:
        self.assert_parse_error("diff --git a//etc/passwd b//etc/passwd\n")

    def test_parent_traversal_is_rejected(self) -> None:
        self.assert_parse_error("diff --git a/../x b/../x\n")

    def test_nul_byte_is_rejected(self) -> None:
        self.assert_parse_error("diff --git a/f\x00 b/f\x00\n")

    def test_bad_quoted_escape_is_rejected(self) -> None:
        self.assert_parse_error('diff --git "a/\\q" "b/\\q"\n')

    def test_unterminated_quoted_path_is_rejected(self) -> None:
        self.assert_parse_error('diff --git "a/x b/x\n')

    def test_duplicate_path_is_rejected(self) -> None:
        diff = dedent(
            """
            diff --git a/f b/f
            --- a/f
            +++ b/f
            @@ -1 +1 @@
            -a
            +b
            diff --git a/f b/f
            --- a/f
            +++ b/f
            @@ -1 +1 @@
            -a
            +b
            """
        )
        with self.assertRaises(PatchStatError):
            parse_patch(diff)

    def test_parse_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(PatchParseError, PatchStatError))
        self.assertTrue(issubclass(PatchStatError, ValueError))


class TestParseWrongTypes(unittest.TestCase):
    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch(b"diff --git a/f b/f\n")  # type: ignore[arg-type]

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch(None)  # type: ignore[arg-type]

    def test_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch([MODIFIED_DIFF])  # type: ignore[arg-type]


class TestFileStatValidation(unittest.TestCase):
    def test_valid_record_round_trips(self) -> None:
        f = FileStat(path="a", status=ADDED, additions=1, deletions=0)
        self.assertEqual(f.paths, ("a",))

    def test_rename_paths_include_both_sides(self) -> None:
        f = FileStat(path="new", status=RENAMED, additions=0, deletions=0, old_path="old")
        self.assertEqual(f.paths, ("old", "new"))

    def test_empty_path_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="", status=ADDED, additions=0, deletions=0)

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path=["a"], status=ADDED, additions=0, deletions=0)  # type: ignore[arg-type]

    def test_unknown_status_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status="changed", additions=0, deletions=0)

    def test_negative_count_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status=ADDED, additions=-1, deletions=0)

    def test_bool_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status=ADDED, additions=True, deletions=0)

    def test_float_count_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status=ADDED, additions=1.0, deletions=0)  # type: ignore[arg-type]

    def test_huge_int_count_is_accepted_exactly(self) -> None:
        big = 10**400
        f = FileStat(path="a", status=ADDED, additions=big, deletions=0)
        self.assertEqual(f.additions, big)

    def test_non_bool_binary_rejected(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(path="a", status=ADDED, additions=0, deletions=0, binary=1)  # type: ignore[arg-type]

    def test_rename_requires_old_path(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status=RENAMED, additions=0, deletions=0)

    def test_old_path_requires_rename_or_copy(self) -> None:
        with self.assertRaises(PatchStatError):
            FileStat(path="a", status=MODIFIED, additions=0, deletions=0, old_path="b")

    def test_is_frozen(self) -> None:
        f = FileStat(path="a", status=ADDED, additions=0, deletions=0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.path = "b"  # type: ignore[misc]


class TestPatchStatValidation(unittest.TestCase):
    def test_list_of_files_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat([])  # type: ignore[arg-type]

    def test_non_file_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(("a",))  # type: ignore[arg-type]

    def test_unsorted_files_rejected(self) -> None:
        b = FileStat(path="b", status=ADDED, additions=0, deletions=0)
        a = FileStat(path="a", status=ADDED, additions=0, deletions=0)
        with self.assertRaises(PatchStatError):
            PatchStat((b, a))

    def test_duplicate_paths_rejected(self) -> None:
        a = FileStat(path="a", status=ADDED, additions=0, deletions=0)
        with self.assertRaises(PatchStatError):
            PatchStat((a, a))

    def test_empty_default(self) -> None:
        self.assertEqual(PatchStat().files, ())
        self.assertEqual(PatchStat().paths, ())


class TestIsAllowedPath(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(is_allowed_path("src/a.py", ["src/a.py"]))
        self.assertFalse(is_allowed_path("src/ab.py", ["src/a.py"]))

    def test_directory_prefix_entry(self) -> None:
        self.assertTrue(is_allowed_path("docs/x/y.md", ["docs/"]))
        self.assertFalse(is_allowed_path("docs2/y.md", ["docs/"]))

    def test_glob_entry(self) -> None:
        self.assertTrue(is_allowed_path("tests/test_a.py", ["tests/test_*.py"]))
        self.assertFalse(is_allowed_path("tests/conftest.py", ["tests/test_*.py"]))

    def test_empty_allowlist_allows_nothing(self) -> None:
        self.assertFalse(is_allowed_path("a", []))

    def test_any_entry_is_enough(self) -> None:
        self.assertTrue(is_allowed_path("b", ["a", "b"]))

    def test_generator_allowlist_is_accepted(self) -> None:
        self.assertTrue(is_allowed_path("b", (e for e in ["a", "b"])))

    def test_invalid_path_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            is_allowed_path("../x", ["x"])

    def test_non_string_path_rejected(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed_path(None, ["x"])  # type: ignore[arg-type]

    def test_string_allowlist_rejected(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed_path("a", "a")  # type: ignore[arg-type]

    def test_non_string_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed_path("a", [1])  # type: ignore[list-item]

    def test_empty_entry_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            is_allowed_path("a", [""])

    def test_absolute_entry_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            is_allowed_path("a", ["/a"])

    def test_traversal_entry_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            is_allowed_path("a", ["src/../a"])

    def test_non_iterable_allowlist_rejected(self) -> None:
        with self.assertRaises(TypeError):
            is_allowed_path("a", 5)  # type: ignore[arg-type]


class TestDisallowedPaths(unittest.TestCase):
    def test_reports_sorted_unallowed_paths(self) -> None:
        stat = parse_patch(
            dedent(
                """
                diff --git a/z.py b/z.py
                --- a/z.py
                +++ b/z.py
                @@ -1 +1 @@
                -a
                +b
                diff --git a/src/ok.py b/src/ok.py
                --- a/src/ok.py
                +++ b/src/ok.py
                @@ -1 +1 @@
                -a
                +b
                """
            )
        )
        self.assertEqual(disallowed_paths(stat, ["src/"]), ("z.py",))

    def test_empty_when_everything_allowed(self) -> None:
        stat = parse_patch(MODIFIED_DIFF)
        self.assertEqual(disallowed_paths(stat, ["src/app.py"]), ())

    def test_rename_needs_both_sides_allowed(self) -> None:
        stat = parse_patch(
            dedent(
                """
                diff --git a/src/a.py b/docs/b.py
                similarity index 100%
                rename from src/a.py
                rename to docs/b.py
                """
            )
        )
        self.assertEqual(disallowed_paths(stat, ["src/"]), ("docs/b.py",))
        self.assertEqual(disallowed_paths(stat, ["src/", "docs/"]), ())

    def test_accepts_iterable_of_file_stats(self) -> None:
        files = [FileStat(path="a", status=ADDED, additions=0, deletions=0)]
        self.assertEqual(disallowed_paths(files, []), ("a",))

    def test_empty_stat_gives_empty_result(self) -> None:
        self.assertEqual(disallowed_paths(PatchStat(), []), ())

    def test_wrong_stat_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(MODIFIED_DIFF, ["src/"])  # type: ignore[arg-type]

    def test_non_file_stat_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(["a"], ["x"])  # type: ignore[list-item]

    def test_invalid_allowlist_rejected(self) -> None:
        with self.assertRaises(PatchStatError):
            disallowed_paths(PatchStat(), [""])

    def test_non_iterable_allowlist_rejected(self) -> None:
        with self.assertRaises(TypeError):
            disallowed_paths(PatchStat(), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
