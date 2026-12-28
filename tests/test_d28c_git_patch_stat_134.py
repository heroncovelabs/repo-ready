import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_134 import (
    FileStat,
    PatchParseError,
    PatchStat,
    check_allowlist,
    parse_patch_stat,
)

MODIFY = """diff --git a/src/a.py b/src/a.py
index 1111111..2222222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,3 +1,4 @@ def f():
 x
-y
+z
+w
 end
"""

ADD = """diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+a
+b
\\ No newline at end of file
"""

DELETE = """diff --git a/gone.txt b/gone.txt
deleted file mode 100644
--- a/gone.txt
+++ /dev/null
@@ -1 +0,0 @@
-bye
"""

RENAME = """diff --git a/old name.txt b/new/name.txt
similarity index 90%
rename from old name.txt
rename to new/name.txt
--- a/old name.txt
+++ b/new/name.txt
@@ -1 +1 @@
-a
+b
"""

BINARY = """diff --git a/img.png b/img.png
index 1..2 100644
Binary files a/img.png and b/img.png differ
"""

MODE_ONLY = """diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""


def stat_of(text: str) -> FileStat:
    result = parse_patch_stat(text)
    assert len(result.files) == 1
    return result.files[0]


def record(**overrides: object) -> dict:
    base: dict = dict(
        old_path="a.txt",
        new_path="a.txt",
        status="modified",
        additions=1,
        deletions=1,
        similarity=None,
        binary=False,
    )
    base.update(overrides)
    return base


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_text_gives_no_files(self) -> None:
        self.assertEqual(parse_patch_stat(""), PatchStat(files=()))

    def test_only_blank_lines_give_no_files(self) -> None:
        self.assertEqual(parse_patch_stat("\n\n\n").files, ())

    def test_patch_without_trailing_newline(self) -> None:
        self.assertEqual(stat_of(MODIFY.rstrip("\n")).additions, 2)

    def test_empty_hunk_counts_are_allowed(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -0,0 +0,0 @@\n"
        self.assertEqual(stat_of(text).additions, 0)

    def test_hunk_with_count_one_defaults(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -4 +4 @@\n-a\n+b\n"
        result = stat_of(text)
        self.assertEqual((result.additions, result.deletions), (1, 1))

    def test_multiple_hunks_are_summed(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
            "@@ -1 +1 @@\n-a\n+b\n"
            "@@ -10,2 +10,3 @@\n c\n-x\n+d\n+e\n"
        )
        result = stat_of(text)
        self.assertEqual((result.additions, result.deletions), (3, 2))


class TestHappyPaths(unittest.TestCase):
    def test_modified_file_counts(self) -> None:
        result = stat_of(MODIFY)
        self.assertEqual(result.status, "modified")
        self.assertEqual((result.additions, result.deletions), (2, 1))
        self.assertEqual(result.path, "src/a.py")
        self.assertFalse(result.binary)
        self.assertIsNone(result.similarity)

    def test_added_file(self) -> None:
        result = stat_of(ADD)
        self.assertEqual(result.status, "added")
        self.assertIsNone(result.old_path)
        self.assertEqual(result.new_path, "new.txt")
        self.assertEqual((result.additions, result.deletions), (2, 0))

    def test_deleted_file_path_is_old_path(self) -> None:
        result = stat_of(DELETE)
        self.assertEqual(result.status, "deleted")
        self.assertIsNone(result.new_path)
        self.assertEqual(result.path, "gone.txt")
        self.assertEqual((result.additions, result.deletions), (0, 1))

    def test_rename_detected_with_similarity(self) -> None:
        result = stat_of(RENAME)
        self.assertEqual(result.status, "renamed")
        self.assertEqual(result.old_path, "old name.txt")
        self.assertEqual(result.new_path, "new/name.txt")
        self.assertEqual(result.similarity, 90)
        self.assertEqual((result.additions, result.deletions), (1, 1))

    def test_copy_detected(self) -> None:
        text = (
            "diff --git a/src.txt b/dst.txt\n"
            "similarity index 100%\n"
            "copy from src.txt\n"
            "copy to dst.txt\n"
        )
        result = stat_of(text)
        self.assertEqual(result.status, "copied")
        self.assertEqual((result.old_path, result.new_path), ("src.txt", "dst.txt"))
        self.assertEqual(result.similarity, 100)

    def test_pure_rename_has_no_hunks(self) -> None:
        text = (
            "diff --git a/a b/b\nsimilarity index 100%\nrename from a\nrename to b\n"
        )
        result = stat_of(text)
        self.assertEqual(result.status, "renamed")
        self.assertEqual((result.additions, result.deletions), (0, 0))

    def test_binary_file_has_zero_counts(self) -> None:
        result = stat_of(BINARY)
        self.assertTrue(result.binary)
        self.assertEqual((result.additions, result.deletions), (0, 0))

    def test_git_binary_patch_is_binary(self) -> None:
        text = (
            "diff --git a/b.bin b/b.bin\nnew file mode 100644\n"
            "index 0000000..1234567\nGIT binary patch\nliteral 3\nabc\n\n"
        )
        result = stat_of(text)
        self.assertTrue(result.binary)
        self.assertEqual(result.status, "added")

    def test_mode_only_change_is_modified_with_zero_counts(self) -> None:
        result = stat_of(MODE_ONLY)
        self.assertEqual(result.status, "modified")
        self.assertEqual((result.additions, result.deletions), (0, 0))

    def test_no_newline_marker_is_not_counted(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
            "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
            "\\ No newline at end of file\n"
        )
        result = stat_of(text)
        self.assertEqual((result.additions, result.deletions), (1, 1))

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
            "@@ -1 +1 @@\n--- old\n+++ new\n"
        )
        result = stat_of(text)
        self.assertEqual((result.additions, result.deletions), (1, 1))

    def test_crlf_content_lines_count(self) -> None:
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\r\n+b\r\n"
        result = stat_of(text)
        self.assertEqual((result.additions, result.deletions), (1, 1))

    def test_quoted_path_is_decoded(self) -> None:
        text = 'diff --git "a/tab\\tname" "b/tab\\tname"\nold mode 100644\nnew mode 100755\n'
        self.assertEqual(stat_of(text).path, "tab\tname")

    def test_octal_escape_in_quoted_path_is_decoded(self) -> None:
        text = 'diff --git "a/caf\\303\\251" "b/caf\\303\\251"\nold mode 100644\nnew mode 100755\n'
        self.assertEqual(stat_of(text).path, "caf\u00e9")

    def test_timestamp_after_plus_minus_is_ignored(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\t2024-01-01\n+++ b/x\t2024-01-02\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(stat_of(text).path, "x")

    def test_blank_lines_between_records_are_ignored(self) -> None:
        result = parse_patch_stat("\n" + MODIFY + "\n" + DELETE + "\n")
        self.assertEqual(len(result.files), 2)


class TestOrdering(unittest.TestCase):
    def test_files_sorted_by_path(self) -> None:
        result = parse_patch_stat(MODIFY + DELETE + ADD)
        self.assertEqual([f.path for f in result.files], ["gone.txt", "new.txt", "src/a.py"])

    def test_output_is_independent_of_input_order(self) -> None:
        forward = parse_patch_stat(MODIFY + ADD + DELETE)
        backward = parse_patch_stat(DELETE + ADD + MODIFY)
        self.assertEqual(forward, backward)

    def test_repeated_parse_is_identical(self) -> None:
        self.assertEqual(parse_patch_stat(MODIFY + RENAME), parse_patch_stat(MODIFY + RENAME))

    def test_totals(self) -> None:
        result = parse_patch_stat(MODIFY + ADD + DELETE + RENAME)
        self.assertEqual(result.total_additions, 2 + 2 + 0 + 1)
        self.assertEqual(result.total_deletions, 1 + 0 + 1 + 1)


class TestMalformedPatches(unittest.TestCase):
    def assertParseError(self, text: str) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch_stat(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_stat(b"diff --git a/x b/x\n")  # type: ignore[arg-type]

    def test_rejects_none(self) -> None:
        with self.assertRaises(TypeError):
            parse_patch_stat(None)  # type: ignore[arg-type]

    def test_rejects_text_before_first_header(self) -> None:
        self.assertParseError("hello\n" + MODIFY)

    def test_rejects_unknown_line_in_record(self) -> None:
        self.assertParseError(MODIFY.replace("index 1111111", "bogus line"))

    def test_rejects_malformed_hunk_header(self) -> None:
        self.assertParseError(MODIFY.replace("@@ -1,3 +1,4 @@", "@@ -x +1 @@"))

    def test_rejects_truncated_hunk(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n"
        )

    def test_rejects_hunk_with_extra_lines(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        )

    def test_rejects_unexpected_line_inside_hunk(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\njunk\n"
        )

    def test_rejects_empty_line_inside_hunk(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n\n+b\n"
        )

    def test_rejects_minus_path_disagreeing_with_header(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/y\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        )

    def test_rejects_plus_path_disagreeing_with_header(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n"
        )

    def test_rejects_minus_without_plus(self) -> None:
        self.assertParseError("diff --git a/x b/x\n--- a/x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_rejects_duplicate_minus_line(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\n--- a/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        )

    def test_rejects_rename_without_similarity(self) -> None:
        self.assertParseError("diff --git a/a b/b\nrename from a\nrename to b\n")

    def test_rejects_rename_missing_destination(self) -> None:
        self.assertParseError("diff --git a/a b/b\nsimilarity index 90%\nrename from a\n")

    def test_rejects_similarity_above_100(self) -> None:
        self.assertParseError(
            "diff --git a/a b/b\nsimilarity index 101%\nrename from a\nrename to b\n"
        )

    def test_rejects_rename_and_copy_together(self) -> None:
        self.assertParseError(
            "diff --git a/a b/b\nsimilarity index 90%\n"
            "rename from a\nrename to b\ncopy from a\ncopy to b\n"
        )

    def test_rejects_new_and_deleted_together(self) -> None:
        self.assertParseError(
            "diff --git a/x b/x\nnew file mode 100644\ndeleted file mode 100644\n"
        )

    def test_rejects_paths_changing_without_rename(self) -> None:
        self.assertParseError("diff --git a/x b/y\n--- a/x\n+++ b/y\n@@ -1 +1 @@\n-a\n+b\n")

    def test_rejects_header_without_prefixes(self) -> None:
        self.assertParseError("diff --git x x\n--- x\n+++ x\n@@ -1 +1 @@\n-a\n+b\n")

    def test_rejects_absolute_path(self) -> None:
        self.assertParseError(
            "diff --git a//etc/x b//etc/x\n--- a//etc/x\n+++ b//etc/x\n@@ -1 +1 @@\n-a\n+b\n"
        )

    def test_rejects_parent_segment_path(self) -> None:
        self.assertParseError(
            "diff --git a/../x b/../x\n--- a/../x\n+++ b/../x\n@@ -1 +1 @@\n-a\n+b\n"
        )

    def test_rejects_unterminated_quoted_path(self) -> None:
        self.assertParseError('diff --git "a/x b/x\n')

    def test_rejects_invalid_escape_in_quoted_path(self) -> None:
        self.assertParseError('diff --git "a/\\q" "b/\\q"\nold mode 100644\nnew mode 100755\n')

    def test_rejects_non_utf8_quoted_path(self) -> None:
        self.assertParseError('diff --git "a/\\377" "b/\\377"\nold mode 100644\nnew mode 100755\n')

    def test_rejects_malformed_mode_line(self) -> None:
        self.assertParseError("diff --git a/x b/x\nnew file mode 64x\n")

    def test_rejects_malformed_index_is_unrecognised(self) -> None:
        self.assertParseError("diff --git a/x b/x\nindex zz\n")


class TestRecordValidation(unittest.TestCase):
    def test_valid_record_constructs(self) -> None:
        self.assertEqual(FileStat(**record()).path, "a.txt")

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            FileStat(**record()).additions = 5  # type: ignore[misc]

    def test_rejects_unknown_status(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="copy-ish"))

    def test_rejects_non_string_status(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(**record(status=1))

    def test_rejects_bool_count(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(**record(additions=True))

    def test_rejects_float_count(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(**record(deletions=1.0))

    def test_rejects_negative_count(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(additions=-1))

    def test_rejects_similarity_out_of_range(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="renamed", old_path="a", new_path="b", similarity=101))

    def test_rejects_similarity_on_modified(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(similarity=50))

    def test_rejects_rename_without_similarity(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="renamed", old_path="a", new_path="b"))

    def test_rejects_rename_to_same_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="renamed", old_path="a", new_path="a", similarity=90))

    def test_rejects_modified_with_different_paths(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(old_path="a", new_path="b"))

    def test_rejects_added_with_old_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="added", old_path="a", new_path="a"))

    def test_rejects_deleted_with_new_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(status="deleted", old_path="a", new_path="a"))

    def test_rejects_record_without_any_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(old_path=None, new_path=None, status="added"))

    def test_rejects_non_string_path(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(**record(new_path=["a.txt"]))

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(ValueError):
            FileStat(**record(old_path="", new_path=""))

    def test_rejects_non_bool_binary(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(**record(binary=0))

    def test_patchstat_rejects_non_tuple(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(files=[])  # type: ignore[arg-type]

    def test_patchstat_rejects_foreign_records(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat(files=(record(),))  # type: ignore[arg-type]

    def test_patchstat_rejects_duplicate_paths(self) -> None:
        one = FileStat(**record())
        with self.assertRaises(ValueError):
            PatchStat(files=(one, one))

    def test_patchstat_sorts_direct_construction(self) -> None:
        b = FileStat(**record(old_path="b", new_path="b"))
        a = FileStat(**record(old_path="a", new_path="a"))
        self.assertEqual(PatchStat(files=(b, a)).files, (a, b))


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch_stat(MODIFY + ADD + DELETE + RENAME)

    def test_all_allowed_returns_empty(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ["*"]), ())

    def test_disallowed_paths_sorted(self) -> None:
        self.assertEqual(
            check_allowlist(self.stat, ["src/*"]),
            ("gone.txt", "new.txt", "new/name.txt", "old name.txt"),
        )

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(len(check_allowlist(self.stat, [])), 5)

    def test_rename_needs_both_sides_allowed(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ["new/*", "old name.txt"]), ("gone.txt", "new.txt", "src/a.py"))

    def test_patterns_accept_any_iterable(self) -> None:
        self.assertEqual(check_allowlist(self.stat, iter(["*"])), ())

    def test_empty_stat_has_no_violations(self) -> None:
        self.assertEqual(check_allowlist(PatchStat(), []), ())

    def test_rejects_non_patchstat(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFY, ["*"])  # type: ignore[arg-type]

    def test_rejects_single_string_as_patterns(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, "*")

    def test_rejects_none_patterns(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, None)  # type: ignore[arg-type]

    def test_rejects_non_string_pattern(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, [1])  # type: ignore[list-item]

    def test_rejects_empty_pattern(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(self.stat, [""])

    def test_rejects_absolute_pattern(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(self.stat, ["/src/*"])


if __name__ == "__main__":
    unittest.main()
