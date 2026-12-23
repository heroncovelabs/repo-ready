import textwrap
import unittest

from repo_ready.diff_line_stats_counter_m23p1 import (
    DiffLineStats,
    DiffParseError,
    FileDiffStats,
    count_diff_line_stats,
)


def stats(text: str) -> DiffLineStats:
    return count_diff_line_stats(textwrap.dedent(text).lstrip("\n"))


MODIFIED_DIFF = """
    diff --git a/src/app.py b/src/app.py
    index 1111111..2222222 100644
    --- a/src/app.py
    +++ b/src/app.py
    @@ -1,3 +1,4 @@
     keep
    -old
    +new
    +extra
     tail
"""

ADDED_DIFF = """
    diff --git a/docs/new.md b/docs/new.md
    new file mode 100644
    index 0000000..3333333
    --- /dev/null
    +++ b/docs/new.md
    @@ -0,0 +1,2 @@
    +line one
    +line two
"""

DELETED_DIFF = """
    diff --git a/old.txt b/old.txt
    deleted file mode 100644
    index 4444444..0000000
    --- a/old.txt
    +++ /dev/null
    @@ -1,3 +0,0 @@
    -a
    -b
    -c
"""


class TestHappyPaths(unittest.TestCase):
    def test_modified_file(self) -> None:
        result = stats(MODIFIED_DIFF)
        self.assertEqual(
            result.files,
            (FileDiffStats("src/app.py", None, "modified", 2, 1),),
        )
        self.assertEqual(result.total_added, 2)
        self.assertEqual(result.total_deleted, 1)

    def test_added_file(self) -> None:
        result = stats(ADDED_DIFF)
        self.assertEqual(
            result.files, (FileDiffStats("docs/new.md", None, "added", 2, 0),)
        )

    def test_deleted_file(self) -> None:
        result = stats(DELETED_DIFF)
        self.assertEqual(
            result.files, (FileDiffStats("old.txt", None, "deleted", 0, 3),)
        )

    def test_pure_rename_without_hunks(self) -> None:
        result = stats(
            """
            diff --git a/lib/a.py b/lib/b.py
            similarity index 100%
            rename from lib/a.py
            rename to lib/b.py
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("lib/b.py", "lib/a.py", "renamed", 0, 0),)
        )

    def test_rename_with_changes(self) -> None:
        result = stats(
            """
            diff --git a/one.py b/two.py
            similarity index 80%
            rename from one.py
            rename to two.py
            index 5555555..6666666 100644
            --- a/one.py
            +++ b/two.py
            @@ -1,2 +1,2 @@
            -x = 1
            +x = 2
             y = 3
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("two.py", "one.py", "renamed", 1, 1),)
        )

    def test_copied_file(self) -> None:
        result = stats(
            """
            diff --git a/base.cfg b/copy.cfg
            similarity index 100%
            copy from base.cfg
            copy to copy.cfg
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("copy.cfg", "base.cfg", "copied", 0, 0),)
        )

    def test_multiple_files_sorted_and_summarised(self) -> None:
        text = DELETED_DIFF + MODIFIED_DIFF + ADDED_DIFF
        result = stats(text)
        self.assertEqual(
            [item.path for item in result.files],
            ["docs/new.md", "old.txt", "src/app.py"],
        )
        self.assertEqual(result.total_added, 4)
        self.assertEqual(result.total_deleted, 4)
        self.assertEqual(
            result.status_counts,
            {"added": 1, "copied": 0, "deleted": 1, "modified": 1, "renamed": 0},
        )

    def test_output_is_independent_of_section_order(self) -> None:
        forward = stats(MODIFIED_DIFF + ADDED_DIFF + DELETED_DIFF)
        backward = stats(DELETED_DIFF + ADDED_DIFF + MODIFIED_DIFF)
        self.assertEqual(forward, backward)
        self.assertEqual(forward.to_dict(), backward.to_dict())

    def test_to_dict(self) -> None:
        self.assertEqual(
            stats(MODIFIED_DIFF).to_dict(),
            {
                "files": [
                    {
                        "path": "src/app.py",
                        "old_path": None,
                        "status": "modified",
                        "added_lines": 2,
                        "deleted_lines": 1,
                        "binary": False,
                    }
                ],
                "total_added": 2,
                "total_deleted": 1,
                "status_counts": {
                    "added": 0,
                    "copied": 0,
                    "deleted": 0,
                    "modified": 1,
                    "renamed": 0,
                },
            },
        )

    def test_multiple_hunks_in_one_file(self) -> None:
        result = stats(
            """
            diff --git a/m.py b/m.py
            --- a/m.py
            +++ b/m.py
            @@ -1,2 +1,2 @@
            -a
            +b
             c
            @@ -10 +10,2 @@
             d
            +e
            """
        )
        self.assertEqual(result.files, (FileDiffStats("m.py", None, "modified", 2, 1),))


class TestEdgeCases(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        self.assertEqual(count_diff_line_stats(""), DiffLineStats(files=()))
        self.assertEqual(count_diff_line_stats("\n\n").files, ())
        self.assertEqual(count_diff_line_stats("").total_added, 0)

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        result = stats(
            """
            diff --git a/notes.txt b/notes.txt
            --- a/notes.txt
            +++ b/notes.txt
            @@ -1,2 +1,2 @@
            ---- a/fake
            ++++ b/fake
             diff --git a/x b/x
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("notes.txt", None, "modified", 1, 1),)
        )

    def test_no_newline_marker_is_ignored(self) -> None:
        result = stats(
            """
            diff --git a/f b/f
            --- a/f
            +++ b/f
            @@ -1 +1 @@
            -old
            \\ No newline at end of file
            +new
            \\ No newline at end of file
            """
        )
        self.assertEqual(result.files, (FileDiffStats("f", None, "modified", 1, 1),))

    def test_blank_context_line_without_leading_space(self) -> None:
        text = (
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n"
            "@@ -1,3 +1,3 @@\n-a\n+b\n\n c\n"
        )
        result = count_diff_line_stats(text)
        self.assertEqual(result.files, (FileDiffStats("f", None, "modified", 1, 1),))

    def test_binary_file(self) -> None:
        result = stats(
            """
            diff --git a/img.png b/img.png
            new file mode 100644
            index 0000000..7777777
            Binary files /dev/null and b/img.png differ
            """
        )
        self.assertEqual(
            result.files,
            (FileDiffStats("img.png", None, "added", 0, 0, binary=True),),
        )

    def test_mode_only_change(self) -> None:
        result = stats(
            """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("run.sh", None, "modified", 0, 0),)
        )

    def test_paths_with_spaces(self) -> None:
        result = stats(
            """
            diff --git a/my dir/b/file.txt b/my dir/b/file.txt
            deleted file mode 100644
            """
        )
        self.assertEqual(
            result.files, (FileDiffStats("my dir/b/file.txt", None, "deleted", 0, 0),)
        )

    def test_quoted_paths_are_decoded(self) -> None:
        result = stats(
            r"""
            diff --git "a/caf\303\251.txt" "b/caf\303\251.txt"
            --- "a/caf\303\251.txt"
            +++ "b/caf\303\251.txt"
            @@ -1 +1 @@
            -x
            +y
            """
        )
        self.assertEqual(result.files[0].path, "café.txt")

    def test_timestamps_after_file_headers_are_dropped(self) -> None:
        result = stats(
            """
            diff --git a/t.txt b/t.txt
            --- a/t.txt\t2024-01-01 00:00:00
            +++ b/t.txt\t2024-01-02 00:00:00
            @@ -1 +1,2 @@
             x
            +y
            """
        )
        self.assertEqual(result.files, (FileDiffStats("t.txt", None, "modified", 1, 0),))

    def test_preamble_before_first_section_is_ignored(self) -> None:
        text = "From abc Mon Sep 17 00:00:00 2001\nSubject: change\n\n" + (
            textwrap.dedent(MODIFIED_DIFF).lstrip("\n")
        )
        self.assertEqual(count_diff_line_stats(text), stats(MODIFIED_DIFF))

    def test_crlf_line_endings(self) -> None:
        text = textwrap.dedent(MODIFIED_DIFF).lstrip("\n").replace("\n", "\r\n")
        self.assertEqual(count_diff_line_stats(text), stats(MODIFIED_DIFF))


class TestErrorPaths(unittest.TestCase):
    def test_non_string_input(self) -> None:
        for value in (None, b"diff", 42, ["diff --git a/x b/x"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    count_diff_line_stats(value)  # type: ignore[arg-type]

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DiffParseError, ValueError))

    def test_hunk_outside_section(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "outside a file section"):
            stats(
                """
                @@ -1 +1 @@
                -a
                +b
                """
            )

    def test_malformed_hunk_header(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "malformed hunk header"):
            stats(
                """
                diff --git a/f b/f
                @@ bogus @@
                """
            )

    def test_truncated_hunk_at_end_of_input(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "truncated"):
            stats(
                """
                diff --git a/f b/f
                --- a/f
                +++ b/f
                @@ -1,3 +1,3 @@
                 a
                """
            )

    def test_truncated_hunk_followed_by_next_section(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "truncated"):
            stats(
                """
                diff --git a/f b/f
                --- a/f
                +++ b/f
                @@ -1,2 +1,2 @@
                -a
                diff --git a/g b/g
                """
            )

    def test_hunk_body_exceeding_header_counts(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "does not match"):
            stats(
                """
                diff --git a/f b/f
                --- a/f
                +++ b/f
                @@ -1,1 +1,2 @@
                -a
                -b
                +c
                """
            )

    def test_malformed_diff_git_header(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "malformed diff --git header"):
            count_diff_line_stats("diff --git onlyonepath\n")

    def test_unterminated_quoted_path(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "unterminated"):
            count_diff_line_stats('diff --git "a/broken b/broken\n')

    def test_combined_diff_rejected(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "combined"):
            count_diff_line_stats("diff --cc file.txt\n")

    def test_duplicate_file_sections(self) -> None:
        with self.assertRaisesRegex(DiffParseError, "duplicate"):
            stats(MODIFIED_DIFF + MODIFIED_DIFF)

    def test_error_message_reports_line_number(self) -> None:
        with self.assertRaisesRegex(DiffParseError, r"^line 2:"):
            count_diff_line_stats("diff --git a/f b/f\n@@ nope\n")


if __name__ == "__main__":
    unittest.main()
