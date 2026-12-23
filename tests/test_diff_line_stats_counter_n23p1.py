import textwrap
import unittest

from repo_ready.diff_line_stats_counter_n23p1 import (
    FileDiffStats,
    parse_diff_line_stats,
)


def parse(text: str) -> tuple[FileDiffStats, ...]:
    return parse_diff_line_stats(textwrap.dedent(text).lstrip("\n"))


def summary(stats: tuple[FileDiffStats, ...]) -> list[tuple[str, str | None, int, int, str]]:
    return [
        (item.path, item.old_path, item.added, item.deleted, item.status)
        for item in stats
    ]


class TestEmptyAndTrivialInput(unittest.TestCase):
    def test_empty_string_has_no_files(self) -> None:
        self.assertEqual(parse_diff_line_stats(""), ())

    def test_whitespace_only_has_no_files(self) -> None:
        self.assertEqual(parse_diff_line_stats("\n\n   \n"), ())

    def test_non_diff_prose_is_ignored(self) -> None:
        self.assertEqual(parse_diff_line_stats("hello\nworld\n"), ())

    def test_rejects_non_string_input(self) -> None:
        for value in (None, b"diff --git a/x b/x", 3, ["diff"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_diff_line_stats(value)  # type: ignore[arg-type]


class TestModifiedFiles(unittest.TestCase):
    def test_single_modified_file_counts_added_and_deleted(self) -> None:
        diff = """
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
        self.assertEqual(
            summary(parse(diff)),
            [("src/app.py", "src/app.py", 3, 2, "modified")],
        )

    def test_context_only_hunk_counts_zero(self) -> None:
        diff = """
            diff --git a/a.txt b/a.txt
            --- a/a.txt
            +++ b/a.txt
            @@ -1 +1 @@
             same
        """
        self.assertEqual(summary(parse(diff)), [("a.txt", "a.txt", 0, 0, "modified")])

    def test_multiple_hunks_in_one_file_are_summed(self) -> None:
        diff = """
            diff --git a/m.py b/m.py
            --- a/m.py
            +++ b/m.py
            @@ -1,2 +1,2 @@
            -a
            +b
             c
            @@ -10,2 +10,3 @@
             x
            +y
            +z
            -w
        """
        self.assertEqual(summary(parse(diff)), [("m.py", "m.py", 3, 2, "modified")])

    def test_multiple_files_are_sorted_by_path(self) -> None:
        diff = """
            diff --git a/z.py b/z.py
            --- a/z.py
            +++ b/z.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/a/deep.py b/a/deep.py
            --- a/a/deep.py
            +++ b/a/deep.py
            @@ -0,0 +1,2 @@
            +one
            +two
        """
        self.assertEqual(
            summary(parse(diff)),
            [
                ("a/deep.py", "a/deep.py", 2, 0, "modified"),
                ("z.py", "z.py", 1, 1, "modified"),
            ],
        )

    def test_output_is_independent_of_section_order(self) -> None:
        first = """
            diff --git a/b.py b/b.py
            --- a/b.py
            +++ b/b.py
            @@ -1 +1 @@
            -x
            +y
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1 +1,2 @@
            -x
            +y
            +z
        """
        lines = textwrap.dedent(first).lstrip("\n").split("\n")
        header_indexes = [i for i, line in enumerate(lines) if line.startswith("diff --git")]
        sections = [
            "\n".join(lines[start:end])
            for start, end in zip(header_indexes, header_indexes[1:] + [len(lines)])
        ]
        forward = "\n".join(sections) + "\n"
        reverse = "\n".join(reversed(sections)) + "\n"
        self.assertEqual(parse_diff_line_stats(forward), parse_diff_line_stats(reverse))
        self.assertEqual(
            [item.path for item in parse_diff_line_stats(forward)],
            ["a.py", "b.py"],
        )

    def test_repeated_parsing_is_deterministic(self) -> None:
        diff = textwrap.dedent(
            """\
            diff --git a/k.py b/k.py
            --- a/k.py
            +++ b/k.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(parse_diff_line_stats(diff), parse_diff_line_stats(diff))


class TestAddedAndDeletedFiles(unittest.TestCase):
    def test_added_file_from_dev_null(self) -> None:
        diff = """
            diff --git a/new.txt b/new.txt
            new file mode 100644
            index 0000000..3333333
            --- /dev/null
            +++ b/new.txt
            @@ -0,0 +1,2 @@
            +first
            +second
        """
        stats = parse(diff)
        self.assertEqual(summary(stats), [("new.txt", None, 2, 0, "added")])
        self.assertFalse(stats[0].renamed)

    def test_deleted_file_reports_old_path_as_path(self) -> None:
        diff = """
            diff --git a/gone.txt b/gone.txt
            deleted file mode 100644
            index 3333333..0000000
            --- a/gone.txt
            +++ /dev/null
            @@ -1,2 +0,0 @@
            -first
            -second
        """
        self.assertEqual(
            summary(parse(diff)),
            [("gone.txt", "gone.txt", 0, 2, "deleted")],
        )

    def test_empty_new_file_without_hunks_is_added(self) -> None:
        diff = """
            diff --git a/empty.txt b/empty.txt
            new file mode 100644
            index 0000000..e69de29
        """
        self.assertEqual(summary(parse(diff)), [("empty.txt", None, 0, 0, "added")])

    def test_empty_deleted_file_without_hunks_is_deleted(self) -> None:
        diff = """
            diff --git a/empty.txt b/empty.txt
            deleted file mode 100644
            index e69de29..0000000
        """
        self.assertEqual(
            summary(parse(diff)),
            [("empty.txt", "empty.txt", 0, 0, "deleted")],
        )


class TestRenames(unittest.TestCase):
    def test_pure_rename_has_no_line_changes(self) -> None:
        diff = """
            diff --git a/old/name.py b/new/name.py
            similarity index 100%
            rename from old/name.py
            rename to new/name.py
        """
        stats = parse(diff)
        self.assertEqual(
            summary(stats),
            [("new/name.py", "old/name.py", 0, 0, "renamed")],
        )
        self.assertTrue(stats[0].renamed)

    def test_rename_with_content_changes_counts_lines(self) -> None:
        diff = """
            diff --git a/a.py b/b.py
            similarity index 80%
            rename from a.py
            rename to b.py
            index 1111111..2222222 100644
            --- a/a.py
            +++ b/b.py
            @@ -1,3 +1,3 @@
             keep
            -drop
            +add
             tail
        """
        self.assertEqual(
            summary(parse(diff)),
            [("b.py", "a.py", 1, 1, "renamed")],
        )

    def test_rename_and_plain_modification_are_distinguished(self) -> None:
        diff = """
            diff --git a/x.py b/x.py
            --- a/x.py
            +++ b/x.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/p.py b/q.py
            similarity index 100%
            rename from p.py
            rename to q.py
        """
        stats = parse(diff)
        self.assertEqual(
            summary(stats),
            [
                ("q.py", "p.py", 0, 0, "renamed"),
                ("x.py", "x.py", 1, 1, "modified"),
            ],
        )
        self.assertEqual([item.renamed for item in stats], [True, False])

    def test_rename_path_with_spaces_uses_metadata(self) -> None:
        diff = """
            diff --git a/my file.txt b/other file.txt
            similarity index 100%
            rename from my file.txt
            rename to other file.txt
        """
        self.assertEqual(
            summary(parse(diff)),
            [("other file.txt", "my file.txt", 0, 0, "renamed")],
        )

    def test_quoted_rename_paths_are_unquoted(self) -> None:
        diff = (
            'diff --git "a/tab\\tname.txt" "b/new\\"quote.txt"\n'
            "similarity index 100%\n"
            'rename from "tab\\tname.txt"\n'
            'rename to "new\\"quote.txt"\n'
        )
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [('new"quote.txt', "tab\tname.txt", 0, 0, "renamed")],
        )


class TestHunkCountingRobustness(unittest.TestCase):
    def test_removed_line_starting_with_dashes_is_content(self) -> None:
        diff = """
            diff --git a/doc.md b/doc.md
            --- a/doc.md
            +++ b/doc.md
            @@ -1,2 +1,1 @@
            ---- separator
            -x
            +y
        """
        self.assertEqual(
            summary(parse(diff)),
            [("doc.md", "doc.md", 1, 2, "modified")],
        )

    def test_added_line_starting_with_plus_plus_is_content(self) -> None:
        diff = """
            diff --git a/c.py b/c.py
            --- a/c.py
            +++ b/c.py
            @@ -0,0 +1,2 @@
            +++ not a header
            +body
        """
        self.assertEqual(summary(parse(diff)), [("c.py", "c.py", 2, 0, "modified")])

    def test_diff_like_content_inside_hunk_is_not_a_new_file(self) -> None:
        diff = """
            diff --git a/patch.diff b/patch.diff
            --- a/patch.diff
            +++ b/patch.diff
            @@ -1 +1 @@
            -diff --git a/fake b/fake
            +diff --git a/other b/other
            @@ -5 +5 @@
            -x
            +y
        """
        self.assertEqual(
            summary(parse(diff)),
            [("patch.diff", "patch.diff", 2, 2, "modified")],
        )

    def test_empty_context_line_without_leading_space_counts_as_context(self) -> None:
        diff = (
            "diff --git a/e.txt b/e.txt\n"
            "--- a/e.txt\n"
            "+++ b/e.txt\n"
            "@@ -1,3 +1,3 @@\n"
            "\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [("e.txt", "e.txt", 1, 1, "modified")],
        )

    def test_no_newline_marker_does_not_consume_counts(self) -> None:
        diff = """
            diff --git a/n.txt b/n.txt
            --- a/n.txt
            +++ b/n.txt
            @@ -1 +1 @@
            -old
            \\ No newline at end of file
            +new
            \\ No newline at end of file
        """
        self.assertEqual(summary(parse(diff)), [("n.txt", "n.txt", 1, 1, "modified")])

    def test_omitted_hunk_counts_default_to_one(self) -> None:
        diff = """
            diff --git a/one.txt b/one.txt
            --- a/one.txt
            +++ b/one.txt
            @@ -4 +4 @@
            -a
            +b
        """
        self.assertEqual(summary(parse(diff)), [("one.txt", "one.txt", 1, 1, "modified")])

    def test_crlf_content_is_kept_out_of_path_and_counts(self) -> None:
        diff = (
            "diff --git a/w.txt b/w.txt\r\n"
            "--- a/w.txt\r\n"
            "+++ b/w.txt\r\n"
            "@@ -1 +1 @@\r\n"
            "-old\r\n"
            "+new\r\n"
        )
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [("w.txt", "w.txt", 1, 1, "modified")],
        )

    def test_unicode_line_separators_inside_content_do_not_split_lines(self) -> None:
        diff = "diff --git a/u.txt b/u.txt\n--- a/u.txt\n+++ b/u.txt\n@@ -1 +1 @@\n-a\n+b\u2028c\n"
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [("u.txt", "u.txt", 1, 1, "modified")],
        )


class TestPathHandling(unittest.TestCase):
    def test_quoted_header_path_with_octal_escape_decodes_utf8(self) -> None:
        diff = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            '--- "a/caf\\303\\251.txt"\n'
            '+++ "b/caf\\303\\251.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [("café.txt", "café.txt", 1, 1, "modified")],
        )

    def test_timestamp_after_tab_is_ignored(self) -> None:
        diff = (
            "diff --git a/t.txt b/t.txt\n"
            "--- a/t.txt\t2026-01-01 00:00:00\n"
            "+++ b/t.txt\t2026-01-02 00:00:00\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        self.assertEqual(
            summary(parse_diff_line_stats(diff)),
            [("t.txt", "t.txt", 1, 1, "modified")],
        )

    def test_nested_paths_keep_directories(self) -> None:
        diff = """
            diff --git a/pkg/sub/mod.py b/pkg/sub/mod.py
            --- a/pkg/sub/mod.py
            +++ b/pkg/sub/mod.py
            @@ -1 +1 @@
            -a
            +b
        """
        self.assertEqual(
            summary(parse(diff)),
            [("pkg/sub/mod.py", "pkg/sub/mod.py", 1, 1, "modified")],
        )

    def test_mode_only_change_reports_zero_counts(self) -> None:
        diff = """
            diff --git a/run.sh b/run.sh
            old mode 100644
            new mode 100755
        """
        self.assertEqual(summary(parse(diff)), [("run.sh", "run.sh", 0, 0, "modified")])

    def test_binary_file_reports_zero_counts(self) -> None:
        diff = """
            diff --git a/img.png b/img.png
            index 1111111..2222222 100644
            Binary files a/img.png and b/img.png differ
        """
        self.assertEqual(summary(parse(diff)), [("img.png", "img.png", 0, 0, "modified")])


class TestInvalidInput(unittest.TestCase):
    def test_hunk_outside_any_file_section_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside any file section"):
            parse_diff_line_stats("@@ -1 +1 @@\n-a\n+b\n")

    def test_malformed_hunk_header_is_rejected(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ nonsense @@\n"
        with self.assertRaisesRegex(ValueError, "malformed hunk header"):
            parse_diff_line_stats(diff)

    def test_hunk_body_with_extra_added_line_is_rejected(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n+a\n+b\n"
        with self.assertRaisesRegex(ValueError, "does not match hunk header"):
            parse_diff_line_stats(diff)

    def test_hunk_body_with_unexpected_marker_is_rejected(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n?bad\n"
        with self.assertRaisesRegex(ValueError, "does not match hunk header"):
            parse_diff_line_stats(diff)

    def test_truncated_hunk_is_rejected(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n-a\n+b\n"
        with self.assertRaisesRegex(ValueError, "incomplete hunk"):
            parse_diff_line_stats(diff)

    def test_malformed_diff_git_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed diff --git header"):
            parse_diff_line_stats("diff --git nothing-here\n")

    def test_unterminated_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unterminated quoted path"):
            parse_diff_line_stats('diff --git "a/open b/open\n')

    def test_invalid_escape_in_quoted_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid escape"):
            parse_diff_line_stats('diff --git "a/\\q" "b/\\q"\n')

    def test_quoted_path_with_invalid_utf8_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "not UTF-8"):
            parse_diff_line_stats('diff --git "a/\\377" "b/\\377"\n')

    def test_empty_file_path_is_rejected(self) -> None:
        diff = "diff --git a/ b/\n--- a/\n+++ b/\n@@ -1 +1 @@\n-a\n+b\n"
        with self.assertRaisesRegex(ValueError, "empty file path"):
            parse_diff_line_stats(diff)

    def test_file_without_any_path_is_rejected(self) -> None:
        diff = "--- /dev/null\n+++ /dev/null\n"
        with self.assertRaisesRegex(ValueError, "no file path"):
            parse_diff_line_stats(diff)

    def test_error_message_names_the_offending_line(self) -> None:
        diff = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        with self.assertRaisesRegex(ValueError, "line 7"):
            parse_diff_line_stats(diff)


if __name__ == "__main__":
    unittest.main()
