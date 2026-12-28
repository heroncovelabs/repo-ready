import textwrap
import unittest

from repo_ready.d28b_diff_summary_065 import (
    DiffSummary,
    ExtensionStat,
    FileStat,
    parse_unified_diff,
    summarize_by_extension,
    summarize_diff,
)


def diff(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


MULTI_FILE = diff(
    """
    diff --git a/src/z.py b/src/z.py
    index 1111111..2222222 100644
    --- a/src/z.py
    +++ b/src/z.py
    @@ -1,3 +1,4 @@
     keep
    -old
    +new
    +extra
     tail
    diff --git a/README.MD b/README.MD
    --- a/README.MD
    +++ b/README.MD
    @@ -1 +1 @@
    -a
    +b
    diff --git a/src/a.py b/src/a.py
    --- a/src/a.py
    +++ b/src/a.py
    @@ -2,2 +2,0 @@
    -gone
    -also gone
    """
)


class TestParseUnifiedDiff(unittest.TestCase):
    def test_empty_and_blank_inputs(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n\n"), ())

    def test_metadata_only_lines_are_ignored(self) -> None:
        text = diff(
            """
            diff --git a/bin.png b/bin.png
            index 1111111..2222222 100644
            Binary files a/bin.png and b/bin.png differ
            """
        )
        self.assertEqual(parse_unified_diff(text), ())

    def test_multiple_files_sorted_by_path(self) -> None:
        self.assertEqual(
            parse_unified_diff(MULTI_FILE),
            (
                FileStat("README.MD", 1, 1),
                FileStat("src/a.py", 0, 2),
                FileStat("src/z.py", 2, 1),
            ),
        )

    def test_new_file_uses_new_path(self) -> None:
        text = diff(
            """
            --- /dev/null
            +++ b/docs/new.txt
            @@ -0,0 +1,2 @@
            +one
            +two
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("docs/new.txt", 2, 0),))

    def test_deleted_file_uses_old_path(self) -> None:
        text = diff(
            """
            --- a/old.cfg
            +++ /dev/null
            @@ -1 +0,0 @@
            -value
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("old.cfg", 0, 1),))

    def test_header_without_hunks_reports_zero_counts(self) -> None:
        text = "--- a/empty.txt\n+++ b/empty.txt\n"
        self.assertEqual(parse_unified_diff(text), (FileStat("empty.txt", 0, 0),))

    def test_repeated_sections_are_merged(self) -> None:
        text = diff(
            """
            --- a/x.py
            +++ b/x.py
            @@ -1 +1 @@
            -a
            +b
            --- a/x.py
            +++ b/x.py
            @@ -10 +10,2 @@
             c
            +d
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("x.py", 2, 1),))

    def test_multiple_hunks_in_one_file(self) -> None:
        text = diff(
            """
            --- a/m.py
            +++ b/m.py
            @@ -1,2 +1,2 @@
            -a
            +b
             c
            @@ -20,1 +20,3 @@
             d
            +e
            +f
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("m.py", 3, 1),))

    def test_header_like_body_lines_are_counted(self) -> None:
        text = diff(
            """
            --- a/notes.md
            +++ b/notes.md
            @@ -1 +1 @@
            --- removed rule
            +++ added rule
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("notes.md", 1, 1),))

    def test_no_newline_marker_and_empty_context_line(self) -> None:
        text = (
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "\n"
            "-old\n"
            "\\ No newline at end of file\n"
            "+new\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("f.txt", 1, 1),))

    def test_timestamps_and_paths_without_prefix(self) -> None:
        text = diff(
            """
            --- lib/util.c\t2024-01-01 00:00:00
            +++ lib/util.c\t2024-01-02 00:00:00
            @@ -1 +1 @@
            -x
            +y
            """
        )
        self.assertEqual(parse_unified_diff(text), (FileStat("lib/util.c", 1, 1),))

    def test_paths_are_normalized(self) -> None:
        text = "--- a/./src//x.py\n+++ b/./src//x.py\n"
        self.assertEqual(parse_unified_diff(text), (FileStat("src/x.py", 0, 0),))

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(parse_unified_diff(MULTI_FILE), parse_unified_diff(MULTI_FILE))


class TestParseUnifiedDiffErrors(unittest.TestCase):
    def assert_invalid(self, text: str, fragment: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_unified_diff(text)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input(self) -> None:
        for value in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_unified_diff(value)  # type: ignore[arg-type]

    def test_hunk_before_header(self) -> None:
        self.assert_invalid("@@ -1 +1 @@\n-a\n+b\n", "hunk before any file header")

    def test_minus_header_without_plus(self) -> None:
        self.assert_invalid("--- a/x.py\n", "not followed by '+++'")
        self.assert_invalid("--- a/x.py\n@@ -1 +1 @@\n", "not followed by '+++'")

    def test_plus_header_without_minus(self) -> None:
        self.assert_invalid("+++ b/x.py\n", "without preceding '---'")

    def test_malformed_hunk_header(self) -> None:
        self.assert_invalid("--- a/x\n+++ b/x\n@@ bogus @@\n", "malformed hunk header")

    def test_truncated_hunk(self) -> None:
        self.assert_invalid(
            "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n+b\n", "unexpected end of diff"
        )

    def test_hunk_body_exceeding_counts(self) -> None:
        self.assert_invalid(
            "--- a/x\n+++ b/x\n@@ -1,0 +1,1 @@\n-a\n", "exceeds declared line counts"
        )

    def test_unexpected_line_inside_hunk(self) -> None:
        self.assert_invalid(
            "--- a/x\n+++ b/x\n@@ -1 +1 @@\ngarbage\n", "unexpected line inside hunk"
        )

    def test_both_sides_dev_null(self) -> None:
        self.assert_invalid("--- /dev/null\n+++ /dev/null\n", "both file headers")

    def test_invalid_paths(self) -> None:
        cases = {
            "--- a/\n+++ b/\n": "empty path",
            "--- a/.\n+++ b/.\n": "empty path",
            "--- /etc/passwd\n+++ /etc/passwd\n": "absolute path",
            "--- a/../x\n+++ b/../x\n": "escapes repository",
            '--- "a/x y"\n+++ "b/x y"\n': "quoted paths",
            "--- a/x\x00y\n+++ b/x\x00y\n": "NUL",
        }
        for text, fragment in cases.items():
            with self.subTest(text=text):
                self.assert_invalid(text, fragment)


class TestSummaries(unittest.TestCase):
    def test_file_stat_extension(self) -> None:
        self.assertEqual(FileStat("a/b.PY", 0, 0).extension, ".py")
        self.assertEqual(FileStat("archive.tar.gz", 0, 0).extension, ".gz")
        self.assertEqual(FileStat("Makefile", 0, 0).extension, "")
        self.assertEqual(FileStat(".gitignore", 0, 0).extension, "")

    def test_summarize_by_extension_sorted_and_aggregated(self) -> None:
        stats = (
            FileStat("b.py", 1, 2),
            FileStat("Makefile", 3, 0),
            FileStat("a.PY", 4, 1),
            FileStat("c.md", 0, 5),
        )
        self.assertEqual(
            summarize_by_extension(stats),
            (
                ExtensionStat("", 1, 3, 0),
                ExtensionStat(".md", 1, 0, 5),
                ExtensionStat(".py", 2, 5, 3),
            ),
        )

    def test_summarize_by_extension_empty(self) -> None:
        self.assertEqual(summarize_by_extension([]), ())

    def test_summarize_by_extension_rejects_non_file_stats(self) -> None:
        with self.assertRaises(TypeError):
            summarize_by_extension([("a.py", 1, 1)])  # type: ignore[list-item]

    def test_summarize_diff(self) -> None:
        self.assertEqual(
            summarize_diff(MULTI_FILE),
            DiffSummary(
                files=(
                    FileStat("README.MD", 1, 1),
                    FileStat("src/a.py", 0, 2),
                    FileStat("src/z.py", 2, 1),
                ),
                extensions=(
                    ExtensionStat(".md", 1, 1, 1),
                    ExtensionStat(".py", 2, 2, 3),
                ),
                added=3,
                removed=4,
            ),
        )

    def test_summarize_diff_empty(self) -> None:
        self.assertEqual(summarize_diff(""), DiffSummary((), (), 0, 0))

    def test_summarize_diff_propagates_errors(self) -> None:
        with self.assertRaises(TypeError):
            summarize_diff(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            summarize_diff("@@ -1 +1 @@\n")


if __name__ == "__main__":
    unittest.main()
