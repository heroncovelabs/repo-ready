import unittest

from repo_ready.d28b_diff_summary_085 import (
    DiffParseError,
    DiffSummary,
    ExtensionStat,
    FileDiffStat,
    extension_of,
    parse_unified_diff,
    summarize_diff,
)

MULTI_FILE_DIFF = """\
diff --git a/src/zeta.py b/src/zeta.py
index 1111111..2222222 100644
--- a/src/zeta.py
+++ b/src/zeta.py
@@ -1,3 +1,4 @@ def zeta():
 keep
-old
+new
+extra
 keep
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -10,2 +10,1 @@
-gone
 stays
diff --git a/src/alpha.py b/src/alpha.py
--- a/src/alpha.py
+++ b/src/alpha.py
@@ -0,0 +1,2 @@
+one
+two
"""


class TestExtensionOf(unittest.TestCase):
    def test_examples(self) -> None:
        cases = {
            "src/app.py": ".py",
            "docs/README.MD": ".md",
            "archive.tar.gz": ".gz",
            "Makefile": "",
            ".gitignore": "",
            "dir.d/file": "",
        }
        for path, expected in cases.items():
            with self.subTest(path=path):
                self.assertEqual(extension_of(path), expected)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(None)  # type: ignore[arg-type]


class TestParseUnifiedDiff(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(parse_unified_diff(""), ())
        self.assertEqual(parse_unified_diff("\n"), ())

    def test_multi_file_sorted_by_path(self) -> None:
        self.assertEqual(
            parse_unified_diff(MULTI_FILE_DIFF),
            (
                FileDiffStat("README.md", added=0, removed=1),
                FileDiffStat("src/alpha.py", added=2, removed=0),
                FileDiffStat("src/zeta.py", added=2, removed=1),
            ),
        )

    def test_file_stat_properties(self) -> None:
        stat = FileDiffStat("pkg/Mod.PY", added=3, removed=2)
        self.assertEqual(stat.extension, ".py")
        self.assertEqual(stat.changed, 5)

    def test_header_lookalike_content_is_counted(self) -> None:
        diff = (
            "--- a/notes.txt\n"
            "+++ b/notes.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- removed dashes\n"
            "+++ added pluses\n"
            "-x\n"
            "+y\n"
        )
        self.assertEqual(
            parse_unified_diff(diff),
            (FileDiffStat("notes.txt", added=2, removed=2),),
        )

    def test_new_and_deleted_files(self) -> None:
        diff = (
            "--- /dev/null\n"
            "+++ b/new.rs\n"
            "@@ -0,0 +1 @@\n"
            "+fn main() {}\n"
            "--- a/old.rs\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-a\n"
            "-b\n"
        )
        self.assertEqual(
            parse_unified_diff(diff),
            (
                FileDiffStat("new.rs", added=1, removed=0),
                FileDiffStat("old.rs", added=0, removed=2),
            ),
        )

    def test_omitted_counts_default_to_one(self) -> None:
        diff = "--- a/f.c\n+++ b/f.c\n@@ -3 +3 @@\n-a\n+b\n"
        self.assertEqual(parse_unified_diff(diff), (FileDiffStat("f.c", 1, 1),))

    def test_timestamps_crlf_and_no_newline_marker(self) -> None:
        diff = (
            "--- f.txt\t2024-01-01 00:00:00\r\n"
            "+++ f.txt\t2024-01-02 00:00:00\r\n"
            "@@ -1 +1 @@\r\n"
            "-a\r\n"
            "\\ No newline at end of file\r\n"
            "+b\r\n"
            "\\ No newline at end of file\r\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStat("f.txt", 1, 1),))

    def test_repeated_path_is_merged(self) -> None:
        section = "--- a/x.py\n+++ b/x.py\n@@ -1 +1,2 @@\n x\n+y\n"
        self.assertEqual(
            parse_unified_diff(section + section),
            (FileDiffStat("x.py", added=2, removed=0),),
        )

    def test_headers_without_hunks_give_zero_counts(self) -> None:
        diff = "diff --git a/bin.png b/bin.png\n--- a/bin.png\n+++ b/bin.png\n"
        self.assertEqual(parse_unified_diff(diff), (FileDiffStat("bin.png", 0, 0),))

    def test_text_outside_sections_is_ignored(self) -> None:
        diff = "commit abc\nAuthor: someone\n\n    message\n"
        self.assertEqual(parse_unified_diff(diff), ())

    def test_multiple_hunks_in_one_file(self) -> None:
        diff = (
            "--- a/m.go\n+++ b/m.go\n"
            "@@ -1,1 +1,1 @@\n-a\n+b\n"
            "@@ -10,2 +10,3 @@\n c\n+d\n c\n"
        )
        self.assertEqual(parse_unified_diff(diff), (FileDiffStat("m.go", 2, 1),))

    def test_output_is_deterministic(self) -> None:
        self.assertEqual(
            parse_unified_diff(MULTI_FILE_DIFF), parse_unified_diff(MULTI_FILE_DIFF)
        )


class TestParseErrors(unittest.TestCase):
    def assert_parse_error(self, diff: str, line_number: int) -> None:
        with self.assertRaises(DiffParseError) as ctx:
            parse_unified_diff(diff)
        self.assertEqual(ctx.exception.line_number, line_number)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"--- a\n", 42, ["--- a"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_unified_diff(value)  # type: ignore[arg-type]

    def test_hunk_before_file_header(self) -> None:
        self.assert_parse_error("@@ -1 +1 @@\n-a\n+b\n", 1)

    def test_malformed_hunk_header(self) -> None:
        for header in ("@@ -1 +1", "@@ -x +1 @@", "@@ 1 1 @@", "@@ -1, +1 @@"):
            with self.subTest(header=header):
                self.assert_parse_error(f"--- a/f\n+++ b/f\n{header}\n", 3)

    def test_plus_header_without_minus(self) -> None:
        self.assert_parse_error("+++ b/f\n", 1)

    def test_minus_header_without_plus(self) -> None:
        self.assert_parse_error("--- a/f\n@@ -1 +1 @@\n", 2)
        self.assert_parse_error("--- a/f\n", 2)

    def test_both_sides_dev_null(self) -> None:
        self.assert_parse_error("--- /dev/null\n+++ /dev/null\n", 2)

    def test_empty_header_path(self) -> None:
        self.assert_parse_error("--- a/\n+++ b/f\n", 1)
        self.assert_parse_error("---  \t\n+++ b/f\n", 1)

    def test_truncated_hunk(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n+b\n", 6)

    def test_body_exceeds_declared_counts(self) -> None:
        diff = "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n+c\n"
        self.assert_parse_error(diff, 5)

    def test_invalid_hunk_line_marker(self) -> None:
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1 +1 @@\nxyz\n", 4)
        self.assert_parse_error("--- a/f\n+++ b/f\n@@ -1 +1 @@\n\n", 4)


class TestSummarizeDiff(unittest.TestCase):
    def test_empty_input(self) -> None:
        summary = summarize_diff("")
        self.assertEqual(summary, DiffSummary(files=(), extensions=()))
        self.assertEqual(summary.total_added, 0)
        self.assertEqual(summary.total_removed, 0)

    def test_groups_by_extension_sorted(self) -> None:
        diff = MULTI_FILE_DIFF + "--- a/Makefile\n+++ b/Makefile\n@@ -1 +1 @@\n-a\n+b\n"
        summary = summarize_diff(diff)
        self.assertEqual(
            [stat.path for stat in summary.files],
            ["Makefile", "README.md", "src/alpha.py", "src/zeta.py"],
        )
        self.assertEqual(
            summary.extensions,
            (
                ExtensionStat("", files=1, added=1, removed=1),
                ExtensionStat(".md", files=1, added=0, removed=1),
                ExtensionStat(".py", files=2, added=4, removed=1),
            ),
        )
        self.assertEqual(summary.total_added, 5)
        self.assertEqual(summary.total_removed, 3)

    def test_propagates_errors(self) -> None:
        with self.assertRaises(DiffParseError):
            summarize_diff("+++ b/f\n")
        with self.assertRaises(TypeError):
            summarize_diff(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
