import unittest

from repo_ready.d28b_diff_summary_105 import (
    DiffHeader,
    DiffSummary,
    ExtensionDiffSummary,
    FileDiffSummary,
    diff_summary,
    extension_of,
    parse_diff_header,
)

GIT_MODIFY = (
    "diff --git a/src/app.py b/src/app.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -1,3 +1,4 @@\n"
    " import os\n"
    "-x = 1\n"
    "+x = 2\n"
    "+y = 3\n"
    " print(x)\n"
)


def _entries(summary: DiffSummary) -> list[tuple[str, int, int]]:
    return [(f.path, f.added, f.removed) for f in summary.files]


class TestParseDiffHeader(unittest.TestCase):
    def test_git_header_returns_new_side(self) -> None:
        self.assertEqual(
            parse_diff_header("diff --git a/a.py b/a.py"),
            DiffHeader("git", "a.py"),
        )

    def test_git_header_rename_uses_new_side(self) -> None:
        self.assertEqual(
            parse_diff_header("diff --git a/old.txt b/new.txt"),
            DiffHeader("git", "new.txt"),
        )

    def test_git_header_with_spaces_in_path(self) -> None:
        self.assertEqual(
            parse_diff_header("diff --git a/my docs/x y.md b/my docs/x y.md"),
            DiffHeader("git", "my docs/x y.md"),
        )

    def test_git_header_quoted_paths(self) -> None:
        self.assertEqual(
            parse_diff_header('diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"'),
            DiffHeader("git", "café.txt"),
        )

    def test_old_and_new_headers(self) -> None:
        self.assertEqual(parse_diff_header("--- a/q.go"), DiffHeader("old", "q.go"))
        self.assertEqual(parse_diff_header("+++ b/q.go"), DiffHeader("new", "q.go"))

    def test_dev_null_yields_none(self) -> None:
        self.assertEqual(parse_diff_header("--- /dev/null"), DiffHeader("old", None))
        self.assertEqual(parse_diff_header("+++ /dev/null"), DiffHeader("new", None))

    def test_timestamp_suffix_is_ignored(self) -> None:
        self.assertEqual(
            parse_diff_header("+++ b/t.py\t2024-01-01 00:00:00 +0000"),
            DiffHeader("new", "t.py"),
        )

    def test_crlf_is_tolerated(self) -> None:
        self.assertEqual(parse_diff_header("+++ b/t.py\r"), DiffHeader("new", "t.py"))

    def test_rename_and_copy_headers(self) -> None:
        self.assertEqual(
            parse_diff_header("rename to lib/new.py"), DiffHeader("rename", "lib/new.py")
        )
        self.assertEqual(
            parse_diff_header("copy to c.py"), DiffHeader("rename", "c.py")
        )

    def test_rejects_non_header_lines(self) -> None:
        for line in ("", "index 1..2", "@@ -1 +1 @@", "+x = 1", "diff --git x"):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_diff_header(line)

    def test_rejects_wrong_type(self) -> None:
        for value in (None, b"--- a/x", 3, ["+++ b/x"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_diff_header(value)  # type: ignore[arg-type]

    def test_rejects_unsafe_paths(self) -> None:
        for line in (
            "+++ b/../etc/passwd",
            "+++ /abs/path.py",
            "+++ b/a//b.py",
            "+++ b/",
            "diff --git a/../x b/../x",
            '+++ "b/bad\\q.txt"',
            '+++ "b/unterminated',
            '+++ "b/\\777.txt"',
        ):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_diff_header(line)


class TestExtensionOf(unittest.TestCase):
    def test_extensions(self) -> None:
        self.assertEqual(extension_of("a/b.py"), ".py")
        self.assertEqual(extension_of("archive.tar.gz"), ".gz")
        self.assertEqual(extension_of("Makefile"), "")
        self.assertEqual(extension_of(".gitignore"), "")
        self.assertEqual(extension_of("dir.d/file"), "")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            extension_of(b"a.py")  # type: ignore[arg-type]


class TestDiffSummaryHappyPath(unittest.TestCase):
    def test_single_modified_file(self) -> None:
        summary = diff_summary(GIT_MODIFY)
        self.assertEqual(_entries(summary), [("src/app.py", 2, 1)])
        self.assertEqual(summary.total_added, 2)
        self.assertEqual(summary.total_removed, 1)
        self.assertEqual(
            summary.extensions,
            (ExtensionDiffSummary(".py", 1, 2, 1),),
        )

    def test_new_file_counts_only_additions(self) -> None:
        text = (
            "diff --git a/new.md b/new.md\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.md\n"
            "@@ -0,0 +1,2 @@\n"
            "+one\n"
            "+two\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("new.md", 2, 0)])

    def test_deleted_file_uses_old_path(self) -> None:
        text = (
            "diff --git a/gone.txt b/gone.txt\n"
            "deleted file mode 100644\n"
            "--- a/gone.txt\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-a\n"
            "-b\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("gone.txt", 0, 2)])

    def test_rename_without_content_change(self) -> None:
        text = (
            "diff --git a/old.txt b/new.txt\n"
            "similarity index 100%\n"
            "rename from old.txt\n"
            "rename to new.txt\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("new.txt", 0, 0)])

    def test_binary_file_is_listed_with_zero_counts(self) -> None:
        text = (
            "diff --git a/img.png b/img.png\n"
            "index 1..2 100644\n"
            "Binary files a/img.png and b/img.png differ\n"
        )
        summary = diff_summary(text)
        self.assertEqual(_entries(summary), [("img.png", 0, 0)])
        self.assertEqual(summary.files[0].extension, ".png")

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = (
            "--- a/x.c\n"
            "+++ b/x.c\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
            "--- a/y.h\n"
            "+++ b/y.h\n"
            "@@ -1 +1,2 @@\n"
            "-c\n"
            "+d\n"
            "+e\n"
        )
        self.assertEqual(
            _entries(diff_summary(text)), [("x.c", 1, 1), ("y.h", 2, 1)]
        )

    def test_content_lines_looking_like_headers_are_counted(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\n"
            "--- a/n.txt\n"
            "+++ b/n.txt\n"
            "@@ -1,2 +1,2 @@\n"
            "--- removed-looking\n"
            "+++ added-looking\n"
            " ctx\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("n.txt", 1, 1)])

    def test_no_newline_marker_is_ignored(self) -> None:
        text = (
            "diff --git a/e.txt b/e.txt\n"
            "--- a/e.txt\n"
            "+++ b/e.txt\n"
            "@@ -1 +1 @@\n"
            "-old\n"
            "\\ No newline at end of file\n"
            "+new\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("e.txt", 1, 1)])

    def test_crlf_diff(self) -> None:
        text = GIT_MODIFY.replace("\n", "\r\n")
        self.assertEqual(_entries(diff_summary(text)), [("src/app.py", 2, 1)])

    def test_hunk_without_counts_defaults_to_one(self) -> None:
        text = "+++ b/s.txt\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(_entries(diff_summary(text)), [("s.txt", 1, 1)])

    def test_multiple_hunks_in_one_file(self) -> None:
        text = (
            "+++ b/m.txt\n"
            "@@ -1 +1 @@\n-a\n+b\n"
            "@@ -10,2 +10,3 @@\n c\n-d\n+e\n+f\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("m.txt", 3, 2)])

    def test_same_path_twice_is_merged(self) -> None:
        text = (
            "+++ b/dup.py\n@@ -1 +1 @@\n-a\n+b\n"
            "+++ b/dup.py\n@@ -1 +1,2 @@\n-c\n+d\n+e\n"
        )
        self.assertEqual(_entries(diff_summary(text)), [("dup.py", 3, 2)])


class TestDiffSummaryOrderingAndAggregation(unittest.TestCase):
    def test_files_sorted_by_path_regardless_of_input_order(self) -> None:
        a = "diff --git a/z.py b/z.py\n--- a/z.py\n+++ b/z.py\n@@ -1 +1 @@\n-a\n+b\n"
        b = "diff --git a/a.md b/a.md\n--- a/a.md\n+++ b/a.md\n@@ -0,0 +1 @@\n+c\n"
        forward = diff_summary(a + b)
        backward = diff_summary(b + a)
        self.assertEqual(forward, backward)
        self.assertEqual([f.path for f in forward.files], ["a.md", "z.py"])

    def test_extensions_aggregate_and_sort(self) -> None:
        text = (
            "+++ b/b.py\n@@ -1 +1,2 @@\n-a\n+b\n+c\n"
            "+++ b/a.py\n@@ -0,0 +1 @@\n+d\n"
            "+++ b/README\n@@ -1 +0,0 @@\n-x\n"
        )
        summary = diff_summary(text)
        self.assertEqual(
            summary.extensions,
            (
                ExtensionDiffSummary("", 1, 0, 1),
                ExtensionDiffSummary(".py", 2, 3, 1),
            ),
        )

    def test_extension_is_case_sensitive(self) -> None:
        text = "+++ b/A.PY\n@@ -0,0 +1 @@\n+x\n+++ b/b.py\n@@ -0,0 +1 @@\n+y\n"
        exts = [e.extension for e in diff_summary(text).extensions]
        self.assertEqual(exts, [".PY", ".py"])

    def test_totals_match_per_file_sums(self) -> None:
        summary = diff_summary(GIT_MODIFY + GIT_MODIFY.replace("app", "other"))
        self.assertEqual(summary.total_added, sum(f.added for f in summary.files))
        self.assertEqual(summary.total_removed, sum(f.removed for f in summary.files))


class TestDiffSummaryEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        summary = diff_summary("")
        self.assertEqual(summary, DiffSummary())
        self.assertEqual(summary.total_added, 0)
        self.assertEqual(summary.total_removed, 0)

    def test_input_without_headers_is_empty(self) -> None:
        summary = diff_summary("just some prose\nno diff here\n")
        self.assertEqual(summary.files, ())
        self.assertEqual(summary.extensions, ())

    def test_zero_length_hunk_counts(self) -> None:
        text = "+++ b/empty.txt\n@@ -0,0 +0,0 @@\n"
        self.assertEqual(_entries(diff_summary(text)), [("empty.txt", 0, 0)])

    def test_large_counts_are_exact(self) -> None:
        n = 100000
        body = "".join("+x\n" for _ in range(n))
        text = f"+++ b/big.txt\n@@ -0,0 +1,{n} @@\n{body}"
        self.assertEqual(_entries(diff_summary(text)), [("big.txt", n, 0)])

    def test_quoted_path_with_escaped_quote(self) -> None:
        text = '+++ "b/we\\"ird.txt"\n@@ -0,0 +1 @@\n+x\n'
        self.assertEqual(_entries(diff_summary(text)), [('we"ird.txt', 1, 0)])

    def test_rejects_non_str_input(self) -> None:
        for value in (None, b"diff", 0, ["+++ b/x"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    diff_summary(value)  # type: ignore[arg-type]


class TestDiffSummaryInvalidInput(unittest.TestCase):
    def test_malformed_hunk_header(self) -> None:
        for header in ("@@ -a +1 @@", "@@@ -1 -1 +1 @@@", "@@ 1 +1 @@", "@@ -1,x +1 @@"):
            with self.subTest(header=header):
                with self.assertRaises(ValueError):
                    diff_summary(f"+++ b/x\n{header}\n")

    def test_hunk_without_file_header(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("@@ -1 +1 @@\n-a\n+b\n")

    def test_change_line_outside_hunk(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_hunk_with_extra_lines(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/x\n@@ -1 +1 @@\n-a\n-b\n+c\n")

    def test_truncated_hunk(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/x\n@@ -1,3 +1,3 @@\n-a\n")

    def test_unknown_line_inside_hunk(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/x\n@@ -1 +1 @@\n-a\nnot a diff line\n")

    def test_empty_line_inside_hunk_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/x\n@@ -1,2 +1,2 @@\n-a\n\n+b\n")

    def test_rename_without_file(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("rename to x.py\n")

    def test_unsafe_path_in_diff(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("+++ b/../../escape.txt\n@@ -0,0 +1 @@\n+x\n")

    def test_deleted_file_without_path_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            diff_summary("--- /dev/null\n+++ /dev/null\n")


class TestDataclassValidation(unittest.TestCase):
    def test_file_summary_valid(self) -> None:
        item = FileDiffSummary("lib/a.py", ".py", 3, 0)
        self.assertEqual(item.extension, ".py")

    def test_file_summary_rejects_bad_fields(self) -> None:
        cases = [
            ("", ".py", 0, 0, ValueError),
            ("/abs.py", ".py", 0, 0, ValueError),
            ("a/../b.py", ".py", 0, 0, ValueError),
            (3, ".py", 0, 0, TypeError),
            ("a.py", ".py", True, 0, TypeError),
            ("a.py", ".py", -1, 0, ValueError),
            ("a.py", ".py", 0, 1.5, TypeError),
            ("a.py", ".txt", 0, 0, ValueError),
        ]
        for path, ext, added, removed, exc in cases:
            with self.subTest(path=path, ext=ext, added=added, removed=removed):
                with self.assertRaises(exc):
                    FileDiffSummary(path, ext, added, removed)  # type: ignore[arg-type]

    def test_extension_summary_rejects_bad_fields(self) -> None:
        with self.assertRaises(TypeError):
            ExtensionDiffSummary(None, 0, 0, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExtensionDiffSummary(".py", -1, 0, 0)
        with self.assertRaises(TypeError):
            ExtensionDiffSummary(".py", 1, 0, False)

    def test_dataclasses_are_frozen(self) -> None:
        item = FileDiffSummary("a.py", ".py", 1, 1)
        with self.assertRaises(AttributeError):
            item.added = 5  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
