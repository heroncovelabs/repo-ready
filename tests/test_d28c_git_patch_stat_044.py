import unittest

from repo_ready.d28c_git_patch_stat_044 import (
    FileStat,
    PatchParseError,
    check_allowlist,
    parse_patch_stats,
)

MODIFIED = """\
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

NEW_FILE = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+first
+second
"""

DELETED_FILE = """\
diff --git a/old/gone.txt b/old/gone.txt
deleted file mode 100644
index 4444444..0000000
--- a/old/gone.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-alpha
-beta
"""

RENAMED = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -1,2 +1,2 @@
 same
-was
+now
"""

PURE_RENAME = """\
diff --git a/x.txt b/y.txt
similarity index 100%
rename from x.txt
rename to y.txt
"""

COPIED = """\
diff --git a/base.txt b/copy.txt
similarity index 100%
copy from base.txt
copy to copy.txt
"""

BINARY = """\
diff --git a/img.png b/img.png
index 7777777..8888888 100644
Binary files a/img.png and b/img.png differ
"""


def join(*parts: str) -> str:
    return "".join(parts)


class TestHappyPaths(unittest.TestCase):
    def test_modified_file_counts_additions_and_deletions(self) -> None:
        stats = parse_patch_stats(MODIFIED)
        self.assertEqual(
            stats,
            [FileStat(path="src/app.py", status="modified", additions=3, deletions=2)],
        )

    def test_new_file_is_added_with_no_old_path(self) -> None:
        stats = parse_patch_stats(NEW_FILE)
        self.assertEqual(stats, [FileStat("docs/new.md", "added", 2, 0)])
        self.assertIsNone(stats[0].old_path)

    def test_deleted_file_reports_old_path_as_path(self) -> None:
        stats = parse_patch_stats(DELETED_FILE)
        self.assertEqual(stats, [FileStat("old/gone.txt", "deleted", 0, 2)])

    def test_rename_with_edit_is_detected(self) -> None:
        stats = parse_patch_stats(RENAMED)
        self.assertEqual(
            stats,
            [FileStat("lib/b.py", "renamed", 1, 1, old_path="lib/a.py")],
        )

    def test_pure_rename_has_no_line_changes(self) -> None:
        stats = parse_patch_stats(PURE_RENAME)
        self.assertEqual(stats, [FileStat("y.txt", "renamed", 0, 0, old_path="x.txt")])

    def test_copy_is_detected(self) -> None:
        stats = parse_patch_stats(COPIED)
        self.assertEqual(stats, [FileStat("copy.txt", "copied", 0, 0, old_path="base.txt")])

    def test_binary_file_is_flagged(self) -> None:
        stats = parse_patch_stats(BINARY)
        self.assertEqual(stats, [FileStat("img.png", "modified", 0, 0, binary=True)])

    def test_multiple_files_sorted_by_path(self) -> None:
        stats = parse_patch_stats(join(MODIFIED, NEW_FILE, DELETED_FILE))
        self.assertEqual([s.path for s in stats], ["docs/new.md", "old/gone.txt", "src/app.py"])

    def test_deterministic_output_regardless_of_section_order(self) -> None:
        a = parse_patch_stats(join(MODIFIED, NEW_FILE))
        b = parse_patch_stats(join(NEW_FILE, MODIFIED))
        self.assertEqual(a, b)

    def test_hunk_body_lines_that_look_like_headers_are_content(self) -> None:
        diff = (
            "diff --git a/f.txt b/f.txt\n"
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1 +1 @@\n"
            "--- not a header\n"
            "+++ not a header either\n"
        )
        self.assertEqual(parse_patch_stats(diff), [FileStat("f.txt", "modified", 1, 1)])

    def test_no_newline_marker_is_ignored(self) -> None:
        diff = (
            "diff --git a/f.txt b/f.txt\n"
            "--- a/f.txt\n"
            "+++ b/f.txt\n"
            "@@ -1 +1 @@\n"
            "-a\n"
            "\\ No newline at end of file\n"
            "+b\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(parse_patch_stats(diff), [FileStat("f.txt", "modified", 1, 1)])

    def test_crlf_line_endings_are_accepted(self) -> None:
        diff = MODIFIED.replace("\n", "\r\n")
        self.assertEqual(parse_patch_stats(diff)[0].additions, 3)

    def test_quoted_path_with_space_and_escape(self) -> None:
        diff = (
            'diff --git "a/my file.txt" "b/my file.txt"\n'
            "--- \"a/my file.txt\"\n"
            "+++ \"b/my file.txt\"\n"
            "@@ -1 +1 @@\n"
            "-x\n"
            "+y\n"
        )
        self.assertEqual(parse_patch_stats(diff)[0].path, "my file.txt")

    def test_quoted_path_octal_escape_decodes_utf8(self) -> None:
        diff = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            "new file mode 100644\n"
            "--- /dev/null\n"
            '+++ "b/caf\\303\\251.txt"\n'
            "@@ -0,0 +1 @@\n"
            "+x\n"
        )
        self.assertEqual(parse_patch_stats(diff)[0].path, "café.txt")

    def test_header_with_tab_suffix_on_side_line(self) -> None:
        diff = (
            "diff --git a/a b.txt b/a b.txt\n"
            "--- a/a b.txt\t\n"
            "+++ b/a b.txt\t\n"
            "@@ -1 +1 @@\n"
            "-x\n"
            "+y\n"
        )
        self.assertEqual(parse_patch_stats(diff)[0].path, "a b.txt")


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_string_gives_empty_list(self) -> None:
        self.assertEqual(parse_patch_stats(""), [])

    def test_whitespace_only_gives_empty_list(self) -> None:
        self.assertEqual(parse_patch_stats("\n  \n\t\n"), [])

    def test_blank_lines_between_sections_are_allowed(self) -> None:
        self.assertEqual(len(parse_patch_stats(join(MODIFIED, "\n", NEW_FILE))), 2)

    def test_hunk_with_zero_changes(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n a\n b\n"
        self.assertEqual(parse_patch_stats(diff), [FileStat("f", "modified", 0, 0)])

    def test_implicit_count_of_one_when_omitted(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -5 +5 @@\n-a\n+b\n"
        self.assertEqual(parse_patch_stats(diff), [FileStat("f", "modified", 1, 1)])

    def test_zero_length_hunk_for_empty_new_file(self) -> None:
        diff = "diff --git a/e b/e\nnew file mode 100644\n--- /dev/null\n+++ b/e\n"
        self.assertEqual(parse_patch_stats(diff), [FileStat("e", "added", 0, 0)])

    def test_large_line_counts_are_exact(self) -> None:
        n = 100000
        body = "".join(f"+{i}\n" for i in range(n))
        diff = f"diff --git a/big b/big\nnew file mode 100644\n--- /dev/null\n+++ b/big\n@@ -0,0 +1,{n} @@\n{body}"
        self.assertEqual(parse_patch_stats(diff)[0].additions, n)

    def test_huge_hunk_count_without_body_is_rejected(self) -> None:
        huge = 10**30
        diff = f"diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,{huge} +1,{huge} @@\n-a\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)


class TestMalformedInput(unittest.TestCase):
    def test_non_string_diff_raises_type_error(self) -> None:
        for bad in (None, b"diff", 1, ["diff"]):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                parse_patch_stats(bad)  # type: ignore[arg-type]

    def test_content_before_first_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch_stats("garbage\n" + MODIFIED)

    def test_malformed_diff_header_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch_stats("diff --git a/only-one-side\n")

    def test_malformed_hunk_header_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ nonsense @@\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_hunk_shorter_than_header_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n-a\n+b\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_hunk_longer_than_header_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n+c\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_unexpected_hunk_line_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n?bad\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_unknown_metadata_line_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\nmystery line\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_missing_a_prefix_on_minus_side_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- f\n+++ b/f\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_both_sides_dev_null_is_rejected(self) -> None:
        diff = "diff --git a/f b/f\n--- /dev/null\n+++ /dev/null\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_incomplete_rename_metadata_is_rejected(self) -> None:
        diff = "diff --git a/x b/y\nrename from x\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_rename_to_same_path_is_rejected(self) -> None:
        diff = "diff --git a/x b/x\nrename from x\nrename to x\n"
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_unsafe_paths_are_rejected(self) -> None:
        bad_paths = ["../escape.txt", "/abs/path.txt", "a/../b.txt", "C:/win.txt", "x//y"]
        for bad in bad_paths:
            with self.subTest(path=bad):
                diff = f"diff --git a/{bad} b/{bad}\nnew file mode 100644\n--- /dev/null\n+++ b/{bad}\n"
                with self.assertRaises(PatchParseError):
                    parse_patch_stats(diff)

    def test_duplicate_file_entries_are_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch_stats(join(MODIFIED, MODIFIED))

    def test_bad_escape_in_quoted_path_is_rejected(self) -> None:
        diff = 'diff --git "a/bad\\q" "b/bad\\q"\n'
        with self.assertRaises(PatchParseError):
            parse_patch_stats(diff)

    def test_unterminated_quoted_path_is_rejected(self) -> None:
        with self.assertRaises(PatchParseError):
            parse_patch_stats('diff --git "a/open b/open\n')


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = parse_patch_stats(join(MODIFIED, NEW_FILE, RENAMED))

    def test_all_paths_allowed_returns_empty(self) -> None:
        self.assertEqual(check_allowlist(self.stats, ["src/*", "docs/*", "lib/*"]), [])

    def test_disallowed_paths_are_sorted(self) -> None:
        self.assertEqual(
            check_allowlist(self.stats, ["src/*"]),
            ["docs/new.md", "lib/a.py", "lib/b.py"],
        )

    def test_rename_old_path_is_checked_too(self) -> None:
        allowed = ["lib/b.py", "src/*", "docs/*"]
        self.assertEqual(check_allowlist(self.stats, allowed), ["lib/a.py"])

    def test_empty_allowlist_rejects_everything(self) -> None:
        self.assertEqual(
            check_allowlist(self.stats, []),
            ["docs/new.md", "lib/a.py", "lib/b.py", "src/app.py"],
        )

    def test_empty_stats_gives_empty_result(self) -> None:
        self.assertEqual(check_allowlist([], ["src/*"]), [])

    def test_exact_match_is_supported(self) -> None:
        self.assertEqual(check_allowlist(self.stats, ["src/app.py", "docs/new.md", "lib/*"]), [])

    def test_pattern_backslashes_are_normalized(self) -> None:
        self.assertEqual(check_allowlist(self.stats, ["src\\*"]), ["docs/new.md", "lib/a.py", "lib/b.py"])

    def test_star_matches_across_slashes(self) -> None:
        self.assertEqual(check_allowlist(self.stats, ["*.py"]), ["docs/new.md"])

    def test_non_list_stats_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(None, ["*"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_allowlist("src/app.py", ["*"])  # type: ignore[arg-type]

    def test_non_list_patterns_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stats, "src/*")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_allowlist(self.stats, None)  # type: ignore[arg-type]

    def test_non_string_pattern_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stats, [["src/*"]])  # type: ignore[list-item]

    def test_stats_entry_of_wrong_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(["src/app.py"], ["*"])  # type: ignore[list-item]

    def test_empty_pattern_raises_value_error(self) -> None:
        for bad in ("", "   "):
            with self.subTest(pattern=bad), self.assertRaises(ValueError):
                check_allowlist(self.stats, [bad])

    def test_nul_in_pattern_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_allowlist(self.stats, ["src\x00*"])


class TestFileStatValidation(unittest.TestCase):
    def test_empty_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("", "modified", 0, 0)

    def test_non_string_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat(None, "modified", 0, 0)  # type: ignore[arg-type]

    def test_unknown_status_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            FileStat("a", "changed", 0, 0)  # type: ignore[arg-type]

    def test_negative_count_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            FileStat("a", "modified", -1, 0)
        with self.assertRaises(ValueError):
            FileStat("a", "modified", 0, -1)

    def test_float_count_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("a", "modified", 1.0, 0)  # type: ignore[arg-type]

    def test_bool_count_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("a", "modified", True, 0)  # type: ignore[arg-type]

    def test_non_string_old_path_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("a", "renamed", 0, 0, old_path=["b"])  # type: ignore[arg-type]

    def test_non_bool_binary_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("a", "modified", 0, 0, binary=1)  # type: ignore[arg-type]


class TestFileStatDataclass(unittest.TestCase):
    def test_file_stat_is_frozen(self) -> None:
        stat = FileStat("a", "modified", 1, 0)
        with self.assertRaises(AttributeError):
            stat.additions = 5  # type: ignore[misc]

    def test_file_stat_defaults(self) -> None:
        stat = FileStat("a", "modified", 1, 0)
        self.assertIsNone(stat.old_path)
        self.assertFalse(stat.binary)


if __name__ == "__main__":
    unittest.main()
