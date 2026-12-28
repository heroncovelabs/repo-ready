import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_024 import (
    FileStat,
    PatchError,
    PatchStat,
    check_allowlist,
    disallowed_paths,
    parse_patch,
)

MODIFY = """\
diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,3 +1,4 @@
 import os
-old = 1
+new = 1
+extra = 2
 print(old)
"""

NEW_FILE = """\
diff --git a/docs/new.md b/docs/new.md
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/docs/new.md
@@ -0,0 +1,2 @@
+# Title
+text
"""

DELETE_FILE = """\
diff --git a/old/gone.txt b/old/gone.txt
deleted file mode 100644
index 4444444..0000000
--- a/old/gone.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-one
-two
"""

RENAME = """\
diff --git a/lib/a.py b/lib/b.py
similarity index 90%
rename from lib/a.py
rename to lib/b.py
index 5555555..6666666 100644
--- a/lib/a.py
+++ b/lib/b.py
@@ -1,2 +1,2 @@
 keep
-x
+y
"""

PURE_RENAME = """\
diff --git a/p.txt b/q.txt
similarity index 100%
rename from p.txt
rename to q.txt
"""

COPY = """\
diff --git a/base.txt b/copy.txt
similarity index 100%
copy from base.txt
copy to copy.txt
"""

MODE_ONLY = """\
diff --git a/run.sh b/run.sh
old mode 100644
new mode 100755
"""

BINARY = """\
diff --git a/img.png b/img.png
index 7777777..8888888 100644
Binary files a/img.png and b/img.png differ
"""

NO_NEWLINE = """\
diff --git a/n.txt b/n.txt
--- a/n.txt
+++ b/n.txt
@@ -1 +1 @@
-a
\\ No newline at end of file
+b
\\ No newline at end of file
"""


class TestHappyPaths(unittest.TestCase):
    def test_modify_counts_additions_and_deletions(self) -> None:
        stat = parse_patch(MODIFY)
        self.assertEqual(len(stat.files), 1)
        f = stat.files[0]
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("src/app.py", "modified", 2, 1))
        self.assertIsNone(f.old_path)
        self.assertFalse(f.is_rename)

    def test_new_file_is_added(self) -> None:
        f = parse_patch(NEW_FILE).files[0]
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("docs/new.md", "added", 2, 0))

    def test_deleted_file_reports_old_path(self) -> None:
        f = parse_patch(DELETE_FILE).files[0]
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("old/gone.txt", "deleted", 0, 2))

    def test_rename_with_edits_is_detected(self) -> None:
        f = parse_patch(RENAME).files[0]
        self.assertEqual(f.status, "renamed")
        self.assertTrue(f.is_rename)
        self.assertEqual((f.old_path, f.path), ("lib/a.py", "lib/b.py"))
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_pure_rename_has_no_line_changes(self) -> None:
        f = parse_patch(PURE_RENAME).files[0]
        self.assertEqual((f.status, f.old_path, f.path, f.additions, f.deletions), ("renamed", "p.txt", "q.txt", 0, 0))

    def test_copy_is_not_a_rename(self) -> None:
        f = parse_patch(COPY).files[0]
        self.assertEqual((f.status, f.old_path, f.path), ("copied", "base.txt", "copy.txt"))
        self.assertFalse(f.is_rename)

    def test_mode_only_change(self) -> None:
        f = parse_patch(MODE_ONLY).files[0]
        self.assertEqual((f.path, f.status, f.additions, f.deletions), ("run.sh", "mode", 0, 0))

    def test_binary_file_flagged(self) -> None:
        f = parse_patch(BINARY).files[0]
        self.assertTrue(f.binary)
        self.assertEqual((f.path, f.additions, f.deletions), ("img.png", 0, 0))

    def test_no_newline_marker_is_not_counted(self) -> None:
        f = parse_patch(NO_NEWLINE).files[0]
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_totals_and_paths(self) -> None:
        stat = parse_patch(MODIFY + NEW_FILE + DELETE_FILE)
        self.assertEqual(stat.additions, 4)
        self.assertEqual(stat.deletions, 3)
        self.assertEqual(stat.paths, ("docs/new.md", "old/gone.txt", "src/app.py"))

    def test_content_lines_that_look_like_headers_are_counted(self) -> None:
        text = (
            "diff --git a/x.txt b/x.txt\n"
            "--- a/x.txt\n"
            "+++ b/x.txt\n"
            "@@ -1 +1 @@\n"
            "--- a/evil\n"
            "+++ b/evil\n"
        )
        f = parse_patch(text).files[0]
        self.assertEqual((f.path, f.additions, f.deletions), ("x.txt", 1, 1))

    def test_quoted_path_with_space_and_escape(self) -> None:
        text = (
            'diff --git "a/my file.txt" "b/my file.txt"\n'
            '--- "a/my file.txt"\n'
            '+++ "b/my file.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        f = parse_patch(text).files[0]
        self.assertEqual(f.path, "my file.txt")
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_quoted_octal_escape_decodes_utf8(self) -> None:
        text = 'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
        self.assertEqual(parse_patch(text).paths, ("café.txt",))

    def test_unprefixed_header_with_spaces_in_name(self) -> None:
        text = "diff --git a/has b/name.txt b/has b/name.txt\n"
        self.assertEqual(parse_patch(text).paths, ("has b/name.txt",))

    def test_trailing_tab_on_file_header_is_ignored(self) -> None:
        text = "diff --git a/s p.txt b/s p.txt\n--- a/s p.txt\t\n+++ b/s p.txt\t\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(parse_patch(text).paths, ("s p.txt",))


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_text_gives_empty_stat(self) -> None:
        stat = parse_patch("")
        self.assertEqual(stat.files, ())
        self.assertEqual((stat.additions, stat.deletions), (0, 0))

    def test_blank_lines_between_sections_are_tolerated(self) -> None:
        self.assertEqual(len(parse_patch(MODIFY + "\n" + NEW_FILE).files), 2)

    def test_hunk_with_zero_length_old_side(self) -> None:
        self.assertEqual(parse_patch(NEW_FILE).files[0].deletions, 0)

    def test_implicit_count_of_one(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -3 +3 @@\n-x\n+y\n"
        self.assertEqual((parse_patch(text).files[0].additions, parse_patch(text).files[0].deletions), (1, 1))

    def test_large_counts_are_handled(self) -> None:
        big = 10**12
        text = f"diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,{big} +1,{big} @@\n"
        text += "".join(["+x\n"] * 1)  # truncated hunk must fail, checked below
        with self.assertRaises(PatchError):
            parse_patch(text)

    def test_zero_and_huge_counts_in_header(self) -> None:
        text = "diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -0,0 +1,100000000000000000000 @@\n"
        with self.assertRaises(PatchError):
            parse_patch(text)

    def test_deterministic_ordering_independent_of_input_order(self) -> None:
        a = parse_patch(NEW_FILE + MODIFY + DELETE_FILE)
        b = parse_patch(DELETE_FILE + NEW_FILE + MODIFY)
        self.assertEqual(a, b)
        self.assertEqual(a.paths, tuple(sorted(a.paths)))

    def test_repeated_parse_is_identical(self) -> None:
        self.assertEqual(parse_patch(RENAME), parse_patch(RENAME))


class TestMalformedPatch(unittest.TestCase):
    def assert_bad(self, text: str) -> None:
        with self.assertRaises(PatchError):
            parse_patch(text)

    def test_content_before_header(self) -> None:
        self.assert_bad("+stray\n" + MODIFY)

    def test_hunk_header_malformed(self) -> None:
        self.assert_bad("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ nonsense @@\n")

    def test_truncated_hunk(self) -> None:
        self.assert_bad("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1,2 +1,2 @@\n-x\n+y\n")

    def test_extra_hunk_line_beyond_count(self) -> None:
        self.assert_bad("diff --git a/a b/a\n--- a/a\n+++ b/a\n@@ -1 +1 @@\n-x\n+y\n+z\n")

    def test_unrecognised_line(self) -> None:
        self.assert_bad("diff --git a/a b/a\nbogus line\n")

    def test_hunk_content_outside_hunk(self) -> None:
        self.assert_bad("diff --git a/a b/a\n+orphan\n")

    def test_missing_plus_header(self) -> None:
        self.assert_bad("diff --git a/a b/a\n--- a/a\n@@ -1 +1 @@\n-x\n+y\n")

    def test_plus_header_without_minus(self) -> None:
        self.assert_bad("diff --git a/a b/a\n+++ b/a\n")

    def test_header_without_a_prefix(self) -> None:
        self.assert_bad("diff --git x/a b/a\n")

    def test_header_without_b_part(self) -> None:
        self.assert_bad("diff --git a/a\n")

    def test_absolute_path_rejected(self) -> None:
        self.assert_bad("diff --git a//etc/passwd b//etc/passwd\n")

    def test_parent_segment_rejected(self) -> None:
        self.assert_bad("diff --git a/../x b/../x\n")

    def test_unterminated_quote(self) -> None:
        self.assert_bad('diff --git "a/x b/x\n')

    def test_bad_escape_in_quote(self) -> None:
        self.assert_bad('diff --git "a/\\q" "b/\\q"\n')

    def test_octal_out_of_range(self) -> None:
        self.assert_bad('diff --git "a/\\777" "b/\\777"\n')

    def test_rename_without_to(self) -> None:
        self.assert_bad("diff --git a/a b/b\nrename from a\n")

    def test_hunk_before_file_headers(self) -> None:
        self.assert_bad("diff --git a/a b/a\n@@ -1 +1 @@\n-x\n+y\n")

    def test_second_minus_header_in_same_section(self) -> None:
        self.assert_bad("diff --git a/a b/a\n--- a/a\n--- a/a\n+++ b/a\n")

    def test_non_string_input_is_type_error(self) -> None:
        for bad in (None, b"diff --git a/a b/a\n", 5, ["diff"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_patch(bad)  # type: ignore[arg-type]


class TestFileStatValidation(unittest.TestCase):
    def test_defaults(self) -> None:
        f = FileStat("a.txt")
        self.assertEqual((f.status, f.additions, f.deletions, f.binary), ("modified", 0, 0, False))

    def test_frozen(self) -> None:
        f = FileStat("a.txt")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            f.path = "b"  # type: ignore[misc]

    def test_bad_path_types(self) -> None:
        for bad in (None, 1, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                FileStat(bad)  # type: ignore[arg-type]

    def test_empty_path(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("")

    def test_unsafe_paths(self) -> None:
        for bad in ("/abs", "a/../b", "a//b", "a\\b", "a\x00b", "./a"):
            with self.subTest(bad=bad), self.assertRaises(PatchError):
                FileStat(bad)

    def test_unknown_status(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", status="weird")

    def test_rename_requires_old_path(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("b", status="renamed")

    def test_old_path_rejected_for_modified(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("b", status="modified", old_path="a")

    def test_negative_or_bool_counts(self) -> None:
        with self.assertRaises(PatchError):
            FileStat("a", additions=-1)
        with self.assertRaises(TypeError):
            FileStat("a", deletions=True)
        with self.assertRaises(TypeError):
            FileStat("a", additions=1.0)  # type: ignore[arg-type]

    def test_binary_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            FileStat("a", binary=1)  # type: ignore[arg-type]


class TestPatchStatValidation(unittest.TestCase):
    def test_files_are_sorted(self) -> None:
        stat = PatchStat((FileStat("b"), FileStat("a")))
        self.assertEqual(stat.paths, ("a", "b"))

    def test_files_must_be_tuple(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat([FileStat("a")])  # type: ignore[arg-type]

    def test_files_must_hold_file_stat(self) -> None:
        with self.assertRaises(TypeError):
            PatchStat((("a", 1),))  # type: ignore[arg-type]

    def test_empty_default(self) -> None:
        self.assertEqual(PatchStat().files, ())


class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_patch(MODIFY + NEW_FILE + RENAME)

    def test_all_allowed(self) -> None:
        self.assertTrue(check_allowlist(self.stat, ["src/*.py", "docs/", "lib/"]))

    def test_disallowed_reported_sorted(self) -> None:
        self.assertEqual(disallowed_paths(self.stat, ["src/"]), ("docs/new.md", "lib/a.py", "lib/b.py"))
        self.assertFalse(check_allowlist(self.stat, ["src/"]))

    def test_prefix_entry_requires_directory_boundary_by_slash(self) -> None:
        self.assertEqual(disallowed_paths(parse_patch(MODIFY), ["src"]), ("src/app.py",))

    def test_glob_is_case_sensitive(self) -> None:
        self.assertEqual(disallowed_paths(parse_patch(MODIFY), ["SRC/*"]), ("src/app.py",))

    def test_empty_allowlist_denies_everything(self) -> None:
        self.assertEqual(disallowed_paths(self.stat, []), ("docs/new.md", "lib/a.py", "lib/b.py", "src/app.py"))

    def test_empty_patch_is_allowed(self) -> None:
        self.assertTrue(check_allowlist(PatchStat(), []))

    def test_rename_requires_old_path_allowed(self) -> None:
        self.assertEqual(disallowed_paths(parse_patch(RENAME), ["lib/b.py"]), ("lib/a.py",))

    def test_accepts_tuple_set_frozenset(self) -> None:
        for allow in (("src/",), {"src/"}, frozenset({"src/"})):
            with self.subTest(allow=allow):
                self.assertEqual(disallowed_paths(parse_patch(MODIFY), allow), ())

    def test_allowlist_type_errors(self) -> None:
        for bad in ("src/", b"src/", None, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                disallowed_paths(self.stat, bad)  # type: ignore[arg-type]

    def test_allowlist_entry_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(self.stat, ["src/", 1])  # type: ignore[list-item]

    def test_allowlist_entry_empty_or_control(self) -> None:
        for bad in ("", "a\nb", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(PatchError):
                check_allowlist(self.stat, [bad])

    def test_stat_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_allowlist(MODIFY, ["src/"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            disallowed_paths(None, ["src/"])  # type: ignore[arg-type]

    def test_result_is_deterministic(self) -> None:
        self.assertEqual(disallowed_paths(self.stat, ["zzz/"]), disallowed_paths(self.stat, ["zzz/"]))


if __name__ == "__main__":
    unittest.main()
