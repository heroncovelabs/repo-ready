import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_214 import (
    FileStat,
    PatchFormatError,
    PatchStat,
    disallowed_paths,
    parse_unified_diff,
)

MODIFY = (
    "diff --git a/src/app.py b/src/app.py\n"
    "index 1111111..2222222 100644\n"
    "--- a/src/app.py\n"
    "+++ b/src/app.py\n"
    "@@ -1,3 +1,4 @@\n"
    " keep\n"
    "-old line\n"
    "+new line\n"
    "+extra\n"
    " tail\n"
)


def one(text: str) -> FileStat:
    stat = parse_unified_diff(text)
    if len(stat.files) != 1:
        raise AssertionError(f"expected one file, got {stat.files!r}")
    return stat.files[0]


class TestEmptyAndBoundary(unittest.TestCase):
    def test_empty_text_has_no_files(self):
        stat = parse_unified_diff("")
        self.assertEqual(stat, PatchStat(()))
        self.assertEqual(stat.file_count, 0)

    def test_blank_lines_only(self):
        self.assertEqual(parse_unified_diff("\n\n").files, ())

    def test_zero_length_hunk_counts(self):
        text = (
            "diff --git a/x b/x\n"
            "--- a/x\n"
            "+++ b/x\n"
            "@@ -0,0 +1 @@\n"
            "+only\n"
        )
        f = one(text)
        self.assertEqual((f.additions, f.deletions), (1, 0))

    def test_hunk_count_defaults_to_one(self):
        text = "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
        f = one(text)
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_no_trailing_newline_accepted(self):
        f = one(MODIFY.rstrip("\n"))
        self.assertEqual((f.additions, f.deletions), (2, 1))

    def test_no_newline_marker_is_not_counted(self):
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
            "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n"
            "\\ No newline at end of file\n"
        )
        f = one(text)
        self.assertEqual((f.additions, f.deletions), (1, 1))

    def test_large_counts_are_exact(self):
        body = "".join("+x\n" for _ in range(5000))
        text = f"diff --git a/big b/big\n--- /dev/null\n+++ b/big\n@@ -0,0 +1,5000 @@\n{body}"
        f = one(text)
        self.assertEqual(f.additions, 5000)
        self.assertEqual(f.status, "added")

    def test_plus_and_minus_content_lines_are_not_headers(self):
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n"
            "@@ -1,2 +1,2 @@\n ctx\n--- not a header\n+++ also content\n"
        )
        f = one(text)
        self.assertEqual((f.additions, f.deletions), (1, 1))
        self.assertEqual(f.path, "x")


class TestStatuses(unittest.TestCase):
    def test_modified(self):
        f = one(MODIFY)
        self.assertEqual(f.status, "modified")
        self.assertEqual(f.path, "src/app.py")
        self.assertIsNone(f.old_path)
        self.assertFalse(f.binary)

    def test_added(self):
        text = (
            "diff --git a/new.txt b/new.txt\nnew file mode 100644\nindex 0000000..e69de29\n"
            "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1,2 @@\n+a\n+b\n"
        )
        f = one(text)
        self.assertEqual((f.status, f.path, f.old_path), ("added", "new.txt", None))
        self.assertEqual((f.additions, f.deletions), (2, 0))

    def test_deleted_uses_old_path(self):
        text = (
            "diff --git a/gone.txt b/gone.txt\ndeleted file mode 100644\n"
            "--- a/gone.txt\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a\n-b\n"
        )
        f = one(text)
        self.assertEqual((f.status, f.path, f.old_path), ("deleted", "gone.txt", None))
        self.assertEqual((f.additions, f.deletions), (0, 2))

    def test_rename_with_changes(self):
        text = (
            "diff --git a/old/name.py b/new/name.py\nsimilarity index 80%\n"
            "rename from old/name.py\nrename to new/name.py\n"
            "index 1..2 100644\n--- a/old/name.py\n+++ b/new/name.py\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        f = one(text)
        self.assertEqual(f.status, "renamed")
        self.assertEqual(f.path, "new/name.py")
        self.assertEqual(f.old_path, "old/name.py")
        self.assertEqual(f.names, ("new/name.py", "old/name.py"))

    def test_pure_rename_has_no_hunks(self):
        text = (
            "diff --git a/a.txt b/b.txt\nsimilarity index 100%\n"
            "rename from a.txt\nrename to b.txt\n"
        )
        f = one(text)
        self.assertEqual((f.status, f.path, f.old_path), ("renamed", "b.txt", "a.txt"))
        self.assertEqual((f.additions, f.deletions), (0, 0))

    def test_copy(self):
        text = (
            "diff --git a/a b/c\nsimilarity index 90%\ncopy from a\ncopy to c\n"
            "--- a/a\n+++ b/c\n@@ -1 +1,2 @@\n x\n+y\n"
        )
        f = one(text)
        self.assertEqual((f.status, f.path, f.old_path), ("copied", "c", "a"))

    def test_mode_only_change_is_modified_with_zero_counts(self):
        text = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
        f = one(text)
        self.assertEqual((f.status, f.additions, f.deletions), ("modified", 0, 0))

    def test_binary_file(self):
        text = (
            "diff --git a/logo.png b/logo.png\nindex 1..2 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        f = one(text)
        self.assertTrue(f.binary)
        self.assertEqual((f.additions, f.deletions), (0, 0))

    def test_git_binary_patch_is_skipped(self):
        text = (
            "diff --git a/b.bin b/b.bin\nnew file mode 100644\nindex 0..1\n"
            "GIT binary patch\nliteral 3\nzcmV+x\n\nliteral 0\nHcmV?d00001\n\n"
            "diff --git a/c.txt b/c.txt\n--- a/c.txt\n+++ b/c.txt\n@@ -1 +1 @@\n-a\n+b\n"
        )
        stat = parse_unified_diff(text)
        self.assertEqual([f.path for f in stat.files], ["b.bin", "c.txt"])
        self.assertTrue(stat.files[0].binary)
        self.assertEqual(stat.files[1].additions, 1)


class TestPathsAndOrdering(unittest.TestCase):
    def test_quoted_path_with_space_and_escape(self):
        text = (
            'diff --git "a/dir name/t\\303\\251st.txt" "b/dir name/t\\303\\251st.txt"\n'
            '--- "a/dir name/t\\303\\251st.txt"\n+++ "b/dir name/t\\303\\251st.txt"\n'
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(one(text).path, "dir name/tést.txt")

    def test_unquoted_path_with_spaces_equal_names(self):
        text = "diff --git a/my file b/my file\n--- a/my file\n+++ b/my file\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(one(text).path, "my file")

    def test_tab_suffix_on_header_name_is_stripped(self):
        text = "diff --git a/s p b/s p\n--- a/s p\t\n+++ b/s p\t\n@@ -1 +1 @@\n-a\n+b\n"
        self.assertEqual(one(text).path, "s p")

    def test_files_sorted_by_path(self):
        text = "".join(
            f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n"
            for p in ("z.txt", "a.txt", "m/n.txt")
        )
        stat = parse_unified_diff(text)
        self.assertEqual([f.path for f in stat.files], ["a.txt", "m/n.txt", "z.txt"])
        self.assertEqual(stat.file_count, 3)
        self.assertEqual(stat.total_additions, 3)
        self.assertEqual(stat.total_deletions, 3)

    def test_parse_is_deterministic(self):
        self.assertEqual(parse_unified_diff(MODIFY), parse_unified_diff(MODIFY))

    def test_totals(self):
        stat = parse_unified_diff(MODIFY + MODIFY.replace("app.py", "b.py"))
        self.assertEqual((stat.total_additions, stat.total_deletions), (4, 2))

    def test_duplicate_path_rejected(self):
        with self.assertRaises(PatchFormatError):
            parse_unified_diff(MODIFY + MODIFY)


class TestMalformed(unittest.TestCase):
    def assertBad(self, text):
        with self.assertRaises(PatchFormatError):
            parse_unified_diff(text)

    def test_content_before_header(self):
        self.assertBad("hello\n" + MODIFY)

    def test_truncated_hunk(self):
        self.assertBad("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n")

    def test_too_many_lines_in_hunk(self):
        self.assertBad("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n+c\n")

    def test_bad_hunk_header(self):
        self.assertBad("diff --git a/x b/x\n@@ nonsense @@\n")

    def test_unexpected_hunk_line(self):
        self.assertBad("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\nxyz\n")

    def test_empty_line_inside_hunk_rejected(self):
        self.assertBad("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n-a\n\n+b\n")

    def test_unknown_header_line(self):
        self.assertBad("diff --git a/x b/x\nwhatever\n")

    def test_missing_a_prefix(self):
        self.assertBad("diff --git x b/x\n")

    def test_ambiguous_header(self):
        self.assertBad("diff --git a/x b/y b/z\n")

    def test_unterminated_quote(self):
        self.assertBad('diff --git "a/x b/x\n')

    def test_bad_escape_in_quoted_path(self):
        self.assertBad('diff --git "a/\\q" "b/\\q"\n')

    def test_non_utf8_quoted_path(self):
        self.assertBad('diff --git "a/\\377" "b/\\377"\n')

    def test_absolute_path_rejected(self):
        self.assertBad("diff --git a//etc/x b//etc/x\n--- a//etc/x\n+++ b//etc/x\n")

    def test_parent_traversal_rejected(self):
        self.assertBad("diff --git a/../x b/../x\n--- a/../x\n+++ b/../x\n")

    def test_name_without_prefix_in_minus_line(self):
        self.assertBad("diff --git a/x b/x\n--- x\n+++ b/x\n")

    def test_rename_without_target(self):
        self.assertBad("diff --git a/x b/x\nrename from x\n")

    def test_wrong_type_text(self):
        for bad in (None, b"diff", 5, ["diff"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                parse_unified_diff(bad)


class TestRecordValidation(unittest.TestCase):
    def make(self, **overrides):
        values = dict(path="a", old_path=None, status="modified",
                      additions=0, deletions=0, binary=False)
        values.update(overrides)
        return FileStat(**values)

    def test_valid_record(self):
        self.assertEqual(self.make(additions=2).additions, 2)

    def test_unknown_status(self):
        with self.assertRaises(PatchFormatError):
            self.make(status="moved")

    def test_status_must_be_str(self):
        with self.assertRaises(TypeError):
            self.make(status=None)

    def test_negative_count(self):
        with self.assertRaises(PatchFormatError):
            self.make(additions=-1)

    def test_bool_count_rejected(self):
        with self.assertRaises(TypeError):
            self.make(deletions=True)

    def test_float_count_rejected(self):
        with self.assertRaises(TypeError):
            self.make(additions=1.0)

    def test_huge_count_is_accepted_without_overflow(self):
        self.assertEqual(self.make(additions=10**30).additions, 10**30)

    def test_binary_must_be_bool(self):
        with self.assertRaises(TypeError):
            self.make(binary=1)

    def test_binary_with_counts_rejected(self):
        with self.assertRaises(PatchFormatError):
            self.make(binary=True, additions=1)

    def test_rename_requires_old_path(self):
        with self.assertRaises(PatchFormatError):
            self.make(status="renamed")

    def test_modified_must_not_have_old_path(self):
        with self.assertRaises(PatchFormatError):
            self.make(old_path="b")

    def test_path_must_be_str_and_safe(self):
        with self.assertRaises(TypeError):
            self.make(path=["a"])
        with self.assertRaises(PatchFormatError):
            self.make(path="")
        with self.assertRaises(PatchFormatError):
            self.make(path="a/../b")
        with self.assertRaises(PatchFormatError):
            self.make(path="/abs")

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            self.make().path = "b"

    def test_patchstat_rejects_non_tuple(self):
        with self.assertRaises(TypeError):
            PatchStat([self.make()])

    def test_patchstat_rejects_foreign_items(self):
        with self.assertRaises(TypeError):
            PatchStat(("a",))

    def test_patchstat_rejects_unsorted(self):
        with self.assertRaises(PatchFormatError):
            PatchStat((self.make(path="b"), self.make(path="a")))


class TestAllowlist(unittest.TestCase):
    def patch(self, *paths):
        return parse_unified_diff("".join(
            f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n"
            for p in paths
        ))

    def test_all_allowed(self):
        self.assertEqual(disallowed_paths(self.patch("src/a.py", "src/b/c.py"), ["src"]), ())

    def test_outside_prefix_reported_sorted(self):
        p = self.patch("src/a.py", "zz.txt", "docs/x.md")
        self.assertEqual(disallowed_paths(p, ["src/"]), ("docs/x.md", "zz.txt"))

    def test_prefix_is_directory_bounded(self):
        self.assertEqual(disallowed_paths(self.patch("src2/a.py"), ["src"]), ("src2/a.py",))

    def test_exact_file_entry(self):
        self.assertEqual(disallowed_paths(self.patch("setup.cfg"), ["setup.cfg"]), ())

    def test_empty_allowlist_allows_nothing(self):
        self.assertEqual(disallowed_paths(self.patch("a"), []), ("a",))

    def test_empty_patch_has_no_violations(self):
        self.assertEqual(disallowed_paths(PatchStat(()), []), ())

    def test_rename_checks_old_path_too(self):
        text = (
            "diff --git a/src/a b/lib/a\nrename from src/a\nrename to lib/a\n"
        )
        self.assertEqual(disallowed_paths(parse_unified_diff(text), ["src"]), ("lib/a",))
        self.assertEqual(disallowed_paths(parse_unified_diff(text), ["lib"]), ("src/a",))

    def test_allowlist_type_errors(self):
        p = self.patch("a")
        with self.assertRaises(TypeError):
            disallowed_paths(p, "a")
        with self.assertRaises(TypeError):
            disallowed_paths(p, None)
        with self.assertRaises(TypeError):
            disallowed_paths(p, [1])
        with self.assertRaises(TypeError):
            disallowed_paths(None, ["a"])

    def test_allowlist_entry_validation(self):
        p = self.patch("a")
        for bad in ("", "/", "../x", "a//b", "./a"):
            with self.subTest(bad=bad), self.assertRaises(PatchFormatError):
                disallowed_paths(p, [bad])


if __name__ == "__main__":
    unittest.main()
