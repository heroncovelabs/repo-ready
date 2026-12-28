import dataclasses
import unittest

from repo_ready.d28c_git_patch_stat_014 import (
    FileStat,
    PatchError,
    PatchStat,
    check_allowlist,
    git_patch_stat,
    parse_git_patch,
)

MODIFIED = """\
diff --git a/src/z.py b/src/z.py
index 123abc..456def 100644
--- a/src/z.py
+++ b/src/z.py
@@ -1,3 +1,4 @@ function
 context
-old
+new
+extra
 tail
@@ -9 +10 @@
-before
+after
"""

RENAMED = """\
diff --git a/old/name.txt b/new/name.txt
similarity index 100%
rename from old/name.txt
rename to new/name.txt
"""

class TestPatchStats(unittest.TestCase):
    def test_empty_input(self) -> None:
        for text in ("", "\n", " \t\r\n"):
            with self.subTest(text=text):
                result = parse_git_patch(text)
                self.assertEqual(result, PatchStat())
                self.assertEqual(result.paths, ())
                self.assertEqual((result.additions, result.deletions), (0, 0))
                self.assertEqual(result.disallowed_paths([]), ())

    def test_multiple_hunks_and_aggregate_counts(self) -> None:
        creation = """\
diff --git a/a.txt b/a.txt
new file mode 100644
index 0000000..abc1234
--- /dev/null
+++ b/a.txt
@@ -0,0 +1,2 @@
+first
+second
"""
        result = git_patch_stat(MODIFIED + creation + RENAMED)
        self.assertEqual(
            result.files,
            (
                FileStat(None, "a.txt", 2, 0),
                FileStat("old/name.txt", "new/name.txt"),
                FileStat("src/z.py", "src/z.py", 3, 2),
            ),
        )
        self.assertEqual((result.additions, result.deletions), (5, 2))
        self.assertEqual(result.paths, ("a.txt", "new/name.txt", "old/name.txt", "src/z.py"))
        self.assertEqual(result, parse_git_patch(RENAMED + creation + MODIFIED))

    def test_deleted_file_and_zero_length_ranges(self) -> None:
        text = """\
diff --git a/gone b/gone
deleted file mode 100644
--- a/gone
+++ /dev/null
@@ -1 +0,0 @@
-last
--- a/kept
+++ b/kept
@@ -2,0 +3 @@
+inserted
@@ -7 +7,0 @@
-removed
"""
        deleted, kept = parse_git_patch(text).files
        self.assertEqual(deleted, FileStat("gone", None, 0, 1))
        self.assertEqual(deleted.path, "gone")
        self.assertFalse(deleted.renamed)
        self.assertEqual(kept, FileStat("kept", "kept", 1, 1))

    def test_rename_with_edits_and_spaces(self) -> None:
        text = """\
diff --git a/old file b/new file
similarity index 75%
rename from old file
rename to new file
--- a/old file\t
+++ b/new file\t
@@ -1 +1 @@
-old
+new
"""
        item, = parse_git_patch(text).files
        self.assertTrue(item.renamed)
        self.assertEqual(item.path, "new file")
        self.assertEqual(item, FileStat("old file", "new file", 1, 1))

    def test_standalone_headers_and_timestamps(self) -> None:
        text = (
            "--- old.txt\t2024-01-01 00:00:00 +0000\n"
            "+++ new.txt\t2024-01-02 00:00:00 +0000\n"
            "@@ -1 +1 @@\n-old\n+new"
        )
        item, = parse_git_patch(text).files
        self.assertEqual(item, FileStat("old.txt", "new.txt", 1, 1))
        self.assertTrue(item.renamed)

    def test_git_quoted_utf8_paths(self) -> None:
        text = (
            'diff --git "a/caf\\303\\251.txt" "b/caf\\303\\251.txt"\n'
            '--- "a/caf\\303\\251.txt"\n'
            '+++ "b/caf\\303\\251.txt"\n'
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        self.assertEqual(parse_git_patch(text).paths, ("café.txt",))

    def test_header_like_content_and_no_newline_markers(self) -> None:
        text = (
            "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n"
            "--- a/not-a-header\n"
            "-old\n\\ No newline at end of file\n"
            "+++ b/not-a-header\n"
            "+new\n\\ No newline at end of file\n"
        )
        expected = PatchStat((FileStat("x", "x", 2, 2),))
        self.assertEqual(parse_git_patch(text), expected)
        self.assertEqual(parse_git_patch(text.replace("\n", "\r\n")), expected)
        self.assertEqual(parse_git_patch(text.rstrip("\n")), expected)

    def test_empty_content_lines_and_context(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n \n-\n+\n"
        self.assertEqual(parse_git_patch(text).files, (FileStat("x", "x", 1, 1),))

    def test_metadata_only_and_binary(self) -> None:
        text = """\
diff --git a/script b/script
old mode 100644
new mode 100755
diff --git a/empty b/empty
new file mode 100644
diff --git a/image.png b/image.png
index 123..456 100644
Binary files a/image.png and b/image.png differ
diff --git a/new.bin b/new.bin
new file mode 100644
Binary files /dev/null and b/new.bin differ
"""
        result = parse_git_patch(text)
        self.assertEqual(
            result.files,
            (
                FileStat(None, "empty"),
                FileStat("image.png", "image.png", binary=True),
                FileStat(None, "new.bin", binary=True),
                FileStat("script", "script"),
            ),
        )
        self.assertEqual((result.additions, result.deletions), (0, 0))

    def test_repeated_prefix_inside_repository_path(self) -> None:
        text = "--- a/a/file\n+++ b/a/file\n@@ -1 +1 @@\n-x\n+y\n"
        self.assertEqual(parse_git_patch(text).paths, ("a/file",))

    def test_frozen_results_and_canonical_order(self) -> None:
        first = FileStat("a", "a")
        last = FileStat("z", "z")
        result = PatchStat((last, first))
        self.assertEqual(result.files, (first, last))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.files = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.additions = 3  # type: ignore[misc]

class TestAllowlist(unittest.TestCase):
    def setUp(self) -> None:
        self.stat = parse_git_patch(MODIFIED + RENAMED)

    def test_both_sides_of_rename_are_checked(self) -> None:
        self.assertEqual(check_allowlist(self.stat, ["src/", "new/"]), ("old/name.txt",))
        self.assertEqual(self.stat.disallowed_paths(["src/", "old/"]), ("new/name.txt",))
        self.assertEqual(self.stat.disallowed_paths(["src/z.py", "old/", "new/"]), ())

    def test_empty_allowlist_and_deterministic_violations(self) -> None:
        self.assertEqual(self.stat.disallowed_paths([]), self.stat.paths)
        self.assertEqual(
            self.stat.disallowed_paths(iter(["src/", "src/"])),
            ("new/name.txt", "old/name.txt"),
        )

    def test_literal_paths_and_directory_boundaries(self) -> None:
        stat = PatchStat((
            FileStat("src/file", "src/file"),
            FileStat("src2/file", "src2/file"),
            FileStat("src", "src"),
            FileStat("src/nested/file", "src/nested/file"),
        ))
        self.assertEqual(stat.disallowed_paths(["src/"]), ("src", "src2/file"))
        self.assertEqual(
            stat.disallowed_paths(["src", "src/*"]),
            ("src/file", "src/nested/file", "src2/file"),
        )

    def test_deletion_is_checked(self) -> None:
        stat = PatchStat((FileStat("private/removed", None),))
        self.assertEqual(stat.disallowed_paths(["public/"]), ("private/removed",))

    def test_invalid_allowlists_even_for_empty_patch(self) -> None:
        for rules in ("src/", b"src/", None, [1], ["src/", None]):
            with self.subTest(rules=rules), self.assertRaises(TypeError):
                check_allowlist(PatchStat(), rules)  # type: ignore[arg-type]
        for path in ("", "/", "../", "src//", "src/../x", "./x", "C:/x", "a\\b"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.stat.disallowed_paths([path])
        with self.assertRaises(TypeError):
            check_allowlist("not a stat", [])  # type: ignore[arg-type]

class TestValidation(unittest.TestCase):
    def test_non_string_patch(self) -> None:
        for value in (None, b"", 0, True, [], {}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_git_patch(value)  # type: ignore[arg-type]

    def test_invalid_dataclass_values(self) -> None:
        for count in (True, 1.5, "1", None):
            with self.subTest(count=count), self.assertRaises(TypeError):
                FileStat("x", "x", count)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FileStat("x", "x", deletions=-1)
        with self.assertRaises(ValueError):
            FileStat(None, None)
        with self.assertRaises(TypeError):
            FileStat(1, "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            FileStat("x", "x", binary=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            FileStat("x", "x", additions=1, binary=True)
        with self.assertRaises(TypeError):
            PatchStat(("x",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PatchStat((FileStat("x", "x"), FileStat(None, "x")))

    def test_unsafe_paths(self) -> None:
        for path in ("", "/abs", "../x", "a/../x", "a//x", "./x", "a/", "C:/x",
                     "a\\x", "a\x00x", "a\nx", "a\x7fx"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                FileStat(path, path)
        for path in ("../x", "/abs", "a/../x", "a//x", "./x", "a/", "C:/x", "a\\x"):
            text = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+y\n"
            with self.subTest(path=path), self.assertRaises(PatchError):
                parse_git_patch(text)

    def test_malformed_file_records(self) -> None:
        bad = (
            "not a patch",
            "@@ -1 +1 @@\n-old\n+new\n",
            "diff --git a/x\n",
            "diff --git a/x b/x\n",
            "diff --git a/x b/x\nindex 123..456\n",
            "diff --git a/x b/x\nold mode 100644\n",
            "diff --git a/x b/x\nnew file mode 100644\ndeleted file mode 100644\n",
            "diff --git a/x b/y\nrename from x\n",
            "diff --git a/x b/y\nrename to y\n",
            "diff --git a/x b/y\nrename from z\nrename to y\n",
            "diff --git a/x b/x\nrename from x\nrename to x\n",
            "diff --git a/x b/y\nsimilarity index 101%\nrename from x\nrename to y\n",
            "diff --git a/x b/x\nBinary files a/y and b/y differ\n",
            "diff --git a/x b/x\n--- a/y\n+++ b/y\n@@ -1 +1 @@\n-x\n+y\n",
            "--- a/x\n",
            "+++ b/x\n",
            "--- a/x\n+++ b/x\n",
            "--- /dev/null\n+++ /dev/null\n@@ -1 +1 @@\n-x\n+y\n",
            "--- /dev/null\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n",
            "--- a/x\n+++ /dev/null\n@@ -1 +1 @@\n-x\n+y\n",
            '--- "a/x\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n',
            '--- "a/\\q"\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n',
            '--- "a/\\377"\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n',
            '--- "a/\\056\\056/x"\n+++ b/x\n@@ -1 +1 @@\n-x\n+y\n',
            MODIFIED + MODIFIED,
            MODIFIED + "\x00",
        )
        for text in bad:
            with self.subTest(text=text), self.assertRaises(PatchError):
                parse_git_patch(text)

    def test_malformed_hunks(self) -> None:
        header = "--- a/x\n+++ b/x\n"
        bad = (
            "@@ -1 +1 @\n-x\n+y\n",
            "@@ -1, +1 @@\n-x\n+y\n",
            "@@ --1 +1 @@\n-x\n+y\n",
            "@@ -1 +1 @@junk\n-x\n+y\n",
            "@@ -0 +1 @@\n-x\n+y\n",
            "@@ -1 +0 @@\n-x\n+y\n",
            "@@ -0,0 +0,0 @@\n",
            "@@ -1,2 +1 @@\n-x\n+y\n",
            "@@ -1 +1 @@\n-x\n",
            "@@ -1 +1 @@\n-x\n-y\n+z\n",
            "@@ -1 +1 @@\n-x\n+y\n+extra\n",
            "@@ -1 +1 @@\nplain text\n",
            "@@ -1 +1 @@\n\n-x\n+y\n",
            "@@ -1 +1 @@\n\\ No newline at end of file\n-x\n+y\n",
            "@@ -1 +1 @@\n-x\n+y\n\\ No newline at end of file\n"
            "\\ No newline at end of file\n",
            "@@ -1 +1 @@\n-x\n@@ -2 +2 @@\n-y\n+z\n",
        )
        for hunk in bad:
            with self.subTest(hunk=hunk), self.assertRaisesRegex(PatchError, r"line \d+:"):
                parse_git_patch(header + hunk)

    def test_large_declared_range_is_not_preallocated(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1,999999999999999999 +1 @@\n-x\n+y\n"
        with self.assertRaisesRegex(PatchError, "truncated hunk"):
            parse_git_patch(text)

if __name__ == "__main__":
    unittest.main()
