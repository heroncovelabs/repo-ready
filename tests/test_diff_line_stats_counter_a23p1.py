import json
import unittest

from repo_ready.diff_line_stats_counter_a23p1 import (
    DiffStats,
    FileStat,
    count_diff_line_stats,
)


def diff(*lines: str) -> str:
    return "\n".join(lines) + "\n"


MODIFIED = diff(
    "diff --git a/app.py b/app.py",
    "index 1111111..2222222 100644",
    "--- a/app.py",
    "+++ b/app.py",
    "@@ -1,3 +1,4 @@",
    " keep",
    "-old",
    "+new",
    "+extra",
    " tail",
)
ADDED = diff(
    "diff --git a/new.txt b/new.txt",
    "new file mode 100644",
    "--- /dev/null",
    "+++ b/new.txt",
    "@@ -0,0 +1,2 @@",
    "+one",
    "+two",
)
DELETED = diff(
    "diff --git a/gone.txt b/gone.txt",
    "deleted file mode 100644",
    "--- a/gone.txt",
    "+++ /dev/null",
    "@@ -1 +0,0 @@",
    "-bye",
)
RENAMED = diff(
    "diff --git a/old name.txt b/new name.txt",
    "similarity index 100%",
    "rename from old name.txt",
    "rename to new name.txt",
)


def only(text: str) -> FileStat:
    (item,) = count_diff_line_stats(text).files
    return item


class HappyPathTests(unittest.TestCase):
    def test_modified(self):
        self.assertEqual(only(MODIFIED), FileStat("app.py", "modified", 2, 1))

    def test_added_and_deleted(self):
        self.assertEqual(only(ADDED), FileStat("new.txt", "added", 2, 0))
        self.assertEqual(only(DELETED), FileStat("gone.txt", "deleted", 0, 1))

    def test_pure_rename(self):
        self.assertEqual(
            only(RENAMED),
            FileStat("new name.txt", "renamed", old_path="old name.txt"),
        )

    def test_rename_with_edits(self):
        text = diff(
            "diff --git a/x.py b/y.py",
            "similarity index 80%",
            "rename from x.py",
            "rename to y.py",
            "--- a/x.py",
            "+++ b/y.py",
            "@@ -1 +1 @@",
            "-a",
            "+b",
        )
        self.assertEqual(only(text), FileStat("y.py", "renamed", 1, 1, "x.py"))

    def test_copy(self):
        text = diff(
            "diff --git a/x b/y", "similarity index 100%", "copy from x", "copy to y"
        )
        self.assertEqual(only(text), FileStat("y", "copied", old_path="x"))

    def test_totals_order_and_determinism(self):
        parts = [MODIFIED, ADDED, DELETED, RENAMED]
        result = count_diff_line_stats("".join(parts))
        self.assertEqual(result, count_diff_line_stats("".join(reversed(parts))))
        self.assertEqual(
            [item.path for item in result.files],
            ["app.py", "gone.txt", "new name.txt", "new.txt"],
        )
        data = result.to_dict()
        self.assertEqual(
            data["totals"],
            {
                "files": 4,
                "files_added": 1,
                "files_deleted": 1,
                "files_renamed": 1,
                "files_copied": 0,
                "files_modified": 1,
                "added_lines": 4,
                "deleted_lines": 2,
            },
        )
        self.assertEqual(json.loads(json.dumps(data)), data)


class EdgeCaseTests(unittest.TestCase):
    def test_empty_input(self):
        for text in ("", "  \n\n"):
            self.assertEqual(count_diff_line_stats(text), DiffStats())

    def test_header_like_hunk_content_is_counted(self):
        text = diff("--- a/q.sql", "+++ b/q.sql", "@@ -1 +1 @@", "--- x", "+++ y")
        self.assertEqual(only(text), FileStat("q.sql", "modified", 1, 1))

    def test_no_newline_marker_and_multiple_hunks(self):
        text = diff(
            "--- a/f",
            "+++ b/f",
            "@@ -1 +1 @@",
            "-a",
            "\\ No newline at end of file",
            "+b",
            "\\ No newline at end of file",
            "@@ -9,0 +10 @@ def f():",
            "+c",
        )
        self.assertEqual(only(text), FileStat("f", "modified", 2, 1))

    def test_crlf_and_unicode_separators(self):
        text = MODIFIED.replace("+extra", "+ex\u2028\x0ctra").replace("\n", "\r\n")
        self.assertEqual(only(text), FileStat("app.py", "modified", 2, 1))

    def test_plain_diff_with_timestamps_and_multiple_files(self):
        text = diff(
            "--- a/one\t2026-01-01",
            "+++ b/one\t2026-01-02",
            "@@ -1 +1 @@",
            "-a",
            "+b",
            "--- /dev/null",
            "+++ two",
            "@@ -0,0 +1 @@",
            "+c",
        )
        self.assertEqual(
            count_diff_line_stats(text).files,
            (FileStat("one", "modified", 1, 1), FileStat("two", "added", 1, 0)),
        )

    def test_top_level_a_directory_without_prefixes(self):
        text = diff("--- a/f", "+++ a/f", "@@ -1 +1 @@", "-x", "+y")
        self.assertEqual(only(text).path, "a/f")

    def test_quoted_path(self):
        text = diff(
            'diff --git "a/caf\\303\\251" "b/caf\\303\\251"',
            "old mode 100644",
            "new mode 100755",
        )
        self.assertEqual(only(text), FileStat("caf\u00e9", "modified"))

    def test_empty_new_file(self):
        text = diff("diff --git a/e b/e", "new file mode 100644")
        self.assertEqual(only(text), FileStat("e", "added"))

    def test_binary_entries(self):
        marker = diff(
            "diff --git a/i.png b/i.png",
            "new file mode 100644",
            "Binary files /dev/null and b/i.png differ",
        )
        self.assertEqual(only(marker), FileStat("i.png", "added", binary=True))
        payload = diff(
            "diff --git a/i.png b/i.png",
            "GIT binary patch",
            "literal 3",
            "+abc",
            "-def",
            "",
        )
        result = count_diff_line_stats(payload + ADDED)
        self.assertEqual(
            result.files[0], FileStat("i.png", "modified", binary=True)
        )
        self.assertEqual(result.added_lines, 2)

    def test_format_patch_series(self):
        preamble = diff("From abc", "Subject: x", "", "- a bullet", "---", " f | 1 +")
        text = preamble + MODIFIED + diff("-- ", "2.43.0", "") + preamble + ADDED
        result = count_diff_line_stats(text)
        self.assertEqual((result.added_lines, result.deleted_lines), (4, 1))


class ErrorTests(unittest.TestCase):
    def test_non_string(self):
        for value in (None, b"diff", 3):
            with self.assertRaises(TypeError):
                count_diff_line_stats(value)

    def test_malformed_input(self):
        header = ("--- a/f", "+++ b/f")
        cases = {
            "not a diff": "hello\n",
            "truncated": diff(*header, "@@ -1,2 +1,2 @@", " a"),
            "truncated by next entry": diff(*header, "@@ -1,2 +1,2 @@", " a") + ADDED,
            "overlong": diff(*header, "@@ -1 +1 @@", "-a", "+b", "+c"),
            "miscounted": diff(*header, "@@ -0,0 +1 @@", "-a"),
            "bad hunk header": diff(*header, "@@ -x +1 @@"),
            "orphan hunk": diff("@@ -1 +1 @@", "-a", "+b"),
            "combined": diff("diff --cc f", "@@@ -1 -1 +1 @@@"),
            "lone old header": diff("diff --git a/f b/f", "--- a/f"),
            "lone new header": diff("diff --git a/f b/f", "+++ b/f"),
            "half rename": diff("diff --git a/f b/g", "rename from f"),
            "no path": diff("diff --git "),
            "unterminated quote": diff('--- "a/f', "+++ b/f"),
            "orphan binary": diff("Binary files a/x and b/x differ"),
        }
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                count_diff_line_stats(text)

    def test_unsafe_paths(self):
        for path in ("../secret", "/etc/passwd", "."):
            text = diff("--- /dev/null", f"+++ {path}", "@@ -0,0 +1 @@", "+x")
            with self.subTest(path), self.assertRaises(ValueError):
                count_diff_line_stats(text)


if __name__ == "__main__":
    unittest.main()
