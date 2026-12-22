import unittest

from repo_ready.diff_line_stats_counter import (
    DiffParseError,
    count_diff_line_stats,
    format_diff_line_stats,
)

MODIFY = """diff --git a/src/a.py b/src/a.py
index 111..222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -1,3 +1,4 @@
 keep
-old
+new
+extra
 tail
"""

NEW = """diff --git a/b.txt b/b.txt
new file mode 100644
index 0000000..333
--- /dev/null
+++ b/b.txt
@@ -0,0 +1,2 @@
+one
+two
"""

DELETE = """diff --git a/c.txt b/c.txt
deleted file mode 100644
index 333..0000000
--- a/c.txt
+++ /dev/null
@@ -1 +0,0 @@
-gone
\\ No newline at end of file
"""

RENAME = """diff --git a/old.py b/new.py
similarity index 100%
rename from old.py
rename to new.py
"""


class TestCounter(unittest.TestCase):
    def test_modify(self) -> None:
        s = count_diff_line_stats(MODIFY)
        self.assertEqual(len(s.files), 1)
        f = s.files[0]
        self.assertEqual((f.path, f.added, f.deleted, f.renamed), ("src/a.py", 2, 1, False))

    def test_new_and_delete(self) -> None:
        s = count_diff_line_stats(NEW + DELETE)
        self.assertEqual([(f.path, f.added, f.deleted) for f in s.files],
                         [("b.txt", 2, 0), ("c.txt", 0, 1)])

    def test_pure_rename(self) -> None:
        s = count_diff_line_stats(RENAME)
        f = s.files[0]
        self.assertTrue(f.renamed)
        self.assertEqual((f.old_path, f.path, f.added, f.deleted), ("old.py", "new.py", 0, 0))
        self.assertEqual(s.renamed, 1)

    def test_rename_with_edit(self) -> None:
        text = RENAME.replace("100%", "90%") + (
            "--- a/old.py\n+++ b/new.py\n@@ -1 +1 @@\n-x\n+y\n"
        )
        f = count_diff_line_stats(text).files[0]
        self.assertEqual((f.added, f.deleted, f.renamed), (1, 1, True))

    def test_sorted_and_totals(self) -> None:
        s = count_diff_line_stats(NEW + MODIFY + DELETE + RENAME)
        self.assertEqual([f.path for f in s.files], ["b.txt", "c.txt", "new.py", "src/a.py"])
        self.assertEqual((s.added, s.deleted, s.renamed), (4, 2, 1))

    def test_deterministic(self) -> None:
        a = count_diff_line_stats(MODIFY + NEW)
        b = count_diff_line_stats(MODIFY + NEW)
        self.assertEqual(a, b)

    def test_content_looking_like_headers(self) -> None:
        text = (
            "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n"
            "--- not a header\n+++ also not\n"
        )
        f = count_diff_line_stats(text).files[0]
        self.assertEqual((f.added, f.deleted), (1, 1))

    def test_binary_and_mode_only(self) -> None:
        text = (
            "diff --git a/i.png b/i.png\nindex 1..2 100644\n"
            "Binary files a/i.png and b/i.png differ\n"
            "diff --git a/s.sh b/s.sh\nold mode 100644\nnew mode 100755\n"
        )
        s = count_diff_line_stats(text)
        self.assertEqual([(f.path, f.added, f.deleted) for f in s.files],
                         [("i.png", 0, 0), ("s.sh", 0, 0)])

    def test_quoted_path(self) -> None:
        text = 'diff --git "a/d\\303\\251 x" "b/d\\303\\251 x"\n--- "a/d\\303\\251 x"\n+++ "b/d\\303\\251 x"\n@@ -1 +1 @@\n-a\n+b\n'
        self.assertEqual(count_diff_line_stats(text).files[0].path, "dé x")

    def test_path_with_spaces_header_only(self) -> None:
        text = "diff --git a/a b.txt b/a b.txt\nold mode 100644\nnew mode 100755\n"
        self.assertEqual(count_diff_line_stats(text).files[0].path, "a b.txt")

    def test_multiple_hunks_default_count(self) -> None:
        text = "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n@@ -5 +5,2 @@\n-c\n+d\n+e\n"
        f = count_diff_line_stats(text).files[0]
        self.assertEqual((f.added, f.deleted), (3, 2))

    def test_empty(self) -> None:
        s = count_diff_line_stats("")
        self.assertEqual((s.files, s.added, s.deleted, s.renamed), ((), 0, 0, 0))

    def test_format(self) -> None:
        out = format_diff_line_stats(count_diff_line_stats(MODIFY + RENAME))
        self.assertEqual(
            out,
            "+0 -0 old.py -> new.py\n+2 -1 src/a.py\n"
            "total: 2 files, +2 -1, 1 renamed\n",
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            count_diff_line_stats(b"x")  # type: ignore[arg-type]
        bad = [
            "garbage\n",
            "just text",
            MODIFY.rsplit("\n", 2)[0] + "\n",  # truncated hunk
            MODIFY + " extra\n",
            "diff --git a/f b/f\n@@ bogus @@\n",
            "diff --git a/f b/f\nrename from f\n",
            "diff --git a/f b/f\nweird line\n",
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n?x\n",
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n-b\n",
            'diff --git a/f b/f\n--- "a/f\n',
            "diff --git a/f b/g\n",
            "diff --git \n",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(DiffParseError):
                    count_diff_line_stats(text)

    def test_hunk_without_file(self) -> None:
        with self.assertRaises(DiffParseError):
            count_diff_line_stats("@@ -1 +1 @@\n-a\n+b\n")


if __name__ == "__main__":
    unittest.main()
