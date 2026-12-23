import unittest

from repo_ready.diff_line_stats_counter_c23p1 import (
    DiffStatsError,
    count_diff_line_stats,
    summarize_diff_line_stats,
)

MOD = """diff --git a/a.py b/a.py
index 1..2 100644
--- a/a.py
+++ b/a.py
@@ -1,3 +1,4 @@
 keep
-old
+new
+extra
 tail
"""


class TestCounter(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(count_diff_line_stats(""), ())
        self.assertEqual(count_diff_line_stats("\n"), ())

    def test_modified(self) -> None:
        (s,) = count_diff_line_stats(MOD)
        self.assertEqual((s.path, s.added, s.deleted), ("a.py", 2, 1))
        self.assertFalse(s.renamed)
        self.assertEqual(s.status, "modified")

    def test_added_and_deleted(self) -> None:
        text = (
            "diff --git a/n.txt b/n.txt\nnew file mode 100644\n"
            "--- /dev/null\n+++ b/n.txt\n@@ -0,0 +1,2 @@\n+x\n+y\n"
            "diff --git a/d.txt b/d.txt\ndeleted file mode 100644\n"
            "--- a/d.txt\n+++ /dev/null\n@@ -1 +0,0 @@\n-z\n"
        )
        d, n = count_diff_line_stats(text)
        self.assertEqual((d.path, d.status, d.deleted, d.added),
                         ("d.txt", "deleted", 1, 0))
        self.assertEqual((n.path, n.status, n.added), ("n.txt", "added", 2))

    def test_sorted_deterministic(self) -> None:
        other = MOD.replace("a.py", "0.py")
        a = count_diff_line_stats(MOD + other)
        b = count_diff_line_stats(other + MOD)
        self.assertEqual(a, b)
        self.assertEqual([s.path for s in a], ["0.py", "a.py"])

    def test_pure_rename(self) -> None:
        text = (
            "diff --git a/old.py b/new.py\nsimilarity index 100%\n"
            "rename from old.py\nrename to new.py\n"
        )
        (s,) = count_diff_line_stats(text)
        self.assertTrue(s.renamed)
        self.assertEqual((s.path, s.old_path, s.added, s.deleted),
                         ("new.py", "old.py", 0, 0))
        self.assertEqual(summarize_diff_line_stats((s,)).renamed, 1)

    def test_rename_with_changes(self) -> None:
        text = (
            "diff --git a/o b/n\nrename from o\nrename to n\n"
            "--- a/o\n+++ b/n\n@@ -1 +1 @@\n-a\n+b\n"
        )
        (s,) = count_diff_line_stats(text)
        self.assertEqual((s.renamed, s.added, s.deleted), (True, 1, 1))

    def test_content_lines_resembling_headers(self) -> None:
        text = (
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n"
            "--- not a header\n+++ also not\n"
        )
        (s,) = count_diff_line_stats(text)
        self.assertEqual((s.added, s.deleted), (1, 1))

    def test_default_hunk_counts_and_no_newline_marker(self) -> None:
        text = (
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n"
            "\\ No newline at end of file\n+b\n"
            "\\ No newline at end of file\n"
        )
        (s,) = count_diff_line_stats(text)
        self.assertEqual((s.added, s.deleted), (1, 1))

    def test_binary(self) -> None:
        text = (
            "diff --git a/i.png b/i.png\nindex 1..2\n"
            "Binary files a/i.png and b/i.png differ\n"
            "diff --git a/j.bin b/j.bin\nGIT binary patch\nliteral 3\n"
            "+junk\n-junk\n"
        )
        a, b = count_diff_line_stats(text)
        self.assertTrue(a.binary and b.binary)
        self.assertEqual((a.added, a.deleted, b.added, b.deleted),
                         (0, 0, 0, 0))

    def test_mode_only_change(self) -> None:
        text = "diff --git a/s.sh b/s.sh\nold mode 100644\nnew mode 100755\n"
        (s,) = count_diff_line_stats(text)
        self.assertEqual((s.path, s.added, s.deleted), ("s.sh", 0, 0))

    def test_quoted_path(self) -> None:
        text = (
            'diff --git "a/sp\\303\\251 x" "b/sp\\303\\251 x"\n'
            '--- "a/sp\\303\\251 x"\n+++ "b/sp\\303\\251 x"\n'
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        (s,) = count_diff_line_stats(text)
        self.assertEqual(s.path, "spé x")

    def test_plain_unified_diff_without_git_header(self) -> None:
        text = "--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n a\n+b\n--- a/y\n+++ b/y\n@@ -1 +0,0 @@\n-q\n"
        x, y = count_diff_line_stats(text)
        self.assertEqual((x.path, x.added), ("x", 1))
        self.assertEqual((y.path, y.deleted), ("y", 1))

    def test_crlf_lines(self) -> None:
        text = MOD.replace("\n", "\r\n")
        (s,) = count_diff_line_stats(text)
        self.assertEqual((s.path, s.added, s.deleted), ("a.py", 2, 1))

    def test_totals(self) -> None:
        t = summarize_diff_line_stats(count_diff_line_stats(MOD + MOD.replace("a.py", "b.py")))
        self.assertEqual((t.files, t.added, t.deleted, t.renamed), (2, 4, 2, 0))

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            count_diff_line_stats(b"x")  # type: ignore[arg-type]
        bad = [
            "garbage\n",
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ bogus @@\n",
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n",
            "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\nzzz\n"
            "@@ -1 +1 @@\n",
            "@@ -1 +1 @@\n-a\n+b\n",
            "diff --git a/o b/n\nrename from o\n",
            'diff --git "a/x b/x\n',
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DiffStatsError):
                count_diff_line_stats(text)


if __name__ == "__main__":
    unittest.main()
