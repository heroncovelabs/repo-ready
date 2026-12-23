import unittest

from repo_ready.diff_line_stats_counter_a23p1_d23m2_015 import (
    DiffParseError,
    parse_diff,
    totals,
)

MOD = """diff --git a/x.py b/x.py
index 1..2 100644
--- a/x.py
+++ b/x.py
@@ -1,3 +1,3 @@
 keep
--- dashed
+++ plus
 end
"""

RENAME = """diff --git a/old.py b/new.py
similarity index 100%
rename from old.py
rename to new.py
"""


class TestParse(unittest.TestCase):
    def test_modify_counts_dash_content(self) -> None:
        (s,) = parse_diff(MOD)
        self.assertEqual((s.path, s.added, s.deleted, s.renamed), ("x.py", 1, 1, False))

    def test_rename(self) -> None:
        (s,) = parse_diff(RENAME)
        self.assertEqual((s.old_path, s.path, s.renamed), ("old.py", "new.py", True))

    def test_multi_and_totals(self) -> None:
        stats = parse_diff(MOD + RENAME)
        self.assertEqual([s.path for s in stats], ["x.py", "new.py"])
        t = totals(stats)
        self.assertEqual((t.files, t.added, t.deleted, t.renamed), (2, 1, 1, 1))

    def test_new_file_and_no_newline(self) -> None:
        d = "diff --git a/n b/n\nnew file mode 100644\n--- /dev/null\n+++ b/n\n@@ -0,0 +1,2 @@\n+a\n+b\n\\ No newline at end of file\n"
        (s,) = parse_diff(d)
        self.assertEqual((s.added, s.deleted), (2, 0))

    def test_binary(self) -> None:
        d = "diff --git a/i.png b/i.png\nBinary files a/i.png and b/i.png differ\n"
        (s,) = parse_diff(d)
        self.assertTrue(s.binary)
        self.assertEqual(s.added, 0)

    def test_space_in_path(self) -> None:
        d = "diff --git a/a b/c.txt b/a b/c.txt\n@@ -1 +1 @@\n-x\n+y\n"
        (s,) = parse_diff(d)
        self.assertEqual(s.path, "a b/c.txt")

    def test_deterministic(self) -> None:
        self.assertEqual(parse_diff(MOD + RENAME), parse_diff(MOD + RENAME))


class TestErrors(unittest.TestCase):
    def test_bad_inputs(self) -> None:
        bad = [
            None,
            "",
            "   \n",
            "garbage\n",
            "diff --git foo bar\n",
            "diff --git a/x b/x\nwhat\n",
            "diff --git a/x b/x\n@@ -1,2 +1,2 @@\n-a\n",
            "diff --git a/x b/x\n@@ -1 +1 @@\n-a\n+b\nzzz\n",
            "diff --git a/x b/y\nrename from x\n",
            "diff --git a/x b/x\n@@ -1 +1 @@\n!a\n",
        ]
        for b in bad:
            with self.subTest(b=b):
                with self.assertRaises(DiffParseError):
                    parse_diff(b)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
