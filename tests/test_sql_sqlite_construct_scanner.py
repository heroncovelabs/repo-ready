import os
import tempfile
import unittest

from repo_ready.sql_sqlite_construct_scanner import (
    CONSTRUCTS,
    SqliteFinding,
    render_report,
    scan_source,
    scan_tree,
    summarize,
)


def kinds(src):
    return [(f.construct, f.detail) for f in scan_source(src)]


class ScanSourceTests(unittest.TestCase):
    def test_pragma(self):
        self.assertEqual(kinds('c.execute("PRAGMA journal_mode=WAL")'), [("pragma", "journal_mode")])

    def test_indexed_by(self):
        self.assertEqual(
            kinds('q = "SELECT * FROM t INDEXED BY idx_a WHERE a=1"'), [("indexed_by", "idx_a")]
        )

    def test_insert_or(self):
        self.assertEqual(kinds('"insert or ignore into t values (1)"'), [("insert_or_ignore", "ignore")])
        self.assertEqual(kinds('"INSERT OR REPLACE INTO t VALUES (1)"'), [("insert_or_replace", "replace")])

    def test_rowid_and_json_extract(self):
        got = kinds('"SELECT rowid, json_extract(data, 1) FROM t"')
        self.assertEqual(got, [("rowid", "rowid"), ("json_extract", "json_extract")])

    def test_rowid_not_substring(self):
        self.assertEqual(kinds('"SELECT myrowid, t.rowid_x FROM t"'), [])

    def test_code_and_comments_ignored(self):
        self.assertEqual(scan_source("# PRAGMA foo\nrowid = 1\n"), [])

    def test_positions_and_multiline(self):
        src = 'x = 1\nq = """\nSELECT 1;\n  PRAGMA foreign_keys=ON\n"""\n'
        (f,) = scan_source(src, "a.py")
        self.assertEqual((f.path, f.line, f.construct), ("a.py", 4, "pragma"))

    def test_sorted_deterministic(self):
        src = '"json_extract(a)"\n"PRAGMA x"\n'
        self.assertEqual(scan_source(src), scan_source(src))
        self.assertEqual([f.line for f in scan_source(src)], [1, 2])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            scan_source("def (:")
        with self.assertRaises(ValueError):
            scan_source(None)
        with self.assertRaises(ValueError):
            scan_source("x=1", "")


class TreeTests(unittest.TestCase):
    def test_scan_tree_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "pkg"))
            os.makedirs(os.path.join(d, ".git"))
            with open(os.path.join(d, "pkg", "a.py"), "w", encoding="utf-8") as h:
                h.write('Q = "PRAGMA user_version"\n')
            with open(os.path.join(d, "bad.py"), "w", encoding="utf-8") as h:
                h.write("def (:\n")
            with open(os.path.join(d, ".git", "x.py"), "w", encoding="utf-8") as h:
                h.write('Q = "PRAGMA ignored"\n')
            report = scan_tree(d)
        self.assertEqual(report.files_scanned, 2)
        self.assertEqual([f.path for f in report.findings], ["pkg/a.py"])
        self.assertEqual([e.path for e in report.errors], ["bad.py"])
        text = render_report(report)
        self.assertIn("pkg/a.py:1:", text)
        self.assertIn("pragma: 1", text)
        self.assertTrue(text.endswith("\n"))

    def test_missing_root(self):
        with self.assertRaises(ValueError):
            scan_tree("/nonexistent/path/for/scan")
        with self.assertRaises(ValueError):
            scan_tree("")


class SummarizeTests(unittest.TestCase):
    def test_summarize(self):
        counts = summarize(scan_source('"PRAGMA a"\n"PRAGMA b"\n'))
        self.assertEqual(list(counts), list(CONSTRUCTS))
        self.assertEqual(counts["pragma"], 2)
        self.assertEqual(counts["rowid"], 0)

    def test_unknown_construct(self):
        with self.assertRaises(ValueError):
            summarize([SqliteFinding("a.py", 1, 0, "bogus", "")])


if __name__ == "__main__":
    unittest.main()
