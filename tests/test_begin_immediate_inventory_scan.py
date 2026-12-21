import os
import tempfile
import textwrap
import unittest
from pathlib import Path

from repo_ready.begin_immediate_inventory_scan import (
    MODULE_SCOPE,
    Occurrence,
    compare_inventory,
    find_begin_immediate,
    scan_begin_immediate,
    scan_source,
)

STORE_SOURCE = textwrap.dedent(
    '''\
    """Ledger store for the public repo.  BEGIN IMMEDIATE is documented here."""
    import sqlite3

    LOCK_SQL = "BEGIN IMMEDIATE"


    class Store:
        def reserve(self, conn):
            # conn.execute("BEGIN IMMEDIATE") in a comment is ignored
            conn.execute("begin  immediate transaction")
            conn.execute("UPDATE t SET n = n + 1")
            conn.commit()

        async def drain(self, conn):
            await conn.execute(LOCK_SQL)


    def setup(conn):
        conn.executescript("BEGIN IMMEDIATE; CREATE TABLE t (n); COMMIT;")
    '''
)


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class FindBeginImmediateTests(unittest.TestCase):
    def test_matches_plain_and_transaction_forms(self) -> None:
        self.assertEqual(find_begin_immediate("BEGIN IMMEDIATE"), 1)
        self.assertEqual(find_begin_immediate("  begin\n\timmediate  transaction ; "), 1)

    def test_counts_each_statement_in_a_script(self) -> None:
        sql = "BEGIN IMMEDIATE; COMMIT; BEGIN IMMEDIATE TRANSACTION; COMMIT"
        self.assertEqual(find_begin_immediate(sql), 2)

    def test_other_begin_modes_do_not_match(self) -> None:
        for sql in ("BEGIN", "BEGIN DEFERRED", "BEGIN EXCLUSIVE", "BEGIN TRANSACTION"):
            with self.subTest(sql=sql):
                self.assertEqual(find_begin_immediate(sql), 0)

    def test_comments_are_stripped(self) -> None:
        self.assertEqual(find_begin_immediate("-- BEGIN IMMEDIATE\nSELECT 1"), 0)
        self.assertEqual(find_begin_immediate("/* BEGIN IMMEDIATE */ SELECT 1"), 0)
        self.assertEqual(find_begin_immediate("BEGIN /* lock */ IMMEDIATE -- now"), 1)

    def test_quoted_literals_are_not_statements(self) -> None:
        self.assertEqual(find_begin_immediate("SELECT 'x; BEGIN IMMEDIATE'"), 0)
        self.assertEqual(find_begin_immediate('SELECT "a;b"; BEGIN IMMEDIATE'), 1)

    def test_embedded_phrase_is_not_a_statement(self) -> None:
        self.assertEqual(find_begin_immediate("SELECT 'BEGIN IMMEDIATE'"), 0)
        self.assertEqual(find_begin_immediate("BEGIN IMMEDIATELY"), 0)

    def test_empty_sql(self) -> None:
        self.assertEqual(find_begin_immediate(""), 0)
        self.assertEqual(find_begin_immediate(" ; ;"), 0)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            find_begin_immediate(b"BEGIN IMMEDIATE")


class ScanSourceTests(unittest.TestCase):
    def test_discovers_executable_statements_with_scopes(self) -> None:
        found = scan_source(STORE_SOURCE, "pkg/store.py")
        self.assertEqual(
            [(o.line, o.column, o.scope, o.method) for o in found],
            [
                (10, 9, "Store.reserve", "execute"),
                (15, 15, "Store.drain", "execute"),
                (19, 5, "setup", "executescript"),
            ],
        )
        self.assertEqual(found[0].citation, "pkg/store.py:10")

    def test_module_scope_and_sql_keyword(self) -> None:
        found = scan_source('cur.execute(sql="BEGIN IMMEDIATE")\n')
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].scope, MODULE_SCOPE)
        self.assertEqual(found[0].path, "<string>")

    def test_non_executable_strings_are_ignored(self) -> None:
        source = textwrap.dedent(
            '''\
            SQL = "BEGIN IMMEDIATE"
            def f(conn, mode):
                """BEGIN IMMEDIATE"""
                print("BEGIN IMMEDIATE")
                conn.execute(f"BEGIN {mode}")
                conn.execute("BEGIN " + mode)
                conn.execute(other_sql)
                conn.execute()
                conn.fetch("BEGIN IMMEDIATE")
                execute("BEGIN IMMEDIATE")
            '''
        )
        self.assertEqual(scan_source(source), [])

    def test_rebound_constants_are_not_resolved(self) -> None:
        source = textwrap.dedent(
            """\
            SQL = "BEGIN IMMEDIATE"
            SQL = "SELECT 1"
            AUG = "BEGIN IMMEDIATE"
            AUG += "; COMMIT"
            conn.execute(SQL)
            conn.executescript(AUG)
            """
        )
        self.assertEqual(scan_source(source), [])

    def test_annotated_constant_is_resolved(self) -> None:
        source = 'LOCK: str = "BEGIN IMMEDIATE"\nconn.execute(LOCK)\n'
        self.assertEqual([o.line for o in scan_source(source)], [2])

    def test_nested_scopes(self) -> None:
        source = textwrap.dedent(
            """\
            class Outer:
                class Inner:
                    def run(self, c):
                        def step():
                            c.execute("BEGIN IMMEDIATE")
                        return step
            """
        )
        self.assertEqual([o.scope for o in scan_source(source)], ["Outer.Inner.run.step"])

    def test_script_with_two_locks_reports_two_occurrences(self) -> None:
        found = scan_source('c.executescript("BEGIN IMMEDIATE; COMMIT; BEGIN IMMEDIATE;")\n')
        self.assertEqual(len(found), 2)

    def test_deterministic(self) -> None:
        self.assertEqual(scan_source(STORE_SOURCE), scan_source(STORE_SOURCE))

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            scan_source(None)
        with self.assertRaises(SyntaxError):
            scan_source("def broken(:\n")


class CompareInventoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.found = [
            Occurrence("a.py", 3, 5, "Store.reserve", "execute"),
            Occurrence("a.py", 9, 5, "Store.reserve", "execute"),
            Occurrence("b.py", 2, 1, MODULE_SCOPE, "executescript"),
        ]

    def test_matched_undeclared_and_stale(self) -> None:
        result = compare_inventory(
            reversed(self.found),
            [
                {"path": "a.py", "scope": "Store.reserve"},
                {"path": "c.py", "scope": "gone"},
            ],
        )
        self.assertEqual(
            result["matched"], [{"path": "a.py", "scope": "Store.reserve", "lines": [3, 9]}]
        )
        self.assertEqual(
            result["undeclared"],
            [
                {
                    "path": "b.py",
                    "line": 2,
                    "column": 1,
                    "scope": MODULE_SCOPE,
                    "method": "executescript",
                    "citation": "b.py:2",
                }
            ],
        )
        self.assertEqual(result["stale"], [{"path": "c.py", "scope": "gone"}])
        self.assertFalse(result["ok"])

    def test_complete_inventory_is_ok(self) -> None:
        inventory = (
            {"path": "b.py", "scope": MODULE_SCOPE},
            {"path": "a.py", "scope": "Store.reserve"},
        )
        result = compare_inventory(self.found, iter(inventory))
        self.assertTrue(result["ok"])
        self.assertEqual([m["path"] for m in result["matched"]], ["a.py", "b.py"])

    def test_empty_scan_and_inventory(self) -> None:
        self.assertEqual(
            compare_inventory([], []),
            {"matched": [], "undeclared": [], "stale": [], "ok": True},
        )

    def test_rejects_malformed_inventory(self) -> None:
        type_cases = ["a.py", {"path": "a.py", "scope": "f"}, 42, [("a.py", "f")]]
        for inventory in type_cases:
            with self.subTest(inventory=inventory):
                with self.assertRaises(TypeError):
                    compare_inventory([], inventory)
        value_cases = [
            [{"path": "a.py"}],
            [{"path": "a.py", "scope": "f", "owner": "private repo"}],
            [{"path": "", "scope": "f"}],
            [{"path": "a.py", "scope": "  "}],
            [{"path": "a.py", "scope": 3}],
            [{"path": "/abs/a.py", "scope": "f"}],
            [{"path": "pkg\\a.py", "scope": "f"}],
            [{"path": "a.py", "scope": "f"}, {"path": "a.py", "scope": "f"}],
        ]
        for inventory in value_cases:
            with self.subTest(inventory=inventory):
                with self.assertRaises(ValueError):
                    compare_inventory([], inventory)


class ScanTreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_scans_tree_and_audits_inventory(self) -> None:
        _write(self.root, "pkg/store.py", STORE_SOURCE)
        _write(self.root, "pkg/clean.py", "def f(c):\n    c.execute('SELECT 1')\n")
        _write(self.root, "notes.txt", 'conn.execute("BEGIN IMMEDIATE")\n')
        _write(self.root, ".venv/lib.py", 'conn.execute("BEGIN IMMEDIATE")\n')
        _write(self.root, "__pycache__/x.py", 'conn.execute("BEGIN IMMEDIATE")\n')
        inventory = [
            {"path": "pkg/store.py", "scope": "Store.reserve"},
            {"path": "pkg/store.py", "scope": "setup"},
            {"path": "pkg/legacy.py", "scope": "migrate"},
        ]
        result = scan_begin_immediate(str(self.root), inventory)
        self.assertEqual(result["files_scanned"], 2)
        self.assertEqual(result["total_statements"], 3)
        self.assertEqual(
            [s["citation"] for s in result["statements"]],
            ["pkg/store.py:10", "pkg/store.py:15", "pkg/store.py:19"],
        )
        self.assertEqual(
            [(m["scope"], m["lines"]) for m in result["matched"]],
            [("Store.reserve", [10]), ("setup", [19])],
        )
        self.assertEqual([u["scope"] for u in result["undeclared"]], ["Store.drain"])
        self.assertEqual(result["stale"], [{"path": "pkg/legacy.py", "scope": "migrate"}])
        self.assertEqual(result["parse_errors"], [])
        self.assertFalse(result["ok"])

    def test_ok_when_inventory_matches(self) -> None:
        _write(self.root, "db.py", "def lock(c):\n    c.execute('BEGIN IMMEDIATE')\n")
        result = scan_begin_immediate(self.root, iter([{"path": "db.py", "scope": "lock"}]))
        self.assertTrue(result["ok"])
        self.assertEqual(result["matched"], [{"path": "db.py", "scope": "lock", "lines": [2]}])

    def test_parse_errors_are_reported_and_fail_ok(self) -> None:
        _write(self.root, "bad.py", "def broken(:\n")
        (self.root / "latin.py").write_bytes(b"x = '\xff'\n")
        _write(self.root, "nul.py", "x = 1\x00\n")
        result = scan_begin_immediate(self.root, [])
        self.assertEqual(result["files_scanned"], 0)
        self.assertEqual(
            [(e["path"], e["line"]) for e in result["parse_errors"]],
            [("bad.py", 1), ("latin.py", None), ("nul.py", None)],
        )
        self.assertFalse(result["ok"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        _write(Path(outside.name), "ext.py", "c.execute('BEGIN IMMEDIATE')\n")
        try:
            os.symlink(outside.name, self.root / "linked")
            os.symlink(Path(outside.name) / "ext.py", self.root / "ext.py")
        except OSError:
            self.skipTest("cannot create symlinks")
        result = scan_begin_immediate(self.root, [])
        self.assertEqual(result["total_statements"], 0)

    def test_deterministic_output(self) -> None:
        _write(self.root, "b.py", "c.execute('BEGIN IMMEDIATE')\n")
        _write(self.root, "a.py", "c.execute('BEGIN IMMEDIATE')\n")
        first = scan_begin_immediate(self.root, [])
        self.assertEqual(first, scan_begin_immediate(self.root, []))
        self.assertEqual([s["path"] for s in first["statements"]], ["a.py", "b.py"])

    def test_invalid_root_and_inventory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            scan_begin_immediate(self.root / "missing", [])
        _write(self.root, "file.py", "")
        with self.assertRaises(NotADirectoryError):
            scan_begin_immediate(self.root / "file.py", [])
        with self.assertRaises(TypeError):
            scan_begin_immediate(self.root, "pkg/store.py")


if __name__ == "__main__":
    unittest.main()
