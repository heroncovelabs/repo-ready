import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from repo_ready import ontology_utils_symbol_reference_indexer as indexer
from repo_ready.ontology_utils_symbol_reference_indexer import (
    Symbol,
    SymbolIndex,
    index_repository,
    index_source,
)


def rows(source):
    return [
        (s.qualname, s.kind, s.start_line, s.end_line)
        for s in index_source(textwrap.dedent(source))
    ]


class TestDefinitions(unittest.TestCase):
    def test_classes_functions_and_nesting(self):
        source = """\
        class Outer:
            class Inner:
                pass

            async def run(self):
                def helper():
                    return 1
                return helper

        def top():
            pass
        """
        self.assertEqual(
            rows(source),
            [
                ("Outer", "class", 1, 8),
                ("Outer.Inner", "class", 2, 3),
                ("Outer.run", "function", 5, 8),
                ("Outer.run.helper", "function", 6, 7),
                ("top", "function", 10, 11),
            ],
        )

    def test_range_starts_at_first_decorator(self):
        source = """\
        @first
        @second(
            1,
        )
        def f():
            pass
        """
        self.assertEqual(rows(source), [("f", "function", 1, 6)])

    def test_definitions_in_compound_statements(self):
        source = """\
        if flag:
            def a(): pass
        else:
            def a(): pass
        try:
            B = 1
        except ImportError:
            C = 2
        else:
            D = 3
        finally:
            E = 4
        with ctx():
            F = 5
        for x in y:
            G = 6
        while z:
            H = 7
        match v:
            case 1:
                I = 8
        """
        self.assertEqual(
            [(r[0], r[2]) for r in rows(source)],
            [("a", 2), ("a", 4), ("B", 6), ("C", 8), ("D", 10),
             ("E", 12), ("F", 14), ("G", 16), ("H", 18), ("I", 21)],
        )

    def test_long_elif_chain(self):
        source = "if x == 0:\n    pass\n" + "".join(
            f"elif x == {i}:\n    N{i} = {i}\n" for i in range(1, 1500)
        )
        self.assertEqual(len(index_source(source)), 1499)


class TestConstants(unittest.TestCase):
    def test_upper_case_and_multiline(self):
        source = """\
        MAX_SIZE = 10
        _LIMIT: int = 5
        TABLE = {
            "public repo": 1,
            "private repo": 2,
        }
        class Grade:
            LABEL = "Graded"
        """
        self.assertEqual(
            rows(source),
            [
                ("MAX_SIZE", "constant", 1, 1),
                ("_LIMIT", "constant", 2, 2),
                ("TABLE", "constant", 3, 6),
                ("Grade", "class", 7, 8),
                ("Grade.LABEL", "constant", 8, 8),
            ],
        )

    def test_chained_and_unpacked_targets(self):
        names = [r[0] for r in rows("A = B = 1\nC, [D, *E], f = x\n")]
        self.assertEqual(names, ["A", "B", "C", "D", "E"])

    def test_final_annotations(self):
        source = """\
        a: Final = 1
        b: typing.Final[int] = 2
        c: "Final[int]" = 3
        d: int = 4
        """
        self.assertEqual([r[0] for r in rows(source)], ["a", "b", "c"])

    def test_non_constants_are_ignored(self):
        source = """\
        lower = 1
        Mixed = 2
        __all__ = []
        DECLARED: int
        COUNT += 1
        obj.ATTR = 3
        table["KEY"] = 4

        def f():
            LOCAL = 1
            if LOCAL:
                OTHER = 2
        """
        self.assertEqual([r[0] for r in rows(source)], ["f"])

    def test_class_inside_function_keeps_its_constants(self):
        source = "def f():\n    class C:\n        X = 1\n"
        self.assertEqual([r[0] for r in rows(source)], ["f", "f.C", "f.C.X"])


class TestSourceInput(unittest.TestCase):
    def test_empty_source(self):
        self.assertEqual(index_source(""), ())

    def test_bytes_with_bom_and_crlf(self):
        symbols = index_source(b"\xef\xbb\xbfX = 1\r\ndef f():\r\n    pass\r\n", "m.py")
        self.assertEqual(
            symbols,
            (
                Symbol("m.py", "X", "constant", 1, 1),
                Symbol("m.py", "f", "function", 2, 3),
            ),
        )

    def test_invalid_arguments(self):
        for source, path, error in (
            (None, "m.py", TypeError),
            ("", None, TypeError),
            ("", "  ", ValueError),
            ("def broken(:", "m.py", SyntaxError),
        ):
            with self.subTest(source=source, path=path), self.assertRaises(error):
                index_source(source, path)


class TestRepository(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()

    def write(self, rel, data):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_empty_repository(self):
        self.assertEqual(index_repository(self.root), SymbolIndex())

    def test_sorted_relative_paths_find_and_json(self):
        self.write("z.py", b"def run(): pass\n")
        self.write("pkg/a.py", b"class Job:\n    def run(self): pass\n")
        self.write("notes.txt", b"X = 1\n")
        index = index_repository(str(self.root))
        self.assertEqual(
            [(s.path, s.qualname) for s in index.symbols],
            [("pkg/a.py", "Job"), ("pkg/a.py", "Job.run"), ("z.py", "run")],
        )
        self.assertEqual([s.path for s in index.find("run")], ["pkg/a.py", "z.py"])
        self.assertEqual([s.path for s in index.find("Job.run")], ["pkg/a.py"])
        self.assertEqual(index.find("missing"), ())
        self.assertEqual(json.loads(json.dumps(index.to_dict())), index.to_dict())
        self.assertEqual(index, index_repository(self.root))

    def test_bad_files_are_reported_by_path_only(self):
        self.write("syntax.py", b"TOKEN = 'do-not-echo'\ndef (:\n")
        self.write("nul.py", b"x = 1\x00\n")
        self.write("encoding.py", b"# -*- coding: nope -*-\n")
        self.write("good.py", b"OK = 1\n")
        index = index_repository(self.root)
        self.assertEqual(index.errors, ("encoding.py", "nul.py", "syntax.py"))
        self.assertEqual([s.qualname for s in index.symbols], ["OK"])
        self.assertNotIn("do-not-echo", repr(index))

    def test_oversized_file_is_reported(self):
        self.write("big.py", b"X = 100\n")
        with mock.patch.object(indexer, "MAX_FILE_BYTES", 3):
            self.assertEqual(index_repository(self.root), SymbolIndex((), ("big.py",)))

    def test_unlistable_directory_is_reported(self):
        def fake_walk(top, onerror):
            onerror(PermissionError(13, "denied", os.path.join(top, "locked")))
            return iter(())

        with mock.patch.object(indexer.os, "walk", fake_walk):
            self.assertEqual(index_repository(self.root).errors, ("locked",))

    def test_skipped_directories_and_symlinks(self):
        for rel in (".git/a.py", ".venv/b.py", "node_modules/c.py", "__pycache__/d.py"):
            self.write(rel, b"X = 1\n")
        outside = self.root.parent / "outside"
        outside.mkdir()
        (outside / "e.py").write_bytes(b"X = 1\n")
        os.symlink(outside, self.root / "linked")
        os.symlink(outside / "e.py", self.root / "link.py")
        self.assertEqual(index_repository(self.root), SymbolIndex())

    def test_root_must_be_directory(self):
        file = self.write("f.py", b"")
        for root in (file, self.root / "missing"):
            with self.subTest(root=root.name), self.assertRaises(NotADirectoryError):
                index_repository(root)


if __name__ == "__main__":
    unittest.main()
