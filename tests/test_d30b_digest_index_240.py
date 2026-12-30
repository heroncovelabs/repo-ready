import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_240 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndexError,
    EntryChange,
    IndexDiff,
    IndexEntry,
    build_index,
    check_modes,
    diff_indexes,
    is_ignored,
    parse_index,
    render_index,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def entry(path: str, sha256: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha256, size, mode)


class TempTreeCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, rel: str, data: bytes = b"", mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)


class TestIndexEntry(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        self.assertEqual(entry("a", size=0, mode=0).size, 0)
        self.assertEqual(entry("dir/sub file.txt", mode=0o7777).mode, 0o7777)

    def test_rejects_bad_fields(self) -> None:
        bad = [
            ("", SHA_A, 0, 0o644),
            (None, SHA_A, 0, 0o644),
            ("/abs", SHA_A, 0, 0o644),
            ("a/", SHA_A, 0, 0o644),
            ("a//b", SHA_A, 0, 0o644),
            ("./a", SHA_A, 0, 0o644),
            ("a/../b", SHA_A, 0, 0o644),
            ("a\\b", SHA_A, 0, 0o644),
            ("a\nb", SHA_A, 0, 0o644),
            ("a\x7f", SHA_A, 0, 0o644),
            ("bad\udcff", SHA_A, 0, 0o644),
            ("a", "A" * 64, 0, 0o644),
            ("a", "a" * 63, 0, 0o644),
            ("a", "a" * 64 + "\n", 0, 0o644),
            ("a", b"a" * 64, 0, 0o644),
            ("a", SHA_A, -1, 0o644),
            ("a", SHA_A, True, 0o644),
            ("a", SHA_A, 1.0, 0o644),
            ("a", SHA_A, 0, -1),
            ("a", SHA_A, 0, 0o10000),
            ("a", SHA_A, 0, False),
            ("a", SHA_A, 0, "644"),
        ]
        for fields in bad:
            with self.subTest(fields=fields), self.assertRaises(DigestIndexError):
                IndexEntry(*fields)


class TestIsIgnored(unittest.TestCase):
    def test_component_and_path_patterns(self) -> None:
        self.assertTrue(is_ignored("src/__pycache__/x.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("deep/a.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/x", ["build/out"]))
        self.assertTrue(is_ignored("docs/a.md", ["docs/*.md"]))
        self.assertFalse(is_ignored("src/build/out/x", ["build/out"]))
        self.assertFalse(is_ignored("a.py", ["*.pyc"]))
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a.py", []))

    def test_rejects_bad_patterns_and_paths(self) -> None:
        for ignore in ("*.pyc", b"x", None, [""], ["/abs"], ["a/"], ["a\nb"], [3]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a.py", ignore)
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", [])


class TestBuildIndex(TempTreeCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), ())
        (self.root / "empty_dir").mkdir()
        self.assertEqual(build_index(str(self.root)), ())

    def test_indexes_files_sorted_with_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"hello", 0o644)
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"", 0o600)
        self.assertEqual(
            build_index(self.root),
            (
                IndexEntry("a/empty", EMPTY_SHA, 0, 0o600),
                IndexEntry("a/run.sh", hashlib.sha256(b"#!/bin/sh\n").hexdigest(), 10, 0o755),
                IndexEntry("b.txt", hashlib.sha256(b"hello").hexdigest(), 5, 0o644),
            ),
        )

    def test_large_file_spans_chunks(self) -> None:
        data = bytes(range(256)) * 1000
        self.write("big.bin", data)
        (only,) = build_index(self.root)
        self.assertEqual((only.sha256, only.size), (hashlib.sha256(data).hexdigest(), len(data)))

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"x")
        self.write("drop.pyc", b"x")
        self.write("pkg/__pycache__/m.pyc", b"x")
        self.write("build/out/a", b"x")
        self.write("build/keep", b"x")
        paths = [e.path for e in build_index(self.root, ignore=("*.pyc", "__pycache__", "build/out"))]
        self.assertEqual(paths, ["build/keep", "keep.py"])

    def test_symlinks_raise_unless_ignored(self) -> None:
        self.write("target", b"x")
        (self.root / "link").symlink_to("target")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual([e.path for e in build_index(self.root, ignore=["link"])], ["target"])

    def test_unindexable_name_raises_unless_ignored(self) -> None:
        self.write("bad\\name", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual(build_index(self.root, ignore=["bad*"]), ())

    def test_is_deterministic(self) -> None:
        for name in ("z", "m", "a", "B"):
            self.write(f"d/{name}", name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))
        self.assertEqual([e.path for e in build_index(self.root)], ["d/B", "d/a", "d/m", "d/z"])

    def test_rejects_bad_root_and_ignore(self) -> None:
        self.write("file", b"x")
        for root in (self.root / "missing", self.root / "file", b"/tmp", None, 3):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class TestRenderAndParse(unittest.TestCase):
    def test_round_trip_is_canonical(self) -> None:
        entries = [entry("z", SHA_B, 0, 0o755), entry("a b/c", SHA_A, 12, 0o644)]
        text = render_index(entries)
        self.assertEqual(text, f"{SHA_A} 0644 12 a b/c\n{SHA_B} 0755 0 z\n")
        self.assertEqual(parse_index(text), tuple(sorted(entries, key=lambda e: e.path)))
        self.assertEqual(render_index(parse_index(text)), text)

    def test_empty(self) -> None:
        self.assertEqual(render_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_parse_sorts_unordered_records(self) -> None:
        text = f"{SHA_B} 0644 1 z\n{SHA_A} 0644 1 a\n"
        self.assertEqual([e.path for e in parse_index(text)], ["a", "z"])

    def test_parse_rejects_malformed_text(self) -> None:
        good = f"{SHA_A} 0644 1 a"
        bad = [
            good,
            good + "\n\n",
            "\n",
            good + "\r\n",
            good + "\n" + good + "\n",
            f"{SHA_A.upper()} 0644 1 a\n",
            f"{SHA_A[:-1]} 0644 1 a\n",
            f"{SHA_A} 644 1 a\n",
            f"{SHA_A} 10644 1 a\n",
            f"{SHA_A} 0844 1 a\n",
            f"{SHA_A} 0644 01 a\n",
            f"{SHA_A} 0644 -1 a\n",
            f"{SHA_A} 0644 1\n",
            f"{SHA_A} 0644 1 \n",
            f"{SHA_A}  0644 1 a\n",
            f"{SHA_A}\t0644 1 a\n",
            f"{SHA_A} 0644 1 /a\n",
            f"{SHA_A} 0644 1 a/../b\n",
            f"{SHA_A} 0644 1 a\tb\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)
        with self.assertRaises(DigestIndexError):
            parse_index(b"")

    def test_render_rejects_bad_entries(self) -> None:
        for entries in ("abc", None, [("a", SHA_A, 1, 0o644)], [entry("a"), entry("a", SHA_B)]):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                render_index(entries)


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes_sorted(self) -> None:
        entries = [entry("z", mode=0o600), entry("ok", mode=0o644), entry("exe", mode=0o755), entry("a", mode=0o777)]
        self.assertEqual(check_modes(entries), (entry("a", mode=0o777), entry("z", mode=0o600)))
        self.assertEqual(check_modes(entries, allowed=[0o600, 0o644, 0o755, 0o777]), ())
        self.assertEqual(check_modes([]), ())
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))

    def test_boundary_modes(self) -> None:
        entries = [entry("a", mode=0), entry("b", mode=0o7777)]
        self.assertEqual(check_modes(entries, allowed=[0, 0o7777]), ())

    def test_rejects_bad_allowed(self) -> None:
        for allowed in ([], "644", None, [-1], [0o10000], [True], ["0644"], [6.0], [[0o644]]):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes([entry("a")], allowed=allowed)
        with self.assertRaises(DigestIndexError):
            check_modes([object()])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertEqual(diff_indexes([], []), IndexDiff((), (), (), ()))
        same = [entry("a"), entry("b", SHA_B)]
        diff = diff_indexes(same, list(reversed(same)))
        self.assertTrue(diff.is_empty)

    def test_added_removed_modified(self) -> None:
        old = [entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A), entry("chmod", SHA_A, mode=0o644)]
        new = [entry("keep"), entry("fresh", SHA_C), entry("edit", SHA_B, 2), entry("chmod", SHA_A, mode=0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("fresh", SHA_C),))
        self.assertEqual(diff.removed, (entry("gone", SHA_B),))
        self.assertEqual([c.old.path for c in diff.modified], ["chmod", "edit"])
        chmod, edit = diff.modified
        self.assertEqual((chmod.content_changed, chmod.mode_changed), (False, True))
        self.assertEqual((edit.content_changed, edit.mode_changed), (True, False))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_rename_pairing(self) -> None:
        old = [entry("old/name.py", SHA_A, 3, 0o644)]
        new = [entry("new/name.py", SHA_A, 3, 0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (EntryChange(old[0], new[0]),))
        self.assertEqual((diff.added, diff.removed, diff.modified), ((), (), ()))
        self.assertTrue(diff.renamed[0].mode_changed)
        self.assertFalse(diff.renamed[0].content_changed)

    def test_rename_requires_same_size(self) -> None:
        diff = diff_indexes([entry("a", SHA_A, 1)], [entry("b", SHA_A, 2)])
        self.assertEqual(diff.renamed, ())
        self.assertEqual((len(diff.added), len(diff.removed)), (1, 1))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = [entry("r2"), entry("r1"), entry("r3"), entry("x", SHA_B)]
        new = [entry("n2"), entry("n1"), entry("y", SHA_C)]
        diff = diff_indexes(old, new)
        self.assertEqual([(c.old.path, c.new.path) for c in diff.renamed], [("r1", "n1"), ("r2", "n2")])
        self.assertEqual([e.path for e in diff.removed], ["r3", "x"])
        self.assertEqual([e.path for e in diff.added], ["y"])
        self.assertEqual(diff, diff_indexes(list(reversed(old)), list(reversed(new))))

    def test_rejects_bad_inputs(self) -> None:
        cases = [
            (None, []),
            ([], "abc"),
            ([entry("a"), entry("a", SHA_B)], []),
            ([], [{"path": "a"}]),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)


class TestBuildAndDiffEndToEnd(TempTreeCase):
    def test_tree_changes_are_reported(self) -> None:
        self.write("src/a.py", b"print(1)\n")
        self.write("src/b.py", b"print(2)\n")
        self.write("run.sh", b"echo\n", 0o644)
        before = parse_index(render_index(build_index(self.root)))
        os.rename(self.root / "src/a.py", self.root / "src/moved.py")
        self.write("src/b.py", b"print(3)\n")
        os.chmod(self.root / "run.sh", 0o755)
        diff = diff_indexes(before, build_index(self.root))
        self.assertEqual([(c.old.path, c.new.path) for c in diff.renamed], [("src/a.py", "src/moved.py")])
        self.assertEqual([c.old.path for c in diff.modified], ["run.sh", "src/b.py"])
        self.assertEqual((diff.added, diff.removed), ((), ()))


if __name__ == "__main__":
    unittest.main()
