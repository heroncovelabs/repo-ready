import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_180 import (
    DEFAULT_ALLOWED_MODES,
    DigestIndex,
    DigestIndexError,
    EntryChange,
    IndexEntry,
    Rename,
    build_index,
    check_modes,
    diff_indexes,
    is_ignored,
    parse_index,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, digest, size, mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = IndexEntry("src/a b.py", SHA_A, 0, 0o755)
        self.assertEqual(item.to_line(), f"{SHA_A} 0755 0 src/a b.py")

    def test_boundary_modes_and_sizes(self) -> None:
        self.assertEqual(entry("x", mode=0).to_line(), f"{SHA_A} 0000 1 x")
        self.assertEqual(entry("x", mode=0o777, size=2**40).to_line(), f"{SHA_A} 0777 1099511627776 x")

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\n", " a", "a ", "\x7f", "\udcff", 3, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)

    def test_rejects_bad_fields(self) -> None:
        cases = [
            {"digest": "A" * 64},
            {"digest": "a" * 63},
            {"digest": "a" * 65},
            {"digest": SHA_A + "\n"},
            {"digest": None},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o1000},
            {"mode": 0o4755},
            {"mode": False},
            {"mode": "0644"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DigestIndexError):
                entry("x", **kwargs)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.to_text(), "")
        self.assertEqual(empty.digest(), sha(b""))

    def test_from_entries_sorts_and_text_is_canonical(self) -> None:
        built = index(entry("b"), entry("a/z", SHA_B, 2, 0o755))
        self.assertEqual([e.path for e in built.entries], ["a/z", "b"])
        text = f"{SHA_B} 0755 2 a/z\n{SHA_A} 0644 1 b\n"
        self.assertEqual(built.to_text(), text)
        self.assertEqual(built.digest(), sha(text.encode()))
        self.assertEqual(built, index(entry("a/z", SHA_B, 2, 0o755), entry("b")))

    def test_rejects_unsorted_duplicates_and_bad_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", SHA_B))
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))
        for entries in (None, ["a"], [entry("a"), None]):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex.from_entries(entries)


class TestParseIndex(unittest.TestCase):
    def test_round_trip(self) -> None:
        original = index(entry("dir/file name.txt", SHA_B, 10, 0o600), entry("z", SHA_C, 0, 0o755))
        self.assertEqual(parse_index(original.to_text()), original)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_records(self) -> None:
        good = f"{SHA_A} 0644 1 a\n"
        cases = [
            "\n",
            f"{SHA_A} 0644 1 a",
            good + "\n",
            "\n" + good,
            f"{SHA_A} 0644 1 a\r\n",
            f"{SHA_A}  0644 1 a\n",
            f"{SHA_A} 644 1 a\n",
            f"{SHA_A} 00644 1 a\n",
            f"{SHA_A} 0844 1 a\n",
            f"{SHA_A} 1644 1 a\n",
            f"{SHA_A} 0644 01 a\n",
            f"{SHA_A} 0644 -1 a\n",
            f"{SHA_A} 0644 1\n",
            f"{SHA_A} 0644 1 \n",
            f"{SHA_A} 0644 1 /a\n",
            f"{SHA_A} 0644 1 a/../b\n",
            f"{SHA_A.upper()} 0644 1 a\n",
            f"{SHA_A[:-1]} 0644 1 a\n",
            f"{SHA_A} 0644 1 b\n{SHA_A} 0644 1 a\n",
            good + good,
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_non_string(self) -> None:
        for value in (None, b"", ["x"]):
            with self.subTest(value=value), self.assertRaises(DigestIndexError):
                parse_index(value)


class TestIsIgnored(unittest.TestCase):
    def test_matches_path_or_parent_directory(self) -> None:
        self.assertTrue(is_ignored("build/out/a.o", ["build"]))
        self.assertTrue(is_ignored("src/a.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("pkg/__pycache__/m.pyc", ["*/__pycache__"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertFalse(is_ignored("README.md", []))
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))

    def test_rejects_bad_globs(self) -> None:
        for globs in (["/abs"], [""], ["a//b"], ["a/"], ["a\nb"], ["*\n"], [" a"], ["a\\b"], [3], "*.pyc", None, 3):
            with self.subTest(globs=globs), self.assertRaises(DigestIndexError):
                is_ignored("a", globs)

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", [])


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_with_ignores(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        self.write("build/out.o", b"x")
        self.write("src/m.pyc", b"y")
        result = build_index(str(self.root), ignore=["build", "*.pyc"])
        self.assertEqual(
            result,
            DigestIndex(
                (
                    IndexEntry("a/empty", sha(b""), 0, 0o644),
                    IndexEntry("a/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                    IndexEntry("b.txt", sha(b"bee"), 3, 0o644),
                )
            ),
        )
        self.assertEqual(build_index(self.root, ignore=("build", "*.pyc")), result)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real/f", b"data")
        try:
            (self.root / "link").symlink_to(self.root / "real" / "f")
            (self.root / "dirlink").symlink_to(self.root / "real", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlinks")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real/f"])

    def test_rejects_bad_root_and_ignore(self) -> None:
        self.write("file", b"x")
        for root in (self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        for ignore in ("build", ["/build"], [None]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=ignore)

    def test_rejects_unrepresentable_file_name(self) -> None:
        try:
            self.write("bad\nname", b"x")
        except OSError:
            self.skipTest("file system rejects newline in names")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes_in_order(self) -> None:
        idx = index(entry("c", mode=0o777), entry("a", mode=0o644), entry("b", mode=0o600))
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))
        self.assertEqual([e.path for e in check_modes(idx)], ["b", "c"])
        self.assertEqual(check_modes(idx, allowed=[0o600, 0o644, 0o777]), ())
        self.assertEqual(check_modes(DigestIndex()), ())

    def test_rejects_bad_arguments(self) -> None:
        for allowed in ([], [0o1000], [-1], [True], ["0644"], [[0o644]], "644", None, 0o644):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed=allowed)
        with self.assertRaises(DigestIndexError):
            check_modes("index")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).identical)
        same = index(entry("a"), entry("b", SHA_B))
        self.assertTrue(diff_indexes(same, same).identical)

    def test_added_removed_modified_and_mode_changes(self) -> None:
        old = index(entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A, 1), entry("chmod", SHA_C))
        new = index(
            entry("keep"),
            entry("edit", SHA_A, 2, 0o755),
            entry("chmod", SHA_C, mode=0o755),
            entry("fresh", "d" * 64),
        )
        diff = diff_indexes(old, new)
        self.assertFalse(diff.identical)
        self.assertEqual(diff.added, (entry("fresh", "d" * 64),))
        self.assertEqual(diff.removed, (entry("gone", SHA_B),))
        self.assertEqual(diff.modified, (EntryChange(entry("edit", SHA_A, 1), entry("edit", SHA_A, 2, 0o755)),))
        self.assertEqual(
            [change.new.path for change in diff.mode_changed],
            ["chmod", "edit"],
        )
        self.assertEqual(diff.renamed, ())

    def test_rename_pairing_is_deterministic(self) -> None:
        old = index(entry("old2"), entry("old1"), entry("old3"), entry("other", SHA_B))
        new = index(entry("new_b"), entry("new_a"), entry("other2", SHA_B, 2))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename(entry("old1"), entry("new_a")), Rename(entry("old2"), entry("new_b"))),
        )
        self.assertEqual(diff.removed, (entry("old3"), entry("other", SHA_B)))
        self.assertEqual(diff.added, (entry("other2", SHA_B, 2),))
        self.assertEqual(diff, diff_indexes(old, new))

    def test_rename_keeps_new_mode(self) -> None:
        diff = diff_indexes(index(entry("a")), index(entry("b", mode=0o755)))
        self.assertEqual(diff.renamed, (Rename(entry("a"), entry("b", mode=0o755)),))
        self.assertEqual((diff.added, diff.removed, diff.mode_changed), ((), (), ()))

    def test_rejects_non_index_arguments(self) -> None:
        for old, new in ((DigestIndex(), None), ("", DigestIndex()), ((), ())):
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)


if __name__ == "__main__":
    unittest.main()
