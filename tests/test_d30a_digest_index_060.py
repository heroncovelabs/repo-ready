import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_060 import (
    DigestIndexError,
    EntryChange,
    FileIndex,
    IndexDiff,
    IndexEntry,
    build_index,
    diff_indexes,
    scan_directory,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def entry(path: str, text: str = "x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(text), mode)


def paths(index: FileIndex) -> list[str]:
    return [item.path for item in index.entries]


class TestBuildIndex(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(build_index([]), FileIndex())
        self.assertEqual(FileIndex().to_json(), '{"files":[]}\n')
        self.assertTrue(diff_indexes(FileIndex(), FileIndex()).is_empty)

    def test_order_and_digest_are_canonical(self) -> None:
        records = [entry("b"), {"path": "a", "sha256": sha("x"), "mode": 0o644}]
        index = build_index(records)
        self.assertEqual(paths(index), ["a", "b"])
        self.assertEqual(index, build_index(reversed(records)))
        self.assertEqual(index.digest(), sha(index.to_json()))

    def test_mode_boundaries(self) -> None:
        for mode in (0, 0o7777):
            self.assertEqual(entry("a", mode=mode).mode, mode)
        for mode in (-1, 0o10000, True, 1.0, "644"):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                entry("a", mode=mode)

    def test_rejects_bad_paths_and_digests(self) -> None:
        for path in ("", "/a", "a/", "a//b", "./a", "a/..", "a\\b", "a\nb", "\udcff", None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0)

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "sha256": sha("x"), "mode": 0}
        for records in (
            None,
            "a",
            good,
            [None],
            [{}],
            [{**good, "size": 1}],
            [{"path": "a", "mode": 0}],
            [good, good],
            [entry("a"), entry("a/b")],
        ):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)
        with self.assertRaises(DigestIndexError):
            FileIndex((entry("b"), entry("a")))


class TestIgnore(unittest.TestCase):
    PATHS = ["a.log", "build/x", "docs/build", "src/a.py", "src/deep/b.py", "src/a.pyc"]

    def kept(self, *ignore: str) -> list[str]:
        return paths(build_index([entry(p) for p in self.PATHS], ignore))

    def removed(self, *ignore: str) -> set[str]:
        return set(self.PATHS) - set(self.kept(*ignore))

    def test_glob_semantics(self) -> None:
        cases = {
            "*.log": {"a.log"},
            "build": {"build/x", "docs/build"},
            "build/": {"build/x"},
            "src/*.py": {"src/a.py"},
            "src/**/*.py": {"src/a.py", "src/deep/b.py"},
            "**/b.py": {"src/deep/b.py"},
            "src/**": {"src/a.py", "src/deep/b.py", "src/a.pyc"},
            "a.py/**": set(),
            "*.p[!y]": set(),
            "*.LOG": set(),
            "deep/b.py": set(),
        }
        for pattern, expected in cases.items():
            with self.subTest(pattern=pattern):
                self.assertEqual(self.removed(pattern), expected)

    def test_rejects_bad_globs(self) -> None:
        for pattern in ("", "/", "/a", "a//b", "!a", "a**", "[", "[]", "[z-a]", "[^a]", "a\\*", "../a", 1):
            with self.subTest(pattern=pattern), self.assertRaises(DigestIndexError):
                build_index([], [pattern])
        with self.assertRaises(DigestIndexError):
            build_index([], "*.log")


class TestDiff(unittest.TestCase):
    def test_classifies_changes(self) -> None:
        old = build_index([entry("same"), entry("edit", "1"), entry("chmod", "c"), entry("gone", "g")])
        new = build_index(
            [entry("same"), entry("edit", "2", 0o755), entry("chmod", "c", 0o755), entry("new", "n")]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", "n"),))
        self.assertEqual(diff.removed, (entry("gone", "g"),))
        self.assertEqual([c.new.path for c in diff.modified], ["edit"])
        self.assertEqual([c.new.path for c in diff.mode_changed], ["chmod"])
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff_indexes(old, new, check_mode=False).mode_changed, ())

    def test_rename_pairing_prefers_name_then_mode(self) -> None:
        old = build_index([entry("a/one"), entry("a/two", mode=0o755), entry("a/three")])
        new = build_index([entry("b/0", mode=0o755), entry("b/three")])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                EntryChange(entry("a/three"), entry("b/three")),
                EntryChange(entry("a/two", mode=0o755), entry("b/0", mode=0o755)),
            ),
        )
        self.assertEqual(diff.removed, (entry("a/one"),))
        self.assertEqual(diff.added, ())

    def test_duplicate_content_pairs_in_path_order(self) -> None:
        old = build_index([entry("b"), entry("a")])
        new = build_index([entry("e"), entry("d"), entry("c")])
        diff = diff_indexes(old, new)
        self.assertEqual([(c.old.path, c.new.path) for c in diff.renamed], [("a", "c"), ("b", "d")])
        self.assertEqual(diff, IndexDiff(added=(entry("e"),), renamed=diff.renamed))

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], FileIndex())
        with self.assertRaises(DigestIndexError):
            diff_indexes(FileIndex(), FileIndex(), check_mode=1)


class TestScanDirectory(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_hashes_files_and_skips_ignored(self) -> None:
        (self.root / "sub").mkdir()
        (self.root / "skip").mkdir()
        (self.root / "sub" / "f").write_text("hello")
        (self.root / "empty").write_text("")
        (self.root / "skip" / "f").write_text("no")
        os.chmod(self.root / "sub" / "f", 0o755)
        os.chmod(self.root / "empty", 0o600)
        index = scan_directory(self.root, ["skip/"])
        self.assertEqual(index.entries, (entry("empty", "", 0o600), entry("sub/f", "hello", 0o755)))

    def test_rejects_symlink_unless_ignored(self) -> None:
        os.symlink("missing", self.root / "link")
        with self.assertRaises(DigestIndexError):
            scan_directory(self.root)
        self.assertEqual(scan_directory(self.root, ["link"]), FileIndex())

    def test_rejects_missing_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            scan_directory(self.root / "nope")


if __name__ == "__main__":
    unittest.main()
