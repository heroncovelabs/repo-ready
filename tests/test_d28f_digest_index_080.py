import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_080 import (
    INDEX_VERSION,
    ContentChange,
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
    index_from_records,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()
SHA_C = hashlib.sha256(b"c").hexdigest()
SHA_EMPTY = hashlib.sha256(b"").hexdigest()


def record(path: str, sha256: str = SHA_A, size: int = 1, mode: int = 0o644) -> dict:
    return {"path": path, "sha256": sha256, "size": size, "mode": mode}


def index(*records: dict) -> DigestIndex:
    return index_from_records(records)


class TestIndexEntry(unittest.TestCase):
    def test_boundary_values_are_accepted(self) -> None:
        IndexEntry("a", SHA_EMPTY, 0, 0)
        IndexEntry("a/b/c.txt", SHA_A, 2**40, 0o7777)

    def test_rejects_invalid_fields(self) -> None:
        bad = [
            ("", SHA_A, 1, 0o644),
            ("/abs", SHA_A, 1, 0o644),
            ("a\\b", SHA_A, 1, 0o644),
            ("a//b", SHA_A, 1, 0o644),
            ("a/", SHA_A, 1, 0o644),
            ("./a", SHA_A, 1, 0o644),
            ("a/../b", SHA_A, 1, 0o644),
            ("a\x00b", SHA_A, 1, 0o644),
            (3, SHA_A, 1, 0o644),
            ("a", SHA_A.upper(), 1, 0o644),
            ("a", SHA_A[:-1], 1, 0o644),
            ("a", None, 1, 0o644),
            ("a", SHA_A, -1, 0o644),
            ("a", SHA_A, 1.0, 0o644),
            ("a", SHA_A, True, 0o644),
            ("a", SHA_A, 1, -1),
            ("a", SHA_A, 1, 0o10000),
            ("a", SHA_A, 1, "644"),
            ("a", SHA_A, 1, False),
        ]
        for args in bad:
            with self.subTest(args=args), self.assertRaises(DigestIndexError):
                IndexEntry(*args)


class TestDigestIndex(unittest.TestCase):
    def test_empty_index_is_canonical(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.to_json(), '{"entries":[],"version":1}')
        self.assertEqual(empty.digest(), hashlib.sha256(empty.to_json().encode()).hexdigest())

    def test_canonical_json_round_trips(self) -> None:
        idx = index(record("b.txt", SHA_B), record("a.txt", mode=0o755))
        document = json.loads(idx.to_json())
        self.assertEqual(document["version"], INDEX_VERSION)
        self.assertEqual([entry["path"] for entry in document["entries"]], ["a.txt", "b.txt"])
        self.assertEqual(index_from_records(document["entries"]), idx)

    def test_digest_independent_of_record_order(self) -> None:
        first = index(record("a"), record("b", SHA_B))
        second = index(record("b", SHA_B), record("a"))
        self.assertEqual(first.digest(), second.digest())
        self.assertNotEqual(first.digest(), index(record("a")).digest())

    def test_rejects_unsorted_duplicate_or_wrong_entries(self) -> None:
        a, b = IndexEntry("a", SHA_A, 1, 0o644), IndexEntry("b", SHA_B, 1, 0o644)
        for entries in ((b, a), (a, a), [a], ("a",)):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)


class TestIndexFromRecords(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(index_from_records([]), DigestIndex())

    def test_ignore_globs_filter_paths_and_directories(self) -> None:
        idx = index_from_records(
            [record("src/a.py"), record("src/a.pyc"), record("build/out/x.txt"), record("keep.txt")],
            ignore=["*.pyc", "build"],
        )
        self.assertEqual([entry.path for entry in idx.entries], ["keep.txt", "src/a.py"])

    def test_rejects_malformed_records(self) -> None:
        bad = [
            ["not a mapping"],
            [{"path": "a", "sha256": SHA_A, "size": 1}],
            [{**record("a"), "extra": 1}],
            [record("a"), record("a", SHA_B)],
            [record("../a")],
            [record("a", size=-5)],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_rejects_non_iterable_record_containers(self) -> None:
        for records in ("abc", b"abc", record("a")):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_rejects_bad_ignore_globs(self) -> None:
        for ignore in ("*.pyc", ["", "*.py"], [" "], [None], ["a\x00"]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                index_from_records([], ignore=ignore)


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_hashes_files_with_sizes_and_modes(self) -> None:
        self.write("b.txt", b"b")
        self.write("dir/a.sh", b"a", 0o755)
        self.write("empty", b"")
        idx = build_index(str(self.root))
        self.assertEqual(
            idx.entries,
            (
                IndexEntry("b.txt", SHA_B, 1, 0o644),
                IndexEntry("dir/a.sh", SHA_A, 1, 0o755),
                IndexEntry("empty", SHA_EMPTY, 0, 0o644),
            ),
        )
        self.assertEqual(build_index(self.root).to_json(), idx.to_json())

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"a")
        self.write("drop.pyc", b"b")
        self.write(".git/HEAD", b"c")
        self.write("pkg/node_modules/x.js", b"c")
        idx = build_index(self.root, ignore=["*.pyc", ".git", "*/node_modules"])
        self.assertEqual([entry.path for entry in idx.entries], ["keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_followed(self) -> None:
        self.write("real/file.txt", b"a")
        os.symlink(self.root / "real", self.root / "linkdir")
        os.symlink(self.root / "real" / "file.txt", self.root / "link.txt")
        self.assertEqual([entry.path for entry in build_index(self.root).entries], ["real/file.txt"])

    def test_rejects_missing_root_and_file_root(self) -> None:
        self.write("file.txt", b"a")
        for root in (self.root / "missing", self.root / "file.txt"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        idx = index(record("a"))
        self.assertTrue(diff_indexes(idx, idx).is_empty)

    def test_added_removed_and_modified(self) -> None:
        old = index(record("same"), record("gone", SHA_B), record("edit", SHA_A))
        new = index(record("same"), record("new", SHA_C), record("edit", SHA_B, size=2))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, (ContentChange("edit", SHA_A, SHA_B),))
        self.assertEqual((diff.mode_changed, diff.renamed), ((), ()))
        self.assertFalse(diff.is_empty)

    def test_mode_changes_respect_check_mode(self) -> None:
        old = index(record("run.sh", mode=0o644), record("edit", SHA_A, mode=0o600))
        new = index(record("run.sh", mode=0o755), record("edit", SHA_B, mode=0o644))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.mode_changed, (ModeChange("edit", 0o600, 0o644), ModeChange("run.sh", 0o644, 0o755)))
        self.assertEqual(diff.modified, (ContentChange("edit", SHA_A, SHA_B),))
        unchecked = diff_indexes(old, new, check_mode=False)
        self.assertEqual(unchecked.mode_changed, ())
        self.assertEqual(unchecked.modified, diff.modified)

    def test_rename_pairing_keeps_modes(self) -> None:
        old = index(record("old/name.sh", SHA_A, mode=0o644))
        new = index(record("new/name.sh", SHA_A, mode=0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("old/name.sh", "new/name.sh", SHA_A, 0o644, 0o755),))
        self.assertEqual((diff.added, diff.removed, diff.mode_changed), ((), (), ()))

    def test_rename_requires_matching_size(self) -> None:
        diff = diff_indexes(index(record("x", size=1)), index(record("y", size=2)))
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("y",), ("x",), ()))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = index(record("b1"), record("a1"), record("c1"))
        new = index(record("z2"), record("y2"))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(pair.old_path, pair.new_path) for pair in diff.renamed],
            [("a1", "y2"), ("b1", "z2")],
        )
        self.assertEqual(diff.removed, ("c1",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff, diff_indexes(old, new))

    def test_end_to_end_with_build_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"a")
            before = build_index(root)
            (root / "a.txt").rename(root / "b.txt")
            after = build_index(root)
        diff = diff_indexes(before, after)
        self.assertEqual([(p.old_path, p.new_path) for p in diff.renamed], [("a.txt", "b.txt")])

    def test_rejects_invalid_arguments(self) -> None:
        idx = DigestIndex()
        for args, kwargs in (((idx, [record("a")]), {}), (([], idx), {}), ((idx, idx), {"check_mode": 1})):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(DigestIndexError):
                diff_indexes(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
