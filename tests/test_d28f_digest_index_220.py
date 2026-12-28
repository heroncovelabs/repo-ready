import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_220 import (
    ContentChange,
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
    index_from_records,
    is_ignored,
    to_records,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()
SHA_C = hashlib.sha256(b"c").hexdigest()


def record(path: str, sha256: str = SHA_A, size: int = 1, mode: int = 0o644) -> dict:
    return {"path": path, "sha256": sha256, "size": size, "mode": mode}


def index(*records: dict) -> DigestIndex:
    return index_from_records(records)


class TestEntriesAndRecords(unittest.TestCase):
    def test_records_are_sorted_and_round_trip(self) -> None:
        idx = index(record("b.txt", SHA_B), record("a/z.txt"), record("a.txt", SHA_C, size=0, mode=0o7777))
        self.assertEqual([e.path for e in idx.entries], ["a.txt", "a/z.txt", "b.txt"])
        self.assertEqual(index_from_records(to_records(idx)), idx)

    def test_empty_records(self) -> None:
        idx = index_from_records([])
        self.assertEqual(idx, DigestIndex())
        self.assertEqual(canonical_text(idx), "")
        self.assertEqual(index_digest(idx), hashlib.sha256(b"").hexdigest())

    def test_canonical_text_and_digest_are_order_independent(self) -> None:
        one = index(record("x", SHA_A, 1, 0o755), record("y", SHA_B))
        two = index(record("y", SHA_B), record("x", SHA_A, 1, 0o755))
        self.assertEqual(canonical_text(one), f"{SHA_A} 0755 1 x\n{SHA_B} 0644 1 y\n")
        self.assertEqual(index_digest(one), index_digest(two))
        self.assertNotEqual(index_digest(one), index_digest(index(record("x", SHA_A, 1, 0o644), record("y", SHA_B))))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            record(""),
            record("/abs"),
            record("a/../b"),
            record("./a"),
            record("a//b"),
            record("a/"),
            record("a\\b"),
            record("a\x00b"),
            record(3),
            record("a", sha256=SHA_A.upper()),
            record("a", sha256=SHA_A[:-1]),
            record("a", sha256=None),
            record("a", size=-1),
            record("a", size=True),
            record("a", size=1.0),
            record("a", mode=0o10000),
            record("a", mode=-1),
            {"path": "a", "sha256": SHA_A, "size": 1},
            {**record("a"), "extra": 1},
        ]
        for rec in bad:
            with self.subTest(rec=rec), self.assertRaises(DigestIndexError):
                index_from_records([rec])

    def test_rejects_bad_record_containers(self) -> None:
        for records in (None, "abc", record("a"), 5, [["path", "a"]]):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)

    def test_rejects_duplicate_paths(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            index(record("a"), record("a", SHA_B))

    def test_index_requires_sorted_unique_entries(self) -> None:
        a, b = IndexEntry("a", SHA_A, 1, 0o644), IndexEntry("b", SHA_A, 1, 0o644)
        for entries in ((b, a), (a, a), [a], ("a",)):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)


class TestIgnore(unittest.TestCase):
    def test_matches_path_and_ancestors(self) -> None:
        self.assertTrue(is_ignored(".git/HEAD", [".git"]))
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/x/y.o", ["build/*"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertFalse(is_ignored("README.MD", ["*.md"]))
        self.assertFalse(is_ignored("a", []))

    def test_rejects_bad_patterns(self) -> None:
        for ignore in ("*.pyc", [""], ["  "], [None], ["a\x00"], 7):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a", ignore)


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_indexes_files_with_digests_and_modes(self) -> None:
        self.write("b.txt", b"b")
        self.write("a/run.sh", b"a", 0o755)
        self.write("empty", b"")
        idx = build_index(self.root)
        self.assertEqual(
            idx.entries,
            (
                IndexEntry("a/run.sh", SHA_A, 1, 0o755),
                IndexEntry("b.txt", SHA_B, 1, 0o644),
                IndexEntry("empty", hashlib.sha256(b"").hexdigest(), 0, 0o644),
            ),
        )
        self.assertEqual(build_index(str(self.root)), idx)

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write(".git/HEAD", b"ref")
        self.write("pkg/mod.pyc", b"x")
        self.write("pkg/mod.py", b"a")
        idx = build_index(self.root, ignore=[".git", "*.pyc"])
        self.assertEqual([e.path for e in idx.entries], ["pkg/mod.py"])

    def test_empty_directory_and_symlinks(self) -> None:
        (self.root / "sub").mkdir()
        self.assertEqual(build_index(self.root), DigestIndex())
        self.write("real", b"a")
        try:
            os.symlink(self.root / "real", self.root / "link")
            os.symlink(self.root / "sub", self.root / "dirlink")
        except OSError:
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real"])

    def test_rejects_missing_root_and_bad_ignore(self) -> None:
        self.write("file", b"a")
        for root in (self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty_indexes_are_clean(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_clean)
        idx = index(record("a"), record("b", SHA_B))
        self.assertTrue(diff_indexes(idx, idx).is_clean)

    def test_reports_every_change_kind(self) -> None:
        old = index(
            record("keep"),
            record("edit", SHA_A),
            record("chmod", SHA_B, mode=0o644),
            record("gone", SHA_C, size=9),
            record("old/name", SHA_B, size=5),
        )
        new = index(
            record("keep"),
            record("edit", SHA_C),
            record("chmod", SHA_B, mode=0o755),
            record("fresh", SHA_A, size=3),
            record("new/name", SHA_B, size=5, mode=0o600),
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, (ContentChange("edit", SHA_A, SHA_C),))
        self.assertEqual(diff.mode_changes, (ModeChange("chmod", 0o644, 0o755),))
        self.assertEqual(diff.renamed, (Rename("old/name", "new/name", SHA_B, 0o644, 0o600),))
        self.assertFalse(diff.is_clean)

    def test_content_and_mode_change_on_same_path(self) -> None:
        diff = diff_indexes(index(record("x", SHA_A)), index(record("x", SHA_B, mode=0o755)))
        self.assertEqual(diff.modified, (ContentChange("x", SHA_A, SHA_B),))
        self.assertEqual(diff.mode_changes, (ModeChange("x", 0o644, 0o755),))

    def test_mode_checks_can_be_disabled(self) -> None:
        diff = diff_indexes(index(record("x")), index(record("x", mode=0o755)), check_modes=False)
        self.assertTrue(diff.is_clean)

    def test_rename_pairing_is_deterministic(self) -> None:
        old = index(record("b1"), record("a1"), record("c1"))
        new = index(record("z2"), record("y2"))
        diff = diff_indexes(old, new)
        self.assertEqual([(r.old_path, r.new_path) for r in diff.renamed], [("a1", "y2"), ("b1", "z2")])
        self.assertEqual(diff.removed, ("c1",))
        self.assertEqual(diff.added, ())

    def test_rename_requires_matching_size(self) -> None:
        diff = diff_indexes(index(record("a", size=1)), index(record("b", size=2)))
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes(index(record("a")), index(record("b")), detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_ignore_applies_to_both_sides(self) -> None:
        old = index(record("build/out.o"), record("src/a.py"))
        new = index(record("build/out.o", SHA_B), record("src/a.py"), record("tmp.log"))
        self.assertTrue(diff_indexes(old, new, ignore=["build", "*.log"]).is_clean)

    def test_rejects_invalid_arguments(self) -> None:
        idx = DigestIndex()
        for args, kwargs in (
            ((idx, None), {}),
            (([], idx), {}),
            ((idx, idx), {"ignore": "build"}),
            ((idx, idx), {"ignore": [""]}),
        ):
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(DigestIndexError):
                diff_indexes(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
