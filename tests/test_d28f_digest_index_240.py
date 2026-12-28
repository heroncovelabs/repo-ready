import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_240 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Modification,
    Rename,
    build_index,
    canonical_text,
    diff_indexes,
    index_digest,
    parse_records,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, digest, size, mode)


class TestIndexEntry(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(entry("a", size=0, mode=0).mode, 0)
        self.assertEqual(entry("a/b/c.txt", mode=0o7777).mode, 0o7777)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            ("", SHA_A, 0, 0o644),
            ("/abs", SHA_A, 0, 0o644),
            ("a\\b", SHA_A, 0, 0o644),
            ("a//b", SHA_A, 0, 0o644),
            ("a/../b", SHA_A, 0, 0o644),
            ("./a", SHA_A, 0, 0o644),
            ("a/", SHA_A, 0, 0o644),
            ("a\nb", SHA_A, 0, 0o644),
            (3, SHA_A, 0, 0o644),
            ("a", "A" * 64, 0, 0o644),
            ("a", "a" * 63, 0, 0o644),
            ("a", None, 0, 0o644),
            ("a", SHA_A, -1, 0o644),
            ("a", SHA_A, True, 0o644),
            ("a", SHA_A, 1.0, 0o644),
            ("a", SHA_A, 0, -1),
            ("a", SHA_A, 0, 0o10000),
            ("a", SHA_A, 0, False),
        ]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(DigestIndexError):
                IndexEntry(*args)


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
        self.assertEqual(build_index(self.root), ())

    def test_indexes_files_sorted_with_digest_size_and_mode(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        self.assertEqual(
            build_index(str(self.root)),
            (
                IndexEntry("a/empty", sha(b""), 0, 0o644),
                IndexEntry("a/z.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                IndexEntry("b.txt", sha(b"bee"), 3, 0o644),
            ),
        )

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"x")
        self.write("drop.pyc", b"x")
        self.write("pkg/__pycache__/m.pyc", b"x")
        self.write("pkg/mod.py", b"x")
        self.write("build/out/bin", b"x")
        self.write("docs/_build/index.html", b"x")
        self.write("docs/index.md", b"x")
        index = build_index(self.root, ignore=["*.pyc", "__pycache__", "build", "docs/_build"])
        self.assertEqual([e.path for e in index], ["docs/index.md", "keep.py", "pkg/mod.py"])

    def test_slash_pattern_matches_full_path_only(self) -> None:
        self.write("a/x.log", b"x")
        self.write("b/a/x.log", b"x")
        index = build_index(self.root, ignore=["a/*.log"])
        self.assertEqual([e.path for e in index], ["b/a/x.log"])

    def test_symlinks_are_skipped(self) -> None:
        self.write("real.txt", b"data")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        self.assertEqual([e.path for e in build_index(self.root)], ["real.txt"])

    def test_is_deterministic(self) -> None:
        for i in range(5):
            self.write(f"d{i % 2}/f{i}", bytes([i]))
        self.assertEqual(index_digest(build_index(self.root)), index_digest(build_index(self.root)))

    def test_rejects_bad_root_and_patterns(self) -> None:
        self.write("file", b"x")
        for root in (self.root / "missing", self.root / "file", 5):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        for ignore in ("*.pyc", [""], ["  "], [None], ["/abs"], ["a\x00"], None):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=ignore)


class TestParseRecords(unittest.TestCase):
    def test_sorts_and_validates(self) -> None:
        records = [
            {"path": "z", "sha256": SHA_B, "size": 2, "mode": 0o600},
            {"path": "a", "sha256": SHA_A, "size": 0, "mode": 0o644},
        ]
        self.assertEqual(parse_records(records), (entry("a", size=0), entry("z", SHA_B, 2, 0o600)))

    def test_empty(self) -> None:
        self.assertEqual(parse_records([]), ())
        self.assertEqual(parse_records(iter(())), ())

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "sha256": SHA_A, "size": 0, "mode": 0o644}
        cases = [
            "abc",
            {"path": "a"},
            None,
            [["a", SHA_A, 0, 0o644]],
            [{k: v for k, v in good.items() if k != "mode"}],
            [{**good, "extra": 1}],
            [{**good, "size": "0"}],
            [{**good, "path": "../a"}],
            [good, dict(good)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                parse_records(records)

    def test_error_names_record_position(self) -> None:
        good = {"path": "a", "sha256": SHA_A, "size": 0, "mode": 0o644}
        with self.assertRaisesRegex(DigestIndexError, r"^record 1: "):
            parse_records([good, {**good, "path": "b", "mode": 0o20000}])


class TestCanonical(unittest.TestCase):
    def test_canonical_text_format_and_order(self) -> None:
        text = canonical_text([entry("b", SHA_B, 12, 0o755), entry("a", mode=0o4755)])
        self.assertEqual(text, f"{SHA_A} 4755 1 a\n{SHA_B} 0755 12 b\n")

    def test_empty_index(self) -> None:
        self.assertEqual(canonical_text(()), "")
        self.assertEqual(index_digest(()), sha(b""))

    def test_digest_independent_of_input_order(self) -> None:
        entries = [entry("a"), entry("b", SHA_B), entry("c", SHA_C)]
        self.assertEqual(index_digest(entries), index_digest(reversed(entries)))
        self.assertNotEqual(index_digest(entries), index_digest(entries[:2]))

    def test_rejects_bad_index(self) -> None:
        for index in ("abc", None, [("a", SHA_A, 1, 0o644)], [entry("a"), entry("a", SHA_B)]):
            with self.subTest(index=index), self.assertRaises(DigestIndexError):
                canonical_text(index)


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = (entry("a"), entry("b", SHA_B))
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertEqual(diff_indexes((), ()), IndexDiff((), (), (), (), ()))

    def test_added_removed_modified(self) -> None:
        old = [entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A)]
        new = [entry("keep"), entry("edit", SHA_C), entry("new", "d" * 64)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, (Modification("edit", SHA_A, SHA_C),))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_mode_check_toggle(self) -> None:
        old, new = [entry("run.sh", mode=0o644)], [entry("run.sh", mode=0o755)]
        self.assertEqual(diff_indexes(old, new).mode_changed, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_empty)

    def test_rename_pairing(self) -> None:
        old = [entry("old/a.txt", SHA_A), entry("x", SHA_B)]
        new = [entry("new/a.txt", SHA_A, mode=0o600), entry("y", SHA_C)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old/a.txt", "new/a.txt", SHA_A),))
        self.assertEqual(diff.mode_changed, (ModeChange("new/a.txt", 0o644, 0o600),))
        self.assertEqual((diff.added, diff.removed), (("y",), ("x",)))
        self.assertEqual(diff_indexes(old, new, check_mode=False).mode_changed, ())

    def test_duplicate_digests_pair_in_sorted_order(self) -> None:
        old = [entry("o2"), entry("o1"), entry("o3")]
        new = [entry("n2"), entry("n1")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("o1", "n1", SHA_A), Rename("o2", "n2", SHA_A)))
        self.assertEqual((diff.added, diff.removed), ((), ("o3",)))
        self.assertEqual(diff, diff_indexes(reversed(old), reversed(new)))

    def test_ignore_applies_to_both_sides(self) -> None:
        old = [entry("a.log"), entry("src/x.py")]
        new = [entry("b.log", SHA_B), entry("src/x.py", SHA_B)]
        diff = diff_indexes(old, new, ignore=["*.log"])
        self.assertEqual((diff.added, diff.removed), ((), ()))
        self.assertEqual(diff.modified, (Modification("src/x.py", SHA_A, SHA_B),))

    def test_rejects_invalid_arguments(self) -> None:
        good = [entry("a")]
        cases = [
            ((None, good), {}),
            ((good, [entry("a"), entry("a")]), {}),
            ((good, good), {"check_mode": 1}),
            ((good, good), {"ignore": "*.log"}),
        ]
        for args, kwargs in cases:
            with self.subTest(args=args, kwargs=kwargs), self.assertRaises(DigestIndexError):
                diff_indexes(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
