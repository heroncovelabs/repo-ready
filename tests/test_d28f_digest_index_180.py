import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_180 import (
    Change,
    DigestIndexError,
    FileEntry,
    build_index,
    canonical_json,
    diff_indexes,
    index_digest,
    scan_directory,
    sha256_bytes,
)

EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
A_SHA = sha256_bytes(b"a")
B_SHA = sha256_bytes(b"b")


def entry(path: str, sha: str = A_SHA, size: int = 1, mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha, size, mode)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_and_record(self) -> None:
        item = FileEntry("src/a.py", EMPTY_SHA, 0)
        self.assertEqual(item.mode, 0o644)
        self.assertEqual(item.to_record(), {"path": "src/a.py", "sha256": EMPTY_SHA, "size": 0, "mode": 0o644})

    def test_boundary_modes(self) -> None:
        self.assertEqual(entry("a", mode=0).mode, 0)
        self.assertEqual(entry("a", mode=0o777).mode, 0o777)

    def test_rejects_invalid_fields(self) -> None:
        cases = [
            {"path": ""},
            {"path": 3},
            {"path": "/abs"},
            {"path": "a\\b"},
            {"path": "a\x00b"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"sha": "A" * 64},
            {"sha": "a" * 63},
            {"sha": None},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o1000},
            {"mode": "644"},
            {"mode": False},
        ]
        for overrides in cases:
            kwargs = {"path": "a", "sha": A_SHA, "size": 1, "mode": 0o644, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(DigestIndexError):
                entry(**kwargs)


class TestSha256Bytes(unittest.TestCase):
    def test_known_digest(self) -> None:
        self.assertEqual(sha256_bytes(b""), EMPTY_SHA)
        self.assertEqual(sha256_bytes(bytearray(b"a")), A_SHA)

    def test_rejects_text(self) -> None:
        with self.assertRaises(DigestIndexError):
            sha256_bytes("a")  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_empty_records(self) -> None:
        self.assertEqual(build_index([]), ())

    def test_sorts_and_defaults_mode(self) -> None:
        index = build_index(
            [
                {"path": "z.txt", "sha256": A_SHA, "size": 1},
                {"path": "a/b.sh", "sha256": B_SHA, "size": 1, "mode": 0o755},
            ]
        )
        self.assertEqual(index, (entry("a/b.sh", B_SHA, mode=0o755), entry("z.txt")))

    def test_ignore_globs(self) -> None:
        records = [
            {"path": "build/out.o", "sha256": A_SHA, "size": 1},
            {"path": "src/x.pyc", "sha256": A_SHA, "size": 1},
            {"path": "src/x.py", "sha256": A_SHA, "size": 1},
            {"path": "README.MD", "sha256": A_SHA, "size": 1},
        ]
        index = build_index(records, ignore=["build/*", "*.pyc", "*.md"])
        self.assertEqual([item.path for item in index], ["README.MD", "src/x.py"])

    def test_ignored_duplicates_are_dropped_first(self) -> None:
        record = {"path": "tmp/x", "sha256": A_SHA, "size": 1}
        self.assertEqual(build_index([record, record], ignore=["tmp/*"]), ())

    def test_allowed_modes(self) -> None:
        records = [{"path": "run.sh", "sha256": A_SHA, "size": 1, "mode": 0o755}]
        self.assertEqual(len(build_index(records, allowed_modes={0o644, 0o755})), 1)
        with self.assertRaisesRegex(DigestIndexError, "0o755 is not allowed"):
            build_index(records, allowed_modes={0o644})
        self.assertEqual(build_index(records, allowed_modes=set(), ignore=["*.sh"]), ())

    def test_round_trips_canonical_json(self) -> None:
        index = build_index([{"path": "b", "sha256": B_SHA, "size": 1}, {"path": "a", "sha256": A_SHA, "size": 1}])
        self.assertEqual(build_index(json.loads(canonical_json(index))), index)

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "sha256": A_SHA, "size": 1}
        cases = [
            "a",
            {"path": "a"},
            [good, ["not", "a", "mapping"]],
            [{"path": "a", "sha256": A_SHA}],
            [{**good, "owner": "root"}],
            [good, dict(good)],
            [{**good, "size": "1"}],
            [{**good, "path": "../a"}],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)  # type: ignore[arg-type]

    def test_rejects_bad_options(self) -> None:
        records = [{"path": "a", "sha256": A_SHA, "size": 1}]
        cases = [
            {"ignore": "*.py"},
            {"ignore": [""]},
            {"ignore": [3]},
            {"allowed_modes": "644"},
            {"allowed_modes": {0o1000}},
            {"allowed_modes": {True}},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(DigestIndexError):
                build_index(records, **kwargs)


class TestCanonicalJson(unittest.TestCase):
    def test_empty_index(self) -> None:
        self.assertEqual(canonical_json(()), "[]")
        self.assertEqual(index_digest(()), sha256_bytes(b"[]"))

    def test_order_independent(self) -> None:
        first = [entry("b"), entry("a", B_SHA)]
        self.assertEqual(canonical_json(first), canonical_json(reversed(first)))
        self.assertEqual(
            canonical_json([entry("a")]),
            '[{"mode":420,"path":"a","sha256":"' + A_SHA + '","size":1}]',
        )
        self.assertEqual(index_digest(first), index_digest(list(reversed(first))))
        self.assertNotEqual(index_digest([entry("a")]), index_digest([entry("a", mode=0o755)]))

    def test_rejects_invalid_index(self) -> None:
        for index in ([entry("a"), entry("a")], [{"path": "a"}], "a", {"a": entry("a")}):
            with self.subTest(index=index), self.assertRaises(DigestIndexError):
                canonical_json(index)  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_empty_and_identical(self) -> None:
        self.assertEqual(diff_indexes([], []), ())
        index = [entry("a"), entry("b", B_SHA)]
        self.assertEqual(diff_indexes(index, list(reversed(index))), ())

    def test_added_removed_modified_mode(self) -> None:
        before = [entry("gone"), entry("edit"), entry("chmod"), entry("resize", size=1)]
        after = [
            entry("new", B_SHA),
            entry("edit", B_SHA, mode=0o755),
            entry("chmod", mode=0o755),
            entry("resize", size=2),
        ]
        self.assertEqual(
            diff_indexes(before, after),
            (
                Change("mode", "chmod", entry("chmod"), entry("chmod", mode=0o755)),
                Change("modified", "edit", entry("edit"), entry("edit", B_SHA, mode=0o755)),
                Change("removed", "gone", entry("gone"), None),
                Change("added", "new", None, entry("new", B_SHA)),
                Change("modified", "resize", entry("resize"), entry("resize", size=2)),
            ),
        )

    def test_rename_pairing(self) -> None:
        before = [entry("old.txt"), entry("other", B_SHA)]
        after = [entry("docs/new.txt", mode=0o600), entry("other", B_SHA)]
        self.assertEqual(
            diff_indexes(before, after),
            (Change("renamed", "docs/new.txt", entry("old.txt"), entry("docs/new.txt", mode=0o600)),),
        )

    def test_rename_requires_same_size(self) -> None:
        changes = diff_indexes([entry("a", size=1)], [entry("b", size=2)])
        self.assertEqual([(c.kind, c.path) for c in changes], [("removed", "a"), ("added", "b")])

    def test_ambiguous_renames_pair_in_sorted_order(self) -> None:
        before = [entry("y"), entry("x")]
        after = [entry("q"), entry("p"), entry("r")]
        changes = diff_indexes(before, after)
        self.assertEqual(
            [(c.kind, c.before.path if c.before else None, c.path) for c in changes],
            [("renamed", "x", "p"), ("renamed", "y", "q"), ("added", None, "r")],
        )
        self.assertEqual(changes, diff_indexes(list(reversed(before)), list(reversed(after))))

    def test_pairing_can_be_disabled(self) -> None:
        changes = diff_indexes([entry("a")], [entry("b")], pair_renames=False)
        self.assertEqual([(c.kind, c.path) for c in changes], [("removed", "a"), ("added", "b")])

    def test_rejects_invalid_indexes(self) -> None:
        for before, after in (([entry("a"), entry("a")], []), ([], ["a"]), ("a", [])):
            with self.subTest(before=before, after=after), self.assertRaises(DigestIndexError):
                diff_indexes(before, after)  # type: ignore[arg-type]


class TestScanDirectory(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(scan_directory(self.root), ())

    def test_scans_files_with_modes_and_ignores(self) -> None:
        self.write("b.txt", b"b")
        self.write("a/run.sh", b"a", 0o755)
        self.write("a/empty", b"")
        self.write("cache/x.bin", b"x")
        index = scan_directory(str(self.root), ignore=["cache/*"])
        self.assertEqual(
            index,
            (entry("a/empty", EMPTY_SHA, 0), entry("a/run.sh", mode=0o755), entry("b.txt", B_SHA)),
        )
        with self.assertRaises(DigestIndexError):
            scan_directory(self.root, allowed_modes={0o644})

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_skips_symlinks(self) -> None:
        self.write("real", b"a")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([item.path for item in scan_directory(self.root)], ["real"])

    def test_rejects_missing_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            scan_directory(self.root / "missing")


if __name__ == "__main__":
    unittest.main()
