import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_160 import (
    DEFAULT_ALLOWED_MODES,
    Change,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    build_index,
    check_modes,
    diff_indexes,
    is_ignored,
    scan_directory,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def record(path: str, data: bytes = b"x", mode: int = 0o644) -> dict[str, object]:
    return {"path": path, "sha256": sha(data), "size": len(data), "mode": mode}


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> FileEntry:
    return FileEntry(path, sha(data), len(data), mode)


def index(*entries: FileEntry) -> DigestIndex:
    return DigestIndex(entries)


class TestFileEntry(unittest.TestCase):
    def test_canonical_line(self) -> None:
        self.assertEqual(entry("a/b.txt", b"", 0o755).canonical_line(), f"{sha(b'')} 0755 0 a/b.txt")

    def test_boundary_values_accepted(self) -> None:
        FileEntry("a", "0" * 64, 0, 0)
        FileEntry("a", "f" * 64, 2**40, 0o7777)

    def test_rejects_malformed_fields(self) -> None:
        good = {"path": "a", "sha256": "0" * 64, "size": 1, "mode": 0o644}
        bad = [
            {"path": ""},
            {"path": None},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": "a\\b"},
            {"path": "a\nb"},
            {"sha256": "0" * 63},
            {"sha256": "A" * 64},
            {"sha256": 0},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o10000},
            {"mode": "644"},
            {"mode": False},
        ]
        for override in bad:
            with self.subTest(override=override), self.assertRaises(DigestIndexError):
                FileEntry(**{**good, **override})


class TestDigestIndex(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.entries, ())
        self.assertEqual(empty.canonical_text(), "")
        self.assertEqual(empty.digest(), sha(b""))

    def test_entries_sorted_and_digest_order_independent(self) -> None:
        first = index(entry("b"), entry("a"), entry("a/c"))
        second = index(entry("a/c"), entry("b"), entry("a"))
        self.assertEqual(first.paths(), ("a", "a/c", "b"))
        self.assertEqual(first, second)
        self.assertEqual(first.digest(), second.digest())
        self.assertEqual(first.canonical_text().count("\n"), 3)

    def test_digest_changes_with_mode(self) -> None:
        self.assertNotEqual(index(entry("a")).digest(), index(entry("a", mode=0o755)).digest())

    def test_rejects_duplicates_and_foreign_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", b"y"))
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_happy_path(self) -> None:
        built = build_index([record("src/b.py", b"b"), record("README", b"r", 0o755)])
        self.assertEqual(built, index(entry("README", b"r", 0o755), entry("src/b.py", b"b")))

    def test_empty_records(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())
        self.assertEqual(build_index(iter(())), DigestIndex())

    def test_ignore_globs(self) -> None:
        records = [record("build/out.o"), record("src/a.pyc"), record("src/a.py"), record("docs/build/x")]
        built = build_index(records, ignore=["build", "*.pyc"])
        self.assertEqual(built.paths(), ("docs/build/x", "src/a.py"))

    def test_rejects_malformed_records(self) -> None:
        bad = [
            ["not a mapping"],
            [{"path": "a", "sha256": "0" * 64, "size": 1}],
            [{**record("a"), "extra": 1}],
            [record("a", mode=0o20000)],
            [record("a"), record("a", b"y")],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_error_names_record_position(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, r"^record 1: "):
            build_index([record("a"), record("/b")])

    def test_rejects_bad_container_and_globs(self) -> None:
        for records in ("a", b"a", record("a"), None):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)  # type: ignore[arg-type]
        for ignore in ("*.pyc", [""], [" "], [None], None):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index([], ignore=ignore)  # type: ignore[arg-type]


class TestIsIgnored(unittest.TestCase):
    def test_matches_path_and_parents(self) -> None:
        self.assertTrue(is_ignored("node_modules/x/y.js", ["node_modules"]))
        self.assertTrue(is_ignored("a/b.log", ["*.log"]))
        self.assertTrue(is_ignored("a/b/c", ["a/b"]))
        self.assertFalse(is_ignored("a/b.LOG", ["*.log"]))
        self.assertFalse(is_ignored("a/b.txt", []))

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", ["*"])


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        same = index(entry("a"), entry("b", b"y"))
        self.assertEqual(diff_indexes(same, same), [])
        self.assertEqual(diff_indexes(DigestIndex(), DigestIndex()), [])

    def test_added_removed_modified_mode(self) -> None:
        before = index(entry("gone", b"g"), entry("edit", b"1"), entry("perm", b"p"))
        after = index(entry("new", b"n"), entry("edit", b"2", 0o755), entry("perm", b"p", 0o755))
        self.assertEqual(
            diff_indexes(before, after),
            [
                Change("modified", "edit", entry("edit", b"1"), entry("edit", b"2", 0o755)),
                Change("removed", "gone", entry("gone", b"g"), None),
                Change("added", "new", None, entry("new", b"n")),
                Change("mode", "perm", entry("perm", b"p"), entry("perm", b"p", 0o755)),
            ],
        )

    def test_rename_pairing(self) -> None:
        before = index(entry("old/a", b"same"), entry("old/b", b"same"), entry("old/c", b"lone"))
        after = index(entry("new/x", b"same"), entry("new/y", b"same"), entry("new/z", b"same"))
        self.assertEqual(
            diff_indexes(before, after),
            [
                Change("renamed", "new/x", entry("old/a", b"same"), entry("new/x", b"same")),
                Change("renamed", "new/y", entry("old/b", b"same"), entry("new/y", b"same")),
                Change("added", "new/z", None, entry("new/z", b"same")),
                Change("removed", "old/c", entry("old/c", b"lone"), None),
            ],
        )

    def test_rename_keeps_mode_change_visible(self) -> None:
        changes = diff_indexes(index(entry("a")), index(entry("b", mode=0o755)))
        self.assertEqual(changes, [Change("renamed", "b", entry("a"), entry("b", mode=0o755))])

    def test_everything_added_from_empty(self) -> None:
        after = index(entry("b"), entry("a"))
        self.assertEqual([c.kind for c in diff_indexes(DigestIndex(), after)], ["added", "added"])
        self.assertEqual([c.kind for c in diff_indexes(after, DigestIndex())], ["removed", "removed"])

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())  # type: ignore[arg-type]


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes(self) -> None:
        idx = index(entry("ok"), entry("exe", mode=0o755), entry("ww", mode=0o666), entry("suid", mode=0o4755))
        self.assertEqual(check_modes(idx), [entry("suid", mode=0o4755), entry("ww", mode=0o666)])
        self.assertEqual(check_modes(idx, allowed=[0o644, 0o755, 0o666, 0o4755]), [])
        self.assertEqual(check_modes(DigestIndex()), [])
        self.assertEqual(DEFAULT_ALLOWED_MODES, frozenset({0o644, 0o755}))

    def test_rejects_bad_arguments(self) -> None:
        for allowed in ([], [0o10000], ["644"], [True]):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed=allowed)  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            check_modes("index")  # type: ignore[arg-type]


class TestScanDirectory(unittest.TestCase):
    def write(self, root: Path, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_scans_files_with_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write(root, "a.txt", b"hello")
            self.write(root, "bin/run.sh", b"#!/bin/sh\n", 0o755)
            self.write(root, ".git/HEAD", b"ref")
            self.write(root, "src/mod.pyc", b"\x00")
            os.symlink("a.txt", root / "link")
            scanned = scan_directory(root, ignore=[".git", "*.pyc"])
            self.assertEqual(
                scanned,
                index(entry("a.txt", b"hello"), entry("bin/run.sh", b"#!/bin/sh\n", 0o755)),
            )

    def test_matches_build_index_and_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(scan_directory(root), DigestIndex())
            self.write(root, "x/y", b"data")
            self.assertEqual(scan_directory(str(root)).digest(), build_index([record("x/y", b"data")]).digest())

    def test_rejects_missing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                scan_directory(Path(tmp) / "missing")


if __name__ == "__main__":
    unittest.main()
