import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_230 import (
    Change,
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    Rename,
    build_index,
    check_modes,
    diff_indexes,
    format_index,
    index_from_records,
    index_to_records,
    is_ignored,
    parse_index,
    validate_ignore_patterns,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()
SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def entry(path: str, sha256: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha256, size, mode)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex.from_entries(entries)


class IndexEntryTests(unittest.TestCase):
    def test_valid_entry_and_boundaries(self) -> None:
        self.assertEqual(entry("a/b c.txt", size=0, mode=0).size, 0)
        self.assertEqual(entry("x", mode=0o7777).mode, 0o7777)

    def test_rejects_malformed_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\x00", 5):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)  # type: ignore[arg-type]

    def test_rejects_malformed_digests(self) -> None:
        for sha in ("", "A" * 64, "a" * 63, "a" * 65, "g" * 64, SHA_A + "\n", None):
            with self.subTest(sha=sha), self.assertRaises(DigestIndexError):
                entry("x", sha256=sha)  # type: ignore[arg-type]

    def test_rejects_out_of_range_size_and_mode(self) -> None:
        for kwargs in (
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o10000},
            {"mode": False},
            {"mode": "644"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(DigestIndexError):
                entry("x", **kwargs)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_from_entries_sorts(self) -> None:
        idx = index(entry("b"), entry("a/z"), entry("a"))
        self.assertEqual(idx.paths(), ("a", "a/z", "b"))
        self.assertEqual(idx.get("a/z"), entry("a/z"))
        self.assertIsNone(idx.get("missing"))

    def test_rejects_duplicates_and_unsorted(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", sha256=SHA_B))
        with self.assertRaises(DigestIndexError):
            DigestIndex((entry("b"), entry("a")))
        with self.assertRaises(DigestIndexError):
            DigestIndex([entry("a")])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex.from_entries(["a"])  # type: ignore[list-item]


class IgnoreTests(unittest.TestCase):
    def test_segment_and_path_globs(self) -> None:
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/__pycache__/m.py", ["__pycache__"]))
        self.assertTrue(is_ignored("build/out/x", ["build/*"]))
        self.assertTrue(is_ignored("docs/_build/i.html", ["docs/_build"]))
        self.assertFalse(is_ignored("src/docs/_build/i.html", ["docs/_build"]))
        self.assertFalse(is_ignored("src/X.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("src/x.py", []))

    def test_rejects_malformed_patterns(self) -> None:
        for patterns in ("*.pyc", ["*.pyc", ""], ["/abs"], ["build/"], ["a\\b"], ["x\n"], [3]):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                validate_ignore_patterns(patterns)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            is_ignored("/abs", ["*"])


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))

    def test_indexes_files_with_digest_size_mode(self) -> None:
        self.write("b.txt", b"hello")
        self.write("a/run.sh", b"", 0o755)
        idx = build_index(str(self.root))
        self.assertEqual(
            idx.entries,
            (
                IndexEntry("a/run.sh", EMPTY_SHA, 0, 0o755),
                IndexEntry("b.txt", hashlib.sha256(b"hello").hexdigest(), 5, 0o644),
            ),
        )
        self.assertEqual(build_index(self.root), idx)

    def test_ignores_globs_and_symlinks(self) -> None:
        self.write("keep.py", b"x")
        self.write("drop.pyc", b"x")
        self.write("pkg/__pycache__/m.pyc", b"x")
        self.write("build/out.bin", b"x")
        os.symlink(self.root / "keep.py", self.root / "link.py")
        os.symlink(self.root / "pkg", self.root / "pkglink")
        idx = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual(idx.paths(), ("keep.py",))

    def test_ignored_name_is_not_validated(self) -> None:
        self.write("bad\\name.tmp", b"x")
        self.assertEqual(build_index(self.root, ignore=["*.tmp"]).paths(), ())
        with self.assertRaises(DigestIndexError):
            build_index(self.root)

    def test_rejects_bad_root_and_patterns(self) -> None:
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])


class RecordTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        records = [
            {"path": "z", "sha256": SHA_B, "size": 2, "mode": 0o600},
            {"path": "a", "sha256": SHA_A, "size": 0, "mode": 0o755},
        ]
        idx = index_from_records(records)
        self.assertEqual(idx.paths(), ("a", "z"))
        self.assertEqual(index_to_records(idx), sorted(records, key=lambda r: r["path"]))
        self.assertEqual(index_from_records([]), DigestIndex(()))

    def test_rejects_malformed_records(self) -> None:
        good = {"path": "a", "sha256": SHA_A, "size": 0, "mode": 0o644}
        cases = [
            "records",
            good,
            [["a"]],
            [{k: v for k, v in good.items() if k != "mode"}],
            [{**good, "extra": 1}],
            [{**good, "size": "0"}],
            [{**good, "path": "../a"}],
            [good, dict(good)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                index_from_records(records)  # type: ignore[arg-type]


class TextFormatTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        idx = index(entry("b c", SHA_B, 10, 0o755), entry("a", EMPTY_SHA, 0, 0o644))
        text = format_index(idx)
        self.assertEqual(
            text, f"{EMPTY_SHA} 0644 0 a\n{SHA_B} 0755 10 b c\n"
        )
        self.assertEqual(parse_index(text), idx)
        self.assertEqual(format_index(DigestIndex(())), "")
        self.assertEqual(parse_index(""), DigestIndex(()))

    def test_rejects_malformed_text(self) -> None:
        line = f"{SHA_A} 0644 1 a"
        cases = [
            line,
            line + "\n\n",
            "\n",
            line + "\r\n",
            f"{SHA_A}  0644 1 a\n",
            f"{SHA_A} 644 1 a\n",
            f"{SHA_A} 0844 1 a\n",
            f"{SHA_A} 10000 1 a\n",
            f"{SHA_A} 0644 01 a\n",
            f"{SHA_A} 0644 -1 a\n",
            f"{SHA_A} 0644 1 \n",
            f"{SHA_A} 0644 1 /a\n",
            f"{SHA_A.upper()} 0644 1 a\n",
            f"{SHA_A} 0644 1 b\n{SHA_A} 0644 1 a\n",
            f"{line}\n{line}\n",
            b"bytes",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)  # type: ignore[arg-type]


class CheckModesTests(unittest.TestCase):
    def test_reports_disallowed_modes(self) -> None:
        idx = index(entry("a", mode=0o644), entry("b", mode=0o777), entry("c", mode=0o755))
        self.assertEqual(check_modes(idx, [0o644, 0o755]), (entry("b", mode=0o777),))
        self.assertEqual(check_modes(DigestIndex(()), [0o644]), ())

    def test_rejects_invalid_allowed_modes(self) -> None:
        idx = index(entry("a"))
        for allowed in ([], [0o10000], [-1], [True], ["644"]):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(idx, allowed)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            check_modes("index", [0o644])  # type: ignore[arg-type]


class DiffTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        idx = index(entry("a"))
        self.assertTrue(diff_indexes(idx, idx).is_empty)
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).is_empty)

    def test_added_removed_modified_mode_changed(self) -> None:
        old = index(entry("gone", SHA_A), entry("edit", SHA_B), entry("chmod", SHA_C))
        new = index(
            entry("edit", "d" * 64, 1, 0o755),
            entry("chmod", SHA_C, mode=0o755),
            entry("new", "e" * 64),
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", "e" * 64),))
        self.assertEqual(diff.removed, (entry("gone", SHA_A),))
        self.assertEqual(
            diff.modified, (Change("edit", entry("edit", SHA_B), entry("edit", "d" * 64, 1, 0o755)),)
        )
        self.assertEqual(
            diff.mode_changed,
            (Change("chmod", entry("chmod", SHA_C), entry("chmod", SHA_C, mode=0o755)),),
        )
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_rename_pairing_is_deterministic(self) -> None:
        old = index(entry("old1", SHA_A), entry("old2", SHA_A), entry("old3", SHA_A), entry("x", SHA_B))
        new = index(entry("new2", SHA_A), entry("new1", SHA_A, mode=0o755), entry("y", SHA_C))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                Rename(entry("old1", SHA_A), entry("new1", SHA_A, mode=0o755)),
                Rename(entry("old2", SHA_A), entry("new2", SHA_A)),
            ),
        )
        self.assertEqual(diff.removed, (entry("old3", SHA_A), entry("x", SHA_B)))
        self.assertEqual(diff.added, (entry("y", SHA_C),))
        self.assertEqual(diff_indexes(old, new), diff)

    def test_rejects_non_index_inputs(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex(()))  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(()), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
