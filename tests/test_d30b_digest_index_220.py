import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_220 import (
    Change,
    DigestIndex,
    DigestIndexError,
    FileRecord,
    build_index,
    diff_indexes,
    is_ignored,
    mode_violations,
    parse_index,
    scan_directory,
)

A = "a" * 64
B = "b" * 64
C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def index(*records: tuple[str, str, int]) -> DigestIndex:
    return build_index(FileRecord(path, digest, mode) for path, digest, mode in records)


class TestFileRecord(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        self.assertEqual(FileRecord("x", A, 0).to_line(), f"{A} 000 x")
        self.assertEqual(FileRecord("d/e f.txt", A, 0o777).to_line(), f"{A} 777 d/e f.txt")

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\tb", "a\x7f", "a\udcff", 3, None):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                FileRecord(path, A, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64, A + "\n", " " + A[1:], None, 7):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                FileRecord("x", digest, 0o644)  # type: ignore[arg-type]

    def test_rejects_bad_modes(self) -> None:
        for mode in (-1, 0o1000, 0o4755, True, 6.44, "644", None):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                FileRecord("x", A, mode)  # type: ignore[arg-type]


class TestIsIgnored(unittest.TestCase):
    def test_segment_and_path_globs(self) -> None:
        self.assertTrue(is_ignored("pkg/__pycache__/m.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("deep/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/a.o", ["build/*"]))
        self.assertFalse(is_ignored("src/build/a.o", ["build/*"]))
        self.assertFalse(is_ignored("X.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a.py", []))

    def test_rejects_bad_globs(self) -> None:
        for ignore in ("*.pyc", [""], ["  "], ["/abs"], ["a\nb"], [3], None):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a.py", ignore)  # type: ignore[arg-type]


class TestBuildIndex(unittest.TestCase):
    def test_empty(self) -> None:
        empty = build_index([])
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.to_text(), "")
        self.assertEqual(empty.digest(), sha(b""))

    def test_sorts_hashes_content_and_ignores(self) -> None:
        built = build_index(
            [
                {"path": "z.txt", "mode": 0o644, "content": b"hello"},
                {"path": "a/b.py", "mode": 0o755, "sha256": A},
                {"path": "a/b.pyc", "mode": 0o644, "sha256": B},
            ],
            ignore=["*.pyc"],
        )
        self.assertEqual([entry.path for entry in built.entries], ["a/b.py", "z.txt"])
        self.assertEqual(built.get("z.txt"), FileRecord("z.txt", sha(b"hello"), 0o644))
        self.assertIsNone(built.get("a/b.pyc"))
        self.assertEqual(built.to_text(), f"{A} 755 a/b.py\n{sha(b'hello')} 644 z.txt\n")

    def test_order_independent(self) -> None:
        records = [FileRecord("b", A, 0o644), FileRecord("a", B, 0o644), FileRecord("c", C, 0o755)]
        self.assertEqual(build_index(records), build_index(reversed(records)))
        self.assertEqual(build_index(records).digest(), build_index(reversed(records)).digest())

    def test_rejects_malformed_records(self) -> None:
        bad = [
            [{"path": "a", "mode": 0o644}],
            [{"path": "a", "mode": 0o644, "sha256": A, "content": b"x"}],
            [{"path": "a", "sha256": A}],
            [{"mode": 0o644, "sha256": A}],
            [{"path": "a", "mode": 0o644, "sha256": A, "extra": 1}],
            [{"path": "a", "mode": 0o644, "content": "text"}],
            [{"path": "a", "mode": 0o644, "sha256": "nope"}],
            [{"path": "/a", "mode": 0o644, "sha256": A}],
            [("a", A, 0o644)],
            [FileRecord("a", A, 0o644), {"path": "a", "mode": 0o755, "sha256": B}],
            [{"path": "ignored.pyc", "mode": 0o644, "sha256": "bad"}],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records, ignore=["*.pyc"])

    def test_rejects_non_iterables(self) -> None:
        for records in ("abc", b"abc", {"path": "a"}, None, 5):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)  # type: ignore[arg-type]

    def test_index_invariants(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex((FileRecord("b", A, 0o644), FileRecord("a", A, 0o644)))
        with self.assertRaises(DigestIndexError):
            DigestIndex((FileRecord("a", A, 0o644), FileRecord("a", B, 0o644)))
        with self.assertRaises(DigestIndexError):
            DigestIndex([FileRecord("a", A, 0o644)])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class TestParseIndex(unittest.TestCase):
    def test_round_trip(self) -> None:
        built = index(("a b/c", A, 0o600), ("z", B, 0o755))
        self.assertEqual(parse_index(built.to_text()), built)
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_non_canonical_text(self) -> None:
        bad = [
            f"{A} 644 a",
            f"{A} 644 a\n\n",
            f"\n{A} 644 a\n",
            f"{A} 644 a\r\n",
            f"{A}  644 a\n",
            f"{A} 0644 a\n",
            f"{A} 64 a\n",
            f"{A} 648 a\n",
            f"{A} 644 \n",
            f"{A.upper()} 644 a\n",
            f"{A} 644 /a\n",
            f"{A} 644 a/../b\n",
            f"{B} 644 b\n{A} 644 a\n",
            f"{A} 644 a\n{B} 644 a\n",
            "\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]


class TestModeViolations(unittest.TestCase):
    def test_default_and_custom_allowed(self) -> None:
        built = index(("a", A, 0o644), ("b", B, 0o777), ("c", C, 0o600))
        self.assertEqual([entry.path for entry in mode_violations(built)], ["b", "c"])
        self.assertEqual(mode_violations(built, allowed=[0o644, 0o777, 0o600]), ())
        self.assertEqual(mode_violations(DigestIndex()), ())

    def test_rejects_bad_arguments(self) -> None:
        with self.assertRaises(DigestIndexError):
            mode_violations(DigestIndex(), allowed=[])
        with self.assertRaises(DigestIndexError):
            mode_violations(DigestIndex(), allowed=[0o1000])
        with self.assertRaises(DigestIndexError):
            mode_violations(DigestIndex(), allowed=None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            mode_violations(DigestIndex(), allowed="644")  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            mode_violations("index")  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        built = index(("a", A, 0o644))
        self.assertTrue(diff_indexes(built, built).is_empty)
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)

    def test_all_change_kinds(self) -> None:
        old = index(("keep", A, 0o644), ("edit", A, 0o644), ("chmod", B, 0o644), ("gone", C, 0o644), ("old", "d" * 64, 0o644))
        new = index(("keep", A, 0o644), ("edit", B, 0o755), ("chmod", B, 0o755), ("fresh", "e" * 64, 0o644), ("moved/new", "d" * 64, 0o755))
        diff = diff_indexes(old, new)
        self.assertEqual(
            [(change.kind, change.path, change.old_path) for change in diff.changes],
            [
                ("mode", "chmod", "chmod"),
                ("modified", "edit", "edit"),
                ("added", "fresh", None),
                ("removed", "gone", "gone"),
                ("renamed", "moved/new", "old"),
            ],
        )
        rename = diff.of_kind("renamed")[0]
        self.assertEqual((rename.old.mode, rename.new.mode), (0o644, 0o755))

    def test_rename_pairing_is_deterministic(self) -> None:
        old = index(("b", A, 0o644), ("a", A, 0o644), ("c", A, 0o644))
        new = index(("y", A, 0o644), ("x", A, 0o644))
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.changes,
            (
                Change("removed", "c", FileRecord("c", A, 0o644), None),
                Change("renamed", "x", FileRecord("a", A, 0o644), FileRecord("x", A, 0o644)),
                Change("renamed", "y", FileRecord("b", A, 0o644), FileRecord("y", A, 0o644)),
            ),
        )
        self.assertEqual(diff, diff_indexes(old, new))

    def test_rename_detection_can_be_disabled(self) -> None:
        diff = diff_indexes(index(("a", A, 0o644)), index(("b", A, 0o644)), detect_renames=False)
        self.assertEqual([change.kind for change in diff.changes], ["removed", "added"])

    def test_from_and_to_empty(self) -> None:
        built = index(("a", A, 0o644), ("b", B, 0o644))
        self.assertEqual([c.kind for c in diff_indexes(DigestIndex(), built).changes], ["added", "added"])
        self.assertEqual([c.kind for c in diff_indexes(built, DigestIndex()).changes], ["removed", "removed"])

    def test_rejects_non_indexes(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]


class TestScanDirectory(unittest.TestCase):
    def test_scans_files_with_modes_and_ignores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg" / "__pycache__").mkdir(parents=True)
            (root / "pkg" / "mod.py").write_bytes(b"print(1)\n")
            (root / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"\0")
            (root / "run.sh").write_bytes(b"#!/bin/sh\n")
            os.chmod(root / "pkg" / "mod.py", 0o644)
            os.chmod(root / "run.sh", 0o755)
            if hasattr(os, "symlink"):
                os.symlink(root / "run.sh", root / "link.sh")
            scanned = scan_directory(root, ignore=["__pycache__"])
            self.assertEqual(
                scanned.entries,
                (
                    FileRecord("pkg/mod.py", sha(b"print(1)\n"), 0o644),
                    FileRecord("run.sh", sha(b"#!/bin/sh\n"), 0o755),
                ),
            )
            self.assertEqual(scan_directory(root, ignore=["__pycache__"]).digest(), scanned.digest())

    def test_empty_and_missing_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(scan_directory(tmp), DigestIndex())
            with self.assertRaises(DigestIndexError):
                scan_directory(Path(tmp) / "missing")
            with self.assertRaises(DigestIndexError):
                scan_directory(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
