import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_220 import (
    Change,
    DigestIndex,
    DigestIndexError,
    FileEntry,
    build_index,
    check_modes,
    diff_indexes,
    digest_bytes,
    entry_from_bytes,
    is_ignored,
    parse_index,
    render_index,
    scan_directory,
    validate_globs,
)

EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HELLO_SHA = hashlib.sha256(b"hello").hexdigest()


def make_index(files: dict[str, bytes], modes: dict[str, int] | None = None) -> DigestIndex:
    modes = modes or {}
    return build_index(entry_from_bytes(path, data, modes.get(path, 0o644)) for path, data in files.items())


class TestFileEntry(unittest.TestCase):
    def test_entry_from_bytes(self) -> None:
        self.assertEqual(digest_bytes(b""), EMPTY_SHA)
        self.assertEqual(entry_from_bytes("a.txt", b"hello"), FileEntry("a.txt", HELLO_SHA, 5, 0o644))
        self.assertEqual(entry_from_bytes("e", b"", 0o755).size, 0)

    def test_mode_and_size_boundaries(self) -> None:
        self.assertEqual(FileEntry("a", EMPTY_SHA, 0, 0).mode, 0)
        self.assertEqual(FileEntry("a", EMPTY_SHA, 0, 0o777).mode, 0o777)

    def test_rejects_bad_fields(self) -> None:
        cases = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "a/ /b"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": "a\\b"},
            {"path": "a\nb"},
            {"path": "a\n"},
            {"path": "a\x85b"},
            {"path": 3},
            {"digest": EMPTY_SHA.upper()},
            {"digest": EMPTY_SHA[:-1]},
            {"digest": EMPTY_SHA + "0"},
            {"digest": EMPTY_SHA + "\n"},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"mode": -1},
            {"mode": 0o1000},
            {"mode": False},
            {"mode": "644"},
        ]
        for override in cases:
            fields = {"path": "a", "digest": EMPTY_SHA, "size": 0, "mode": 0o644, **override}
            with self.subTest(override=override), self.assertRaises(DigestIndexError):
                FileEntry(**fields)

    def test_digest_bytes_rejects_text(self) -> None:
        with self.assertRaises(DigestIndexError):
            digest_bytes("hello")


class TestIgnoreGlobs(unittest.TestCase):
    def test_segment_and_path_globs(self) -> None:
        self.assertTrue(is_ignored("pkg/__pycache__/m.pyc", ["__pycache__"]))
        self.assertTrue(is_ignored("pkg/m.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("docs/build/index.html", ["docs/build"]))
        self.assertFalse(is_ignored("src/docs/build/x", ["docs/build"]))
        self.assertFalse(is_ignored("pkg/m.py", ["*.pyc", "build"]))
        self.assertFalse(is_ignored("a", []))
        self.assertTrue(is_ignored("Makefile", ["Make*"]))
        self.assertFalse(is_ignored("makefile", ["Make*"]))

    def test_rejects_bad_globs(self) -> None:
        for ignore in ("*.pyc", [""], ["  "], ["/abs"], ["dir/"], ["a//b"], ["../x"], ["a/./b"], ["a/ /b"], ["a\nb"], ["*.pyc\n"], ["a\\b"], [3], 5):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                validate_globs(ignore)

    def test_validate_returns_tuple(self) -> None:
        self.assertEqual(validate_globs(["b", "a"]), ("b", "a"))
        self.assertEqual(validate_globs(()), ())


class TestBuildIndex(unittest.TestCase):
    def test_sorted_and_filtered(self) -> None:
        index = make_index({"z.txt": b"z", "a/b.txt": b"b", "a/b.pyc": b"c", "A.txt": b"A"})
        self.assertEqual(index.paths(), ("A.txt", "a/b.pyc", "a/b.txt", "z.txt"))
        filtered = build_index(index.entries, ignore=["*.pyc"])
        self.assertEqual(filtered.paths(), ("A.txt", "a/b.txt", "z.txt"))
        self.assertEqual(filtered.get("z.txt").size, 1)
        self.assertIsNone(filtered.get("a/b.pyc"))

    def test_empty(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())
        self.assertEqual(build_index([], ignore=["*"]).entries, ())

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            build_index([entry_from_bytes("a", b"1"), entry_from_bytes("a", b"2")])
        with self.assertRaises(DigestIndexError):
            build_index([("a", b"1")])

    def test_index_requires_sorted_tuple(self) -> None:
        a, b = entry_from_bytes("a", b""), entry_from_bytes("b", b"")
        with self.assertRaisesRegex(DigestIndexError, "sorted"):
            DigestIndex((b, a))
        with self.assertRaises(DigestIndexError):
            DigestIndex([a, b])
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))


class TestCanonicalText(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = make_index({"b c.txt": b"hello", "a": b""}, {"a": 0o755})
        text = render_index(index)
        self.assertEqual(text, f"{EMPTY_SHA} 755 0 a\n{HELLO_SHA} 644 5 b c.txt\n")
        self.assertEqual(parse_index(text), index)
        self.assertEqual(render_index(parse_index(text)), text)

    def test_empty(self) -> None:
        self.assertEqual(render_index(DigestIndex()), "")
        self.assertEqual(parse_index(""), DigestIndex())

    def test_mode_boundaries(self) -> None:
        self.assertEqual(parse_index(f"{EMPTY_SHA} 000 0 a\n").entries[0].mode, 0)
        self.assertEqual(parse_index(f"{EMPTY_SHA} 777 0 a\n").entries[0].mode, 0o777)

    def test_rejects_malformed_records(self) -> None:
        good = f"{EMPTY_SHA} 644 0 a"
        cases = [
            good,
            good + "\n\n",
            "\n",
            good + "\r\n",
            f"{EMPTY_SHA}  644 0 a\n",
            f"{EMPTY_SHA} 644 0  \n",
            f"{EMPTY_SHA} 644 0 \n",
            f"{EMPTY_SHA} 844 0 a\n",
            f"{EMPTY_SHA} 0644 0 a\n",
            f"{EMPTY_SHA} 64 0 a\n",
            f"{EMPTY_SHA} 644 -1 a\n",
            f"{EMPTY_SHA} 644 01 a\n",
            f"{EMPTY_SHA.upper()} 644 0 a\n",
            f"{EMPTY_SHA[:-1]} 644 0 a\n",
            f"{EMPTY_SHA} 644 0 /a\n",
            f"{EMPTY_SHA} 644 0 a/../b\n",
            f"{good}\n{good}\n",
            f"{EMPTY_SHA} 644 0 b\n{good}\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_error_names_line(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"{EMPTY_SHA} 644 0 a\nbogus\n")

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")
        with self.assertRaises(DigestIndexError):
            render_index([])


class TestCheckModes(unittest.TestCase):
    def test_reports_disallowed_modes(self) -> None:
        index = make_index({"a": b"", "b": b"", "c": b""}, {"a": 0o600, "b": 0o755, "c": 0o777})
        self.assertEqual([e.path for e in check_modes(index)], ["a", "c"])
        self.assertEqual([e.path for e in check_modes(index, allowed=[0o600, 0o777])], ["b"])
        self.assertEqual(check_modes(DigestIndex()), ())

    def test_rejects_bad_allowed(self) -> None:
        for allowed in ([], [0o1000], [-1], [True], ["644"], None, 0o644):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed=allowed)
        with self.assertRaises(DigestIndexError):
            check_modes("index")


class TestDiffIndexes(unittest.TestCase):
    def test_all_change_kinds(self) -> None:
        old = make_index(
            {"same": b"s", "edit": b"v1", "chmod": b"x", "gone": b"g", "old/name": b"moved"},
            {"chmod": 0o644},
        )
        new = make_index(
            {"same": b"s", "edit": b"v2", "chmod": b"x", "fresh": b"f", "new/name": b"moved"},
            {"chmod": 0o755},
        )
        changes = diff_indexes(old, new)
        self.assertEqual(
            [(c.kind, c.path, c.old_path) for c in changes],
            [
                ("mode", "chmod", None),
                ("modified", "edit", None),
                ("added", "fresh", None),
                ("removed", "gone", None),
                ("renamed", "new/name", "old/name"),
            ],
        )
        self.assertEqual(changes[0], Change("mode", "chmod", None, digest_bytes(b"x"), digest_bytes(b"x"), 0o644, 0o755))
        self.assertEqual(changes[2].old_digest, None)
        self.assertEqual(changes[3].new_mode, None)

    def test_identical_and_empty(self) -> None:
        index = make_index({"a": b"1"})
        self.assertEqual(diff_indexes(index, index), ())
        self.assertEqual(diff_indexes(DigestIndex(), DigestIndex()), ())
        self.assertEqual([c.kind for c in diff_indexes(DigestIndex(), index)], ["added"])
        self.assertEqual([c.kind for c in diff_indexes(index, DigestIndex())], ["removed"])

    def test_content_and_mode_change_is_modified(self) -> None:
        old = make_index({"a": b"1"}, {"a": 0o644})
        new = make_index({"a": b"2"}, {"a": 0o755})
        (change,) = diff_indexes(old, new)
        self.assertEqual((change.kind, change.old_mode, change.new_mode), ("modified", 0o644, 0o755))

    def test_rename_pairing_is_deterministic(self) -> None:
        old = make_index({"x1": b"dup", "x2": b"dup", "x3": b"dup"})
        new = make_index({"y2": b"dup", "y1": b"dup"})
        changes = diff_indexes(old, new)
        self.assertEqual(
            [(c.kind, c.path, c.old_path) for c in changes],
            [("removed", "x3", None), ("renamed", "y1", "x1"), ("renamed", "y2", "x2")],
        )
        self.assertEqual(changes, diff_indexes(old, new))

    def test_rename_keeps_mode_change(self) -> None:
        old = make_index({"a": b"c"}, {"a": 0o644})
        new = make_index({"b": b"c"}, {"b": 0o755})
        (change,) = diff_indexes(old, new)
        self.assertEqual((change.kind, change.old_mode, change.new_mode), ("renamed", 0o644, 0o755))

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes({}, DigestIndex())
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)


class TestScanDirectory(unittest.TestCase):
    def test_scans_regular_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "__pycache__").mkdir(parents=True)
            (root / "src" / "m.py").write_bytes(b"hello")
            (root / "src" / "__pycache__" / "m.pyc").write_bytes(b"x")
            (root / "run.sh").write_bytes(b"")
            os.chmod(root / "src" / "m.py", 0o644)
            os.chmod(root / "run.sh", 0o755)
            os.symlink("run.sh", root / "link")
            index = scan_directory(root, ignore=["__pycache__"])
            self.assertEqual(
                index,
                DigestIndex((FileEntry("run.sh", EMPTY_SHA, 0, 0o755), FileEntry("src/m.py", HELLO_SHA, 5, 0o644))),
            )
            self.assertEqual(scan_directory(str(root), ignore=["src"]).paths(), ("run.sh",))

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(scan_directory(tmp), DigestIndex())

    def test_rejects_missing_root_and_bad_globs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DigestIndexError):
                scan_directory(Path(tmp) / "missing")
            with self.assertRaises(DigestIndexError):
                scan_directory(tmp, ignore=[""])


if __name__ == "__main__":
    unittest.main()
