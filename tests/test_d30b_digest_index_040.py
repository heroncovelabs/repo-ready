import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30b_digest_index_040 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    RenamePair,
    build_index,
    diff_indexes,
    format_index,
    is_ignored,
    mode_violations,
    parse_index,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha(data), mode=mode, size=len(data))


EMPTY_SHA = sha(b"")


class TestIndexEntry(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        IndexEntry(path="a", sha256=EMPTY_SHA, mode=0, size=0)
        IndexEntry(path="dir/sub/file name.txt", sha256="f" * 64, mode=0o777, size=10**12)

    def test_rejects_malformed_fields(self) -> None:
        cases = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": "a\\b"},
            {"path": "a\nb"},
            {"path": "a\n"},
            {"path": "tab\there"},
            {"path": " lead"},
            {"path": "dir/trail "},
            {"path": 3},
            {"sha256": "A" * 64},
            {"sha256": "a" * 63},
            {"sha256": "a" * 65},
            {"sha256": "a" * 64 + "\n"},
            {"sha256": "g" * 64},
            {"sha256": None},
            {"mode": -1},
            {"mode": 0o1000},
            {"mode": True},
            {"mode": "644"},
            {"size": -1},
            {"size": 1.0},
            {"size": False},
        ]
        for overrides in cases:
            kwargs = {"path": "a", "sha256": EMPTY_SHA, "mode": 0o644, "size": 0}
            kwargs.update(overrides)
            with self.subTest(overrides=overrides), self.assertRaises(DigestIndexError):
                IndexEntry(**kwargs)


class TestIsIgnored(unittest.TestCase):
    def test_matches_path_and_parent_directories(self) -> None:
        self.assertTrue(is_ignored("build/out/a.o", ["build"]))
        self.assertTrue(is_ignored("src/a.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/node_modules/x.js", ["*/node_modules"]))
        self.assertFalse(is_ignored("src/a.py", ["*.pyc", "build"]))
        self.assertFalse(is_ignored("Build/a", ["build"]))
        self.assertFalse(is_ignored("a", []))

    def test_rejects_bad_patterns(self) -> None:
        for patterns in ("*.pyc", [""], ["  "], [" x"], ["/abs"], ["a\n"], [None], None):
            with self.subTest(patterns=patterns), self.assertRaises(DigestIndexError):
                is_ignored("a", patterns)

    def test_rejects_bad_path(self) -> None:
        with self.assertRaises(DigestIndexError):
            is_ignored("../a", ["*"])


class TestBuildIndex(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, relative: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)

    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_indexes_sorted_with_digest_mode_and_size(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        index = build_index(str(self.root))
        self.assertEqual(
            index,
            (
                IndexEntry("a/empty", EMPTY_SHA, 0o644, 0),
                IndexEntry("a/z.sh", sha(b"#!/bin/sh\n"), 0o755, 10),
                IndexEntry("b.txt", sha(b"bee"), 0o644, 3),
            ),
        )
        self.assertEqual(build_index(self.root), index)

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("build/out.bin", b"o")
        self.write("src/build/nested.txt", b"n")
        index = build_index(self.root, ignore=["*.pyc", "build", "src/build"])
        self.assertEqual([e.path for e in index], ["keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_rejects_symlinks_unless_ignored(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to(self.root / "target")
        with self.assertRaises(DigestIndexError):
            build_index(self.root)
        self.assertEqual([e.path for e in build_index(self.root, ignore=["link"])], ["target"])

    def test_rejects_bad_roots_and_patterns(self) -> None:
        self.write("file", b"f")
        for root in ("", None, True, 3, self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=[""])


class TestFormatAndParse(unittest.TestCase):
    def test_empty_round_trip(self) -> None:
        self.assertEqual(format_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_canonical_text_is_sorted(self) -> None:
        entries = [entry("b", b"2", 0o755), entry("a b", b"", 0)]
        text = format_index(entries)
        self.assertEqual(
            text,
            f"{EMPTY_SHA} 000 0 a b\n{sha(b'2')} 755 1 b\n",
        )
        self.assertEqual(parse_index(text), tuple(sorted(entries, key=lambda e: e.path)))

    def test_format_rejects_bad_entries(self) -> None:
        for entries in ("abc", None, [("a", EMPTY_SHA, 0o644, 0)], [entry("a"), entry("a", b"y")]):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                format_index(entries)

    def test_parse_rejects_malformed_records(self) -> None:
        good = f"{EMPTY_SHA} 644 0 a\n"
        cases = [
            None,
            b"",
            good.rstrip("\n"),
            good + "\n",
            "\n",
            good.upper(),
            good.replace(" 644 ", " 0644 "),
            good.replace(" 644 ", " 64 "),
            good.replace(" 644 ", " 648 "),
            good.replace(" 0 ", " 00 "),
            good.replace(" 0 ", " -1 "),
            good.replace(" 0 a", " 0  a"),
            good.replace(" 0 a", " 0 "),
            good.replace(" 0 a", " 0 /a"),
            good.replace(" 0 a", " 0 a/../b"),
            good.replace("\n", "\r\n"),
            good.replace(" ", "\t", 1),
            good + good,
            f"{EMPTY_SHA} 644 0 b\n{good}",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_parse_reports_line_number(self) -> None:
        text = f"{EMPTY_SHA} 644 0 a\nbroken\n"
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(text)


class TestModeViolations(unittest.TestCase):
    def test_defaults_allow_644_and_755(self) -> None:
        entries = [entry("z", mode=0o600), entry("a", mode=0o644), entry("m", mode=0o777), entry("x", mode=0o755)]
        self.assertEqual([e.path for e in mode_violations(entries)], ["m", "z"])
        self.assertEqual(mode_violations([]), ())

    def test_custom_allowed_modes(self) -> None:
        entries = [entry("a", mode=0), entry("b", mode=0o777)]
        self.assertEqual(mode_violations(entries, allowed=[0, 0o777]), ())
        self.assertEqual(mode_violations(entries, allowed={0o777}), (entries[0],))

    def test_rejects_bad_allowed(self) -> None:
        for allowed in ([], "644", [-1], [0o1000], [True], ["644"], [[0o644]], None):
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                mode_violations([entry("a")], allowed=allowed)


class TestDiffIndexes(unittest.TestCase):
    def test_empty_and_identical(self) -> None:
        self.assertTrue(diff_indexes([], []).identical)
        same = [entry("a"), entry("b", b"y")]
        self.assertTrue(diff_indexes(same, list(reversed(same))).identical)

    def test_reports_every_change_kind(self) -> None:
        old = [
            entry("same"),
            entry("edited", b"v1"),
            entry("chmod", b"c", 0o644),
            entry("gone", b"bye"),
            entry("old/name", b"moved", 0o644),
        ]
        new = [
            entry("same"),
            entry("edited", b"v2", 0o755),
            entry("chmod", b"c", 0o755),
            entry("fresh", b"hello"),
            entry("new/name", b"moved", 0o755),
        ]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff,
            IndexDiff(
                added=("fresh",),
                removed=("gone",),
                modified=("edited",),
                mode_changed=(ModeChange("chmod", 0o644, 0o755), ModeChange("edited", 0o644, 0o755)),
                renamed=(RenamePair("old/name", "new/name", 0o644, 0o755),),
            ),
        )
        self.assertFalse(diff.identical)

    def test_rename_pairing_is_deterministic(self) -> None:
        old = [entry("b1", b"dup"), entry("a1", b"dup"), entry("c1", b"dup")]
        new = [entry("y2", b"dup"), entry("x2", b"dup")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (RenamePair("a1", "x2", 0o644, 0o644), RenamePair("b1", "y2", 0o644, 0o644)))
        self.assertEqual(diff.removed, ("c1",))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff_indexes(list(reversed(old)), list(reversed(new))), diff)

    def test_empty_files_pair_as_renames(self) -> None:
        diff = diff_indexes([entry("a", b"")], [entry("b", b"")])
        self.assertEqual(diff.renamed, (RenamePair("a", "b", 0o644, 0o644),))

    def test_all_added_and_all_removed(self) -> None:
        files = [entry("a", b"1"), entry("b", b"2")]
        self.assertEqual(diff_indexes([], files).added, ("a", "b"))
        self.assertEqual(diff_indexes(files, []).removed, ("a", "b"))

    def test_rejects_bad_inputs(self) -> None:
        cases = [
            (None, []),
            ([], "ab"),
            ([{"path": "a"}], []),
            ([entry("a"), entry("a", b"other")], []),
            ([], [entry("b"), entry("b")]),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)


if __name__ == "__main__":
    unittest.main()
