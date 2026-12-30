import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_140 import (
    Change,
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    index_directory,
    is_ignored,
    parse_index,
    render_index,
)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def entry(path: str, content: bytes = b"x", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(content), mode)


EMPTY_DIFF = IndexDiff(added=(), removed=(), modified=(), mode_changed=(), renamed=())


class TestIndexEntry(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        for mode in (0, 0o644, 0o777):
            with self.subTest(mode=mode):
                self.assertEqual(IndexEntry("a", "0" * 64, mode).mode, mode)
        self.assertEqual(IndexEntry("x" * 4096, "f" * 64, 0).path, "x" * 4096)
        self.assertEqual(IndexEntry("dir/sub/file name.txt", "a" * 64, 0o755).path, "dir/sub/file name.txt")

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a/", "a//b", "./a", "a/./b", "../a", "a/..", "a\\b", "a\nb", "a\x00",
                     "a\x7f", "a\x85", "a\N{LINE SEPARATOR}b", "x" * 4097, None, 3, b"a"):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, "0" * 64, 0o644)

    def test_rejects_bad_digests(self) -> None:
        for digest in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, "0" * 64 + "\n", None, 0):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0o644)

    def test_rejects_bad_modes(self) -> None:
        for mode in (-1, 0o1000, 0o100644, True, False, 0.0, "644", None):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", "0" * 64, mode)


class TestIsIgnored(unittest.TestCase):
    def test_segment_and_path_patterns(self) -> None:
        cases = [
            ("a/b.pyc", ["*.pyc"], True),
            ("build/x/y.txt", ["build"], True),
            ("src/build", ["build"], True),
            ("rebuild/x", ["build"], False),
            ("docs/a.md", ["docs/*"], True),
            ("docs/deep/a.md", ["docs/*"], True),
            ("src/docs/a.md", ["docs/*"], False),
            ("A.PYC", ["*.pyc"], False),
            ("keep.py", [], False),
        ]
        for path, patterns, expected in cases:
            with self.subTest(path=path, patterns=patterns):
                self.assertIs(is_ignored(path, patterns), expected)

    def test_rejects_bad_patterns(self) -> None:
        for ignore in ("*.pyc", [""], ["a\nb"], [None], [3]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a", ignore)
        with self.assertRaises(DigestIndexError):
            is_ignored("/a", [])


class TestBuildIndex(unittest.TestCase):
    def test_hashes_and_sorts(self) -> None:
        index = build_index([("b.txt", b"two", 0o755), ("a.txt", b"one", 0o644), ("empty", b"", 0)])
        self.assertEqual(
            index,
            (
                IndexEntry("a.txt", sha(b"one"), 0o644),
                IndexEntry("b.txt", sha(b"two"), 0o755),
                IndexEntry("empty", sha(b""), 0),
            ),
        )

    def test_empty_input(self) -> None:
        self.assertEqual(build_index([]), ())
        self.assertEqual(build_index(iter(())), ())

    def test_is_deterministic(self) -> None:
        records = [("z", b"1", 0o644), ("a/b", b"2", 0o644), ("a", b"3", 0o600)]
        self.assertEqual(build_index(records), build_index(list(reversed(records))))

    def test_ignore_globs(self) -> None:
        records = [("src/a.py", b"a", 0o644), ("src/a.pyc", b"b", 0o644), ("node_modules/x/y.js", b"c", 0o644)]
        self.assertEqual([e.path for e in build_index(records, ignore=["*.pyc", "node_modules"])], ["src/a.py"])

    def test_rejects_malformed_records(self) -> None:
        cases = [
            [("a", b"x")],
            [("a", b"x", 0o644, "extra")],
            [["a", b"x", 0o644]],
            ["a"],
            [None],
            [("a", "text", 0o644)],
            [("a", bytearray(b"x"), 0o644)],
            [("a", b"x", 0o1000)],
            [("a", b"x", -1)],
            [("a", b"x", True)],
            [("/a", b"x", 0o644)],
            [("a", b"x", 0o644), ("a", b"y", 0o644)],
        ]
        for records in cases:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_ignored_records_are_still_validated(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index([("x.pyc", "not bytes", 0o644)], ignore=["*.pyc"])
        with self.assertRaises(DigestIndexError):
            build_index([("x.pyc", b"a", 0o644), ("x.pyc", b"b", 0o644)], ignore=["*.pyc"])


class TestIndexDirectory(unittest.TestCase):
    def test_indexes_regular_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg" / "build").mkdir(parents=True)
            (root / "pkg" / "mod.py").write_bytes(b"print(1)\n")
            (root / "pkg" / "mod.pyc").write_bytes(b"\x00")
            (root / "pkg" / "build" / "out.bin").write_bytes(b"out")
            (root / "run.sh").write_bytes(b"#!/bin/sh\n")
            os.chmod(root / "run.sh", 0o755)
            os.chmod(root / "pkg" / "mod.py", 0o644)
            os.symlink("run.sh", root / "link")

            index = index_directory(root, ignore=["*.pyc", "build"])
            self.assertEqual(
                index,
                (
                    IndexEntry("pkg/mod.py", sha(b"print(1)\n"), 0o644),
                    IndexEntry("run.sh", sha(b"#!/bin/sh\n"), 0o755),
                ),
            )
            self.assertEqual(index_directory(str(root), ignore=["*.pyc", "build"]), index)

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(index_directory(tmp), ())

    def test_rejects_missing_or_file_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / "f"
            file_path.write_bytes(b"")
            for root in (Path(tmp) / "missing", file_path):
                with self.subTest(root=root), self.assertRaises(DigestIndexError):
                    index_directory(root)


class TestRenderAndParse(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = (entry("b", b"2", 0o755), entry("a dir/x", b"1", 0))
        text = render_index(index)
        self.assertEqual(text, f"{sha(b'1')} 0000 a dir/x\n{sha(b'2')} 0755 b\n")
        self.assertEqual(parse_index(text), tuple(sorted(index)))

    def test_empty(self) -> None:
        self.assertEqual(render_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_render_rejects_bad_entries(self) -> None:
        for entries in ([("a", "0" * 64, 0o644)], [entry("a"), entry("a", b"y")]):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                render_index(entries)

    def test_parse_rejects_malformed_text(self) -> None:
        digest = "0" * 64
        cases = [
            f"{digest} 0644 a",
            f"{digest} 0644 a\n\n",
            f"\n{digest} 0644 a\n",
            f"{digest} 0644 a\r\n",
            f"{digest} 644 a\n",
            f"{digest} 0800 a\n",
            f"{digest} 1644 a\n",
            f"{digest} 00644 a\n",
            f"{digest}  0644 a\n",
            f"{digest} 0644 \n",
            f"{digest} 0644 /a\n",
            f"{digest} 0644 a/../b\n",
            f"{'A' * 64} 0644 a\n",
            f"{digest[:-1]} 0644 a\n",
            f"{digest} 0644 b\n{digest} 0644 a\n",
            f"{digest} 0644 a\n{digest} 0644 a\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)
        with self.assertRaises(DigestIndexError):
            parse_index(b"")


class TestDiffIndexes(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        index = (entry("a"), entry("b", b"y"))
        self.assertEqual(diff_indexes(index, index), EMPTY_DIFF)
        self.assertEqual(diff_indexes([], []), EMPTY_DIFF)
        self.assertTrue(diff_indexes([], []).is_empty)

    def test_all_change_kinds(self) -> None:
        old = [entry("keep"), entry("edit", b"v1"), entry("chmod", b"c"), entry("gone", b"g"), entry("old/name", b"r")]
        new = [entry("keep"), entry("edit", b"v2", 0o755), entry("chmod", b"c", 0o755), entry("new", b"n"),
               entry("new/name", b"r", 0o600)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (entry("new", b"n"),))
        self.assertEqual(diff.removed, (entry("gone", b"g"),))
        self.assertEqual(diff.modified, (Change(entry("edit", b"v1"), entry("edit", b"v2", 0o755)),))
        self.assertEqual(diff.mode_changed, (ModeChange("chmod", 0o644, 0o755),))
        self.assertEqual(diff.renamed, (Rename(entry("old/name", b"r"), entry("new/name", b"r", 0o600)),))
        self.assertFalse(diff.is_empty)

    def test_rename_pairing_is_deterministic(self) -> None:
        old = [entry("b1", b"same"), entry("a1", b"same"), entry("c1", b"same")]
        new = [entry("z2", b"same"), entry("y2", b"same")]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename(entry("a1", b"same"), entry("y2", b"same")), Rename(entry("b1", b"same"), entry("z2", b"same"))),
        )
        self.assertEqual(diff.removed, (entry("c1", b"same"),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff_indexes(reversed(old), reversed(new)), diff)

    def test_surplus_additions_stay_added(self) -> None:
        diff = diff_indexes([entry("a", b"d")], [entry("b", b"d"), entry("c", b"d")])
        self.assertEqual(diff.renamed, (Rename(entry("a", b"d"), entry("b", b"d")),))
        self.assertEqual(diff.added, (entry("c", b"d"),))

    def test_works_with_built_and_parsed_indexes(self) -> None:
        old = build_index([("a", b"1", 0o644), ("b", b"2", 0o644)])
        new = parse_index(render_index(build_index([("a", b"1", 0o644), ("c", b"2", 0o644)])))
        self.assertEqual(diff_indexes(old, new).renamed, (Rename(old[1], new[1]),))

    def test_rejects_bad_inputs(self) -> None:
        cases = [
            ([("a", "0" * 64, 0o644)], []),
            ([], ["a"]),
            ([entry("a"), entry("a", b"y")], []),
            ([], [entry("a"), entry("a")]),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new), self.assertRaises(DigestIndexError):
                diff_indexes(old, new)


if __name__ == "__main__":
    unittest.main()
