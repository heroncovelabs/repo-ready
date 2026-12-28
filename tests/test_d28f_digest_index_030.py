import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_030 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    parse_index,
    render_index,
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), mode, len(data))


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"", mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)


class TestIndexEntry(unittest.TestCase):
    def test_valid_entry_is_frozen(self) -> None:
        item = entry("a/b.txt", b"x")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            item.mode = 0o755  # type: ignore[misc]

    def test_boundary_values_accepted(self) -> None:
        IndexEntry("f", "0" * 64, 0, 0)
        IndexEntry("f", "f" * 64, 0o7777, 2**40)

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "./a", "a/..", "a/", "a\\b", "a\nb", 3):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, "0" * 64, 0o644, 0)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for digest in ("0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("f", digest, 0o644, 0)  # type: ignore[arg-type]

    def test_invalid_modes(self) -> None:
        for mode in (-1, 0o10000, True, 0.5, "644"):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("f", "0" * 64, mode, 0)  # type: ignore[arg-type]

    def test_invalid_sizes(self) -> None:
        for size in (-1, False, 1.0, "1"):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("f", "0" * 64, 0o644, size)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(DigestIndexError, ValueError))


class TestBuildIndex(TreeTestCase):
    def test_empty_directory(self) -> None:
        self.assertEqual(build_index(self.root), ())

    def test_hashes_sorted_files_with_modes(self) -> None:
        self.write("z.txt", b"zed", 0o644)
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"", 0o600)
        self.assertEqual(
            build_index(self.root),
            (
                entry("a/empty", b"", 0o600),
                entry("a/run.sh", b"#!/bin/sh\n", 0o755),
                entry("z.txt", b"zed", 0o644),
            ),
        )

    def test_accepts_string_root(self) -> None:
        self.write("f", b"1")
        self.assertEqual(build_index(str(self.root)), (entry("f", b"1"),))  # type: ignore[arg-type]

    def test_ignore_globs(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/__pycache__/m.pyc", b"c")
        self.write("pkg/deep/x.pyc", b"x")
        self.write("docs/a.md", b"a")
        self.write("docs/sub/b.md", b"b")
        index = build_index(
            self.root, ignore=["*.pyc", "__pycache__", "docs/*.md"]
        )
        self.assertEqual([e.path for e in index], ["keep.py"])

    def test_ignored_directory_is_pruned(self) -> None:
        self.write("build/out.bin", b"o")
        self.write("src/build.py", b"s")
        index = build_index(self.root, ignore=("build",))
        self.assertEqual([e.path for e in index], ["src/build.py"])

    def test_symlinks_are_skipped(self) -> None:
        self.write("real.txt", b"r")
        try:
            os.symlink(self.root / "real.txt", self.root / "link.txt")
            os.symlink(self.root, self.root / "loop")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.assertEqual([e.path for e in build_index(self.root)], ["real.txt"])

    def test_deterministic(self) -> None:
        for name in ("c", "b", "a/d"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_missing_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root(self) -> None:
        self.write("f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_invalid_ignore(self) -> None:
        for ignore in ("*.pyc", [""], [None]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=ignore)  # type: ignore[arg-type]


class TestRenderAndParse(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(render_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_render_is_canonical_and_sorted(self) -> None:
        b = entry("b", b"bb", 0o755)
        a = entry("a dir/a", b"", 0o600)
        self.assertEqual(
            render_index([b, a]),
            f"{sha(b'')} 0600 0 a dir/a\n{sha(b'bb')} 0755 2 b\n",
        )

    def test_round_trip(self) -> None:
        index = (entry("a", b"1"), entry("b/c", b"22", 0o7777))
        self.assertEqual(parse_index(render_index(index)), index)

    def test_parse_sorts_lines(self) -> None:
        text = f"{sha(b'b')} 0644 1 b\n{sha(b'a')} 0644 1 a"
        self.assertEqual([e.path for e in parse_index(text)], ["a", "b"])

    def test_render_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            render_index([entry("a"), entry("a", b"x")])
        with self.assertRaises(DigestIndexError):
            render_index([("a", "0" * 64, 0, 0)])  # type: ignore[list-item]

    def test_malformed_lines(self) -> None:
        digest = "0" * 64
        cases = {
            "too few fields": f"{digest} 0644 0",
            "bad digest": "abc 0644 0 f",
            "short mode": f"{digest} 644 0 f",
            "non-octal mode": f"{digest} 0648 0 f",
            "negative size": f"{digest} 0644 -1 f",
            "leading zero size": f"{digest} 0644 01 f",
            "bad path": f"{digest} 0644 0 /abs",
            "blank line": f"{digest} 0644 0 f\n\n",
            "duplicate": f"{digest} 0644 0 f\n{digest} 0644 0 f",
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_error_names_line_number(self) -> None:
        text = f"{'0' * 64} 0644 0 ok\n{'0' * 64} 0644 x bad\n"
        with self.assertRaisesRegex(DigestIndexError, r"^line 2: "):
            parse_index(text)

    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]


class TestDiffIndexes(unittest.TestCase):
    def test_empty_indexes_identical(self) -> None:
        diff = diff_indexes([], [])
        self.assertTrue(diff.identical)
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))

    def test_identical_indexes(self) -> None:
        index = [entry("a", b"1"), entry("b", b"2")]
        self.assertTrue(diff_indexes(index, list(reversed(index))).identical)

    def test_added_removed_modified(self) -> None:
        old = [entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"v1")]
        new = [entry("keep", b"k"), entry("edit", b"v2"), entry("fresh", b"f")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual((diff.mode_changes, diff.renames), ((), ()))
        self.assertFalse(diff.identical)

    def test_mode_changes(self) -> None:
        old = [entry("run", b"x", 0o644)]
        new = [entry("run", b"x", 0o755)]
        self.assertEqual(
            diff_indexes(old, new).mode_changes, (ModeChange("run", 0o644, 0o755),)
        )
        self.assertTrue(diff_indexes(old, new, check_modes=False).identical)

    def test_content_change_with_mode_change_is_modified_only(self) -> None:
        diff = diff_indexes([entry("f", b"1", 0o644)], [entry("f", b"2", 0o755)])
        self.assertEqual((diff.modified, diff.mode_changes), (("f",), ()))

    def test_rename_pairing(self) -> None:
        old = [entry("old/name", b"same"), entry("other", b"o")]
        new = [entry("new/name", b"same"), entry("other", b"o")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renames, (Rename("old/name", "new/name"),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_duplicate_content_pairs_in_sorted_order(self) -> None:
        old = [entry("b", b"dup"), entry("a", b"dup"), entry("c", b"dup")]
        new = [entry("y", b"dup"), entry("x", b"dup")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renames, (Rename("a", "x"), Rename("b", "y")))
        self.assertEqual((diff.added, diff.removed), ((), ("c",)))

    def test_empty_files_pair_as_renames(self) -> None:
        diff = diff_indexes([entry("a")], [entry("b")])
        self.assertEqual(diff.renames, (Rename("a", "b"),))

    def test_against_empty_index(self) -> None:
        index = [entry("b", b"2"), entry("a", b"1")]
        self.assertEqual(diff_indexes([], index).added, ("a", "b"))
        self.assertEqual(diff_indexes(index, []).removed, ("a", "b"))

    def test_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], [{"path": "a"}])  # type: ignore[list-item]

    def test_deterministic_and_frozen(self) -> None:
        old = [entry(n, n.encode()) for n in ("c", "b", "a")]
        new = [entry(n, n.encode() * 2) for n in ("a", "d")]
        first = diff_indexes(old, new)
        self.assertEqual(first, diff_indexes(list(reversed(old)), new))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            first.added = ()  # type: ignore[misc]


class TestEndToEnd(TreeTestCase):
    def test_build_render_parse_diff(self) -> None:
        self.write("a.txt", b"alpha")
        self.write("tool.sh", b"run", 0o644)
        before = parse_index(render_index(build_index(self.root)))
        (self.root / "a.txt").rename(self.root / "b.txt")
        (self.root / "tool.sh").chmod(0o755)
        diff = diff_indexes(before, build_index(self.root))
        self.assertEqual(diff.renames, (Rename("a.txt", "b.txt"),))
        self.assertEqual(diff.mode_changes, (ModeChange("tool.sh", 0o644, 0o755),))


if __name__ == "__main__":
    unittest.main()
