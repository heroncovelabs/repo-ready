import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_170 import (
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

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def entry(path: str, sha256: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=sha256, size=size, mode=mode)


class IndexEntryTests(unittest.TestCase):
    def test_accepts_boundary_values(self) -> None:
        self.assertEqual(entry("a", size=0, mode=0).mode, 0)
        self.assertEqual(entry("dir/sub/file name.txt", mode=0o7777).mode, 0o7777)

    def test_rejects_invalid_paths(self) -> None:
        bad = ["", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\tb", "a\x7f"]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)
        with self.assertRaises(DigestIndexError):
            entry(None)  # type: ignore[arg-type]

    def test_rejects_invalid_digest(self) -> None:
        for sha in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", 123]:
            with self.subTest(sha=sha), self.assertRaises(DigestIndexError):
                entry("f", sha256=sha)  # type: ignore[arg-type]

    def test_rejects_invalid_size_and_mode(self) -> None:
        for size in [-1, True, 1.0, "1"]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                entry("f", size=size)  # type: ignore[arg-type]
        for mode in [-1, 0o10000, False, 0.0, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                entry("f", mode=mode)  # type: ignore[arg-type]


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
        self.assertEqual(build_index(self.root), ())

    def test_indexes_files_sorted_with_digest_size_mode(self) -> None:
        self.write("b.txt", b"beta")
        self.write("a/z.sh", b"#!/bin/sh\n", mode=0o755)
        self.write("a/empty", b"")
        index = build_index(str(self.root))
        self.assertEqual([e.path for e in index], ["a/empty", "a/z.sh", "b.txt"])
        self.assertEqual(index[0], IndexEntry("a/empty", hashlib.sha256(b"").hexdigest(), 0, 0o644))
        self.assertEqual(index[1].mode, 0o755)
        self.assertEqual(index[2].sha256, hashlib.sha256(b"beta").hexdigest())
        self.assertEqual(index[2].size, 4)

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"x")
        self.write("drop.pyc", b"x")
        self.write("build/out.bin", b"x")
        self.write("src/build/kept", b"x")
        self.write("src/cache.pyc", b"x")
        index = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual([e.path for e in index], ["keep.py", "src/build/kept"])

    def test_skips_symlinks(self) -> None:
        self.write("real", b"data")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([e.path for e in build_index(self.root)], ["real"])

    def test_rejects_missing_root_and_file_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")

    def test_rejects_invalid_ignore(self) -> None:
        for ignore in ["*.pyc", b"*.pyc", None, [""], ["ok", 3], ["a\nb"]]:
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=ignore)  # type: ignore[arg-type]


class RenderParseTests(unittest.TestCase):
    def test_round_trip_is_canonical_and_sorted(self) -> None:
        entries = [entry("z", SHA_B, 10, 0o755), entry("a b", SHA_A, 0, 0)]
        text = render_index(entries)
        self.assertEqual(text, f"{SHA_A} 0000 0 a b\n{SHA_B} 0755 10 z\n")
        self.assertEqual(parse_index(text), tuple(sorted(entries, key=lambda e: e.path)))

    def test_empty_index(self) -> None:
        self.assertEqual(render_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_render_rejects_duplicates_and_non_entries(self) -> None:
        with self.assertRaises(DigestIndexError):
            render_index([entry("a"), entry("a", SHA_B)])
        with self.assertRaises(DigestIndexError):
            render_index(["a"])  # type: ignore[list-item]

    def test_parse_rejects_malformed_text(self) -> None:
        line = f"{SHA_A} 0644 1 a\n"
        bad = [
            line[:-1],  # missing final newline
            line + "\n",  # trailing blank line
            "\n",
            line + "\n" + f"{SHA_B} 0644 1 b\n",  # empty line in the middle
            f"{SHA_A}  0644 1 a\n",
            f"{SHA_A} 644 1 a\n",
            f"{SHA_A} 0844 1 a\n",
            f"{SHA_A} 10000 1 a\n",
            f"{SHA_A} 0644 01 a\n",
            f"{SHA_A} 0644 -1 a\n",
            f"{SHA_A} 0644 1 \n",
            f"{SHA_A} 0644 1 /abs\n",
            f"{SHA_A} 0644 1 a/../b\n",
            f"{SHA_A} 0644 1 a\r\n",
            f"{'A' * 64} 0644 1 a\n",
            line + line,  # duplicate
            f"{SHA_A} 0644 1 b\n" + line,  # out of order
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)
        with self.assertRaises(DigestIndexError):
            parse_index(None)  # type: ignore[arg-type]


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty_indexes(self) -> None:
        self.assertTrue(diff_indexes([], []).is_empty)
        index = [entry("a"), entry("b", SHA_B)]
        self.assertEqual(diff_indexes(index, list(reversed(index))), IndexDiff((), (), (), (), ()))

    def test_added_removed_modified(self) -> None:
        old = [entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A)]
        new = [entry("keep"), entry("edit", SHA_C, 2), entry("new", SHA_B, 5)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("new",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_mode_changes_respect_check_mode(self) -> None:
        old = [entry("run.sh", mode=0o644)]
        new = [entry("run.sh", mode=0o755)]
        self.assertEqual(diff_indexes(old, new).mode_changes, (ModeChange("run.sh", 0o644, 0o755),))
        self.assertTrue(diff_indexes(old, new, check_mode=False).is_empty)

    def test_rename_pairing_is_deterministic(self) -> None:
        old = [entry("old2", SHA_A), entry("old1", SHA_A), entry("solo", SHA_B)]
        new = [entry("new1", SHA_A), entry("new2", SHA_A), entry("new3", SHA_A), entry("x", SHA_C)]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename("old1", "new1", SHA_A), Rename("old2", "new2", SHA_A)),
        )
        self.assertEqual(diff.added, ("new3", "x"))
        self.assertEqual(diff.removed, ("solo",))

    def test_rename_requires_matching_mode_only_when_checked(self) -> None:
        old = [entry("a", mode=0o644)]
        new = [entry("b", mode=0o755)]
        strict = diff_indexes(old, new)
        self.assertEqual((strict.added, strict.removed, strict.renamed), (("b",), ("a",), ()))
        loose = diff_indexes(old, new, check_mode=False)
        self.assertEqual(loose.renamed, (Rename("a", "b", SHA_A),))
        self.assertEqual((loose.added, loose.removed), ((), ()))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], [("a", SHA_A, 1, 0o644)])  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            diff_indexes([], [], check_mode=1)  # type: ignore[arg-type]

    def test_build_then_diff_detects_rename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"same")
            (root / "a.txt").chmod(0o644)
            before = build_index(root)
            (root / "a.txt").rename(root / "b.txt")
            after = build_index(root)
        diff = diff_indexes(before, after)
        self.assertEqual(diff.renamed, (Rename("a.txt", "b.txt", hashlib.sha256(b"same").hexdigest()),))
        self.assertEqual(parse_index(render_index(after)), after)


if __name__ == "__main__":
    unittest.main()
