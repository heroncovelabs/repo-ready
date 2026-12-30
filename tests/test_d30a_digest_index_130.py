import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_130 import (
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    ModeChange,
    build_index,
    check_modes,
    diff_indexes,
    is_ignored,
    parse_index,
)

D1 = "1" * 64
D2 = "2" * 64
D3 = "3" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = D1, mode: int = 0o644, size: int = 1) -> IndexEntry:
    return IndexEntry(path, digest, mode, size)


def index(*entries: IndexEntry) -> DigestIndex:
    return DigestIndex(entries)


class IndexEntryTests(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        item = IndexEntry("dir/a b.txt", D1, 0o755, 12)
        self.assertEqual(item.to_line(), f"{D1} 0755 12 dir/a b.txt")

    def test_boundary_values_accepted(self) -> None:
        self.assertEqual(entry("a", mode=0, size=0).to_line(), f"{D1} 0000 0 a")
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)

    def test_invalid_paths_rejected(self) -> None:
        for path in [
            "", "/abs", "a//b", "a/", "./a", "a/./b", "../a", "a/..",
            "a\\b", "a\nb", "a\n", "a\x00", "a\tb", "a\x7f",
        ]:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)
        with self.assertRaises(DigestIndexError):
            entry(b"a")  # type: ignore[arg-type]

    def test_invalid_digests_rejected(self) -> None:
        for digest in ["", "1" * 63, "1" * 65, "A" * 64, "g" * 64, D1 + "\n", 5]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                entry("a", digest=digest)  # type: ignore[arg-type]

    def test_invalid_mode_and_size_rejected(self) -> None:
        for mode in [-1, 0o7777 + 1, True, 1.0, "644"]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                entry("a", mode=mode)  # type: ignore[arg-type]
        for size in [-1, False, 1.5, "1"]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                entry("a", size=size)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_empty_index(self) -> None:
        empty = DigestIndex()
        self.assertEqual(empty.to_text(), "")
        self.assertEqual(empty.paths, ())
        self.assertEqual(empty.fingerprint(), sha(b""))

    def test_entries_sorted_and_text_canonical(self) -> None:
        built = index(entry("b", D2), entry("a/z", D1, 0o755, 3))
        self.assertEqual(built.paths, ("a/z", "b"))
        self.assertEqual(built.to_text(), f"{D1} 0755 3 a/z\n{D2} 0644 1 b\n")
        self.assertEqual(built.fingerprint(), sha(built.to_text().encode()))
        self.assertEqual(built, index(entry("a/z", D1, 0o755, 3), entry("b", D2)))

    def test_get(self) -> None:
        built = index(entry("a"))
        self.assertEqual(built.get("a"), entry("a"))
        self.assertIsNone(built.get("missing"))

    def test_duplicate_paths_rejected(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "duplicate"):
            index(entry("a", D1), entry("a", D2))

    def test_non_entry_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            DigestIndex(("a",))  # type: ignore[arg-type]


class ParseIndexTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        built = index(entry("a b/c", D1, 0o755, 0), entry("z", D2, 0o600, 99))
        self.assertEqual(parse_index(built.to_text()), built)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex())

    def test_malformed_records_rejected(self) -> None:
        good = f"{D1} 0644 1 a"
        for text in [
            good,  # missing trailing newline
            "\n",
            good + "\n\n",
            good + "\r\n",
            "\n" + good + "\n",
            f"{D1} 644 1 a\n",
            f"{D1} 08644 1 a\n",
            f"{D1} 0648 1 a\n",
            f"{D1} 0644 01 a\n",
            f"{D1} 0644 -1 a\n",
            f"{D1} 0644 1 \n",
            f"{D1}  0644 1 a\n",
            f"{'A' * 64} 0644 1 a\n",
            f"{D1} 0644 1 /a\n",
            f"{D1} 0644 1 a/../b\n",
            f"{D1} 0644 1 a\x00\n",
        ]:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_unsorted_or_duplicate_lines_rejected(self) -> None:
        a, b = f"{D1} 0644 1 a\n", f"{D2} 0644 1 b\n"
        for text in [b + a, a + a]:
            with self.subTest(text=text), self.assertRaisesRegex(DigestIndexError, "line 2"):
                parse_index(text)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]


class IgnoreTests(unittest.TestCase):
    def test_matches_path_or_parent(self) -> None:
        self.assertTrue(is_ignored("build/out/x.o", ["build"]))
        self.assertTrue(is_ignored("src/x.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/b/c", ["a/b"]))
        self.assertFalse(is_ignored("src/build.py", ["build"]))
        self.assertFalse(is_ignored("src/x.py", []))
        self.assertFalse(is_ignored("X.PYC", ["*.pyc"]))

    def test_invalid_globs_rejected(self) -> None:
        for ignore in ["*.pyc", [""], ["a\n"], [None]]:
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                is_ignored("a", ignore)  # type: ignore[arg-type]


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
        self.assertEqual(build_index(self.root), DigestIndex())

    def test_indexes_files_with_digest_mode_size(self) -> None:
        self.write("b.txt", b"hello")
        self.write("a/run.sh", b"", 0o755)
        built = build_index(str(self.root))
        self.assertEqual(
            built,
            index(
                IndexEntry("a/run.sh", sha(b""), 0o755, 0),
                IndexEntry("b.txt", sha(b"hello"), 0o644, 5),
            ),
        )

    def test_large_file_hashed_in_chunks(self) -> None:
        data = b"x" * (1 << 17) + b"tail"
        self.write("big.bin", data)
        self.assertEqual(build_index(self.root).get("big.bin").digest, sha(data))

    def test_ignore_globs_skip_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("build/out.txt", b"o")
        self.write("src/build/kept.txt", b"s")
        built = build_index(self.root, ignore=["*.pyc", "build"])
        self.assertEqual(built.paths, ("keep.py", "src/build/kept.txt"))

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected_unless_ignored(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to("target")
        with self.assertRaisesRegex(DigestIndexError, "link"):
            build_index(self.root)
        self.assertEqual(build_index(self.root, ignore=["link"]).paths, ("target",))

    def test_invalid_root_and_ignore_rejected(self) -> None:
        self.write("file", b"f")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore="*.pyc")


class CheckModesTests(unittest.TestCase):
    def test_default_allowed_modes(self) -> None:
        built = index(entry("a"), entry("b", mode=0o755), entry("c", mode=0o600))
        self.assertEqual(check_modes(built), (entry("c", mode=0o600),))
        self.assertEqual(check_modes(DigestIndex()), ())

    def test_custom_allowed_modes(self) -> None:
        built = index(entry("a"), entry("b", mode=0o755))
        self.assertEqual(check_modes(built, [0o644]), (entry("b", mode=0o755),))

    def test_invalid_allowed_rejected(self) -> None:
        for allowed in [[], [-1], [0o10000], [True], ["644"]]:
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                check_modes(DigestIndex(), allowed)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            check_modes([entry("a")])  # type: ignore[arg-type]


class DiffIndexesTests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        same = index(entry("a"))
        self.assertTrue(diff_indexes(same, same).is_empty)

    def test_added_removed_modified_mode_changed(self) -> None:
        old = index(entry("gone", D3), entry("mod", D1), entry("perm", D2))
        new = index(entry("mod", D2, mode=0o755), entry("new", D1), entry("perm", D2, 0o755))
        diff = diff_indexes(old, new)
        self.assertFalse(diff.is_empty)
        self.assertEqual(diff.added, (entry("new", D1),))
        self.assertEqual(diff.removed, (entry("gone", D3),))
        self.assertEqual([m.path for m in diff.modified], ["mod"])
        self.assertEqual(diff.modified[0].old.digest, D1)
        self.assertEqual(diff.modified[0].new.mode, 0o755)
        self.assertEqual(diff.mode_changed, (ModeChange("perm", 0o644, 0o755),))
        self.assertEqual(diff.renamed, ())

    def test_rename_pairing(self) -> None:
        old = index(entry("old.txt", D1))
        new = index(entry("new.txt", D1, mode=0o755))
        diff = diff_indexes(old, new)
        self.assertEqual((diff.added, diff.removed), ((), ()))
        self.assertEqual(len(diff.renamed), 1)
        rename = diff.renamed[0]
        self.assertEqual((rename.old.path, rename.new.path), ("old.txt", "new.txt"))
        self.assertTrue(rename.mode_changed)

    def test_rename_pairing_disabled(self) -> None:
        old, new = index(entry("old", D1)), index(entry("new", D1))
        diff = diff_indexes(old, new, pair_renames=False)
        self.assertEqual(diff.renamed, ())
        self.assertEqual(diff.added, (entry("new", D1),))
        self.assertEqual(diff.removed, (entry("old", D1),))

    def test_duplicate_digests_pair_deterministically(self) -> None:
        old = index(entry("o2", D1), entry("o1", D1), entry("o3", D1))
        new = index(entry("n2", D1), entry("n1", D1))
        diff = diff_indexes(old, new)
        pairs = [(r.old.path, r.new.path) for r in diff.renamed]
        self.assertEqual(pairs, [("o1", "n1"), ("o2", "n2")])
        self.assertEqual(diff.removed, (entry("o3", D1),))
        self.assertEqual(diff.added, ())
        self.assertEqual(diff_indexes(old, new), diff)

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), [])  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes("", DigestIndex())  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), DigestIndex(), pair_renames=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
