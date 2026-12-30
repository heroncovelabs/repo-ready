import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_150 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    filter_index,
    format_index,
    parse_index,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, data: bytes = b"", mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path, sha(data), mode, len(data))


class IndexEntryTest(unittest.TestCase):
    def test_valid_entry_boundaries(self) -> None:
        IndexEntry("a", EMPTY_SHA, 0, 0)
        IndexEntry("dir/sub/file name.txt", EMPTY_SHA, 0o7777, 10**12)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\nb",
                     "a\rb", "a\0b", None, 3):
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, EMPTY_SHA, 0o644, 0)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ("", EMPTY_SHA[:-1], EMPTY_SHA + "0", EMPTY_SHA.upper(),
                       "g" * 64, EMPTY_SHA + "\n", None):
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                IndexEntry("a", digest, 0o644, 0)  # type: ignore[arg-type]

    def test_rejects_bad_modes_and_sizes(self) -> None:
        for mode in (-1, 0o10000, True, 1.0, "644"):
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_SHA, mode, 0)  # type: ignore[arg-type]
        for size in (-1, False, 1.5, "0"):
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                IndexEntry("a", EMPTY_SHA, 0o644, size)  # type: ignore[arg-type]


class BuildIndexTest(unittest.TestCase):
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

    def test_indexes_sorted_with_digest_mode_size(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        self.assertEqual(
            build_index(self.root),
            (
                IndexEntry("a/empty", EMPTY_SHA, 0o644, 0),
                IndexEntry("a/z.sh", sha(b"#!/bin/sh\n"), 0o755, 10),
                IndexEntry("b.txt", sha(b"bee"), 0o644, 3),
            ),
        )

    def test_large_file_hashed_across_chunks(self) -> None:
        data = os.urandom(200_000)
        self.write("big.bin", data)
        (only,) = build_index(self.root)
        self.assertEqual((only.sha256, only.size), (sha(data), len(data)))

    def test_ignore_globs_match_files_and_directories(self) -> None:
        self.write("keep.py", b"x")
        self.write("drop.pyc", b"x")
        self.write("pkg/mod.pyc", b"x")
        self.write("build/out/bin", b"x")
        self.write("pkg/build.txt", b"x")
        paths = [e.path for e in build_index(self.root, ["*.pyc", "build"])]
        self.assertEqual(paths, ["keep.py", "pkg/build.txt"])

    def test_ignore_is_case_sensitive(self) -> None:
        self.write("README.md", b"x")
        self.assertEqual(len(build_index(self.root, ["readme.md"])), 1)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_not_indexed(self) -> None:
        self.write("real", b"data")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([e.path for e in build_index(self.root)], ["real"])

    def test_deterministic_across_runs(self) -> None:
        for name in ("c", "a", "b/d", "b/c"):
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))

    def test_rejects_missing_root_and_file_root(self) -> None:
        self.write("file", b"x")
        for root in (self.root / "missing", self.root / "file"):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)

    def test_rejects_non_path_roots(self) -> None:
        for root in ("", None, 3, b"."):
            with self.subTest(root=root), self.assertRaises(DigestIndexError):
                build_index(root)  # type: ignore[arg-type]

    def test_rejects_bad_globs(self) -> None:
        for ignore in ("*.pyc", [""], [None], ["a\nb"], [b"*.pyc"]):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore)  # type: ignore[arg-type]


class FilterIndexTest(unittest.TestCase):
    def test_filters_and_sorts(self) -> None:
        index = [entry("z.log"), entry("b/a.txt"), entry("a.txt")]
        result = filter_index(index, ["*.log"])
        self.assertEqual([e.path for e in result], ["a.txt", "b/a.txt"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(filter_index([], ["*"]), ())
        self.assertEqual(filter_index([entry("a")], []), (entry("a"),))


class FormatParseTest(unittest.TestCase):
    def test_empty_round_trip(self) -> None:
        self.assertEqual(format_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_canonical_format_is_sorted(self) -> None:
        text = format_index([entry("b", b"x", 0o755), entry("a dir/f ", b"")])
        self.assertEqual(
            text,
            f"{EMPTY_SHA} 0644 0 a dir/f \n{sha(b'x')} 0755 1 b\n",
        )

    def test_round_trip_and_sorting(self) -> None:
        index = (entry("a", b"1", 0), entry("b/c", b"22", 0o7777))
        self.assertEqual(parse_index(format_index(index)), index)
        reversed_text = "".join(reversed(format_index(index).splitlines(True)))
        self.assertEqual(parse_index(reversed_text), index)

    def test_rejects_malformed_records(self) -> None:
        good = f"{EMPTY_SHA} 0644 0 a"
        bad_texts = [
            good,  # missing final newline
            "\n",
            good + "\n\n",
            good + "\n" + good + "\n",  # duplicate path
            f"{EMPTY_SHA.upper()} 0644 0 a\n",
            f"{EMPTY_SHA[:-1]} 0644 0 a\n",
            f"{EMPTY_SHA} 644 0 a\n",
            f"{EMPTY_SHA} 00644 0 a\n",
            f"{EMPTY_SHA} 0800 0 a\n",
            f"{EMPTY_SHA} 0644 -1 a\n",
            f"{EMPTY_SHA} 0644 01 a\n",
            f"{EMPTY_SHA} 0644 0 \n",
            f"{EMPTY_SHA}  0644 0 a\n",
            f"{EMPTY_SHA} 0644 0 /a\n",
            f"{EMPTY_SHA} 0644 0 a/../b\n",
            f"{EMPTY_SHA} 0644 0 a\r\n",
            f"{EMPTY_SHA}\t0644 0 a\n",
        ]
        for text in bad_texts:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_trailing_space_path_is_distinct(self) -> None:
        good = f"{EMPTY_SHA} 0644 0 a"
        self.assertEqual(
            [e.path for e in parse_index(good + " \n" + good + "\n")], ["a", "a "]
        )

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA} 0644 0 a\nbroken\n"
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(text)

    def test_rejects_non_str_text(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_format_rejects_bad_entries(self) -> None:
        for entries in ("abc", [object()], [entry("a"), entry("a", b"x")]):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                format_index(entries)  # type: ignore[arg-type]


class DiffIndexesTest(unittest.TestCase):
    def test_empty_indexes_are_identical(self) -> None:
        diff = diff_indexes([], [])
        self.assertEqual(diff, IndexDiff((), (), (), (), ()))
        self.assertTrue(diff.identical)

    def test_identical_indexes(self) -> None:
        index = [entry("a", b"1"), entry("b", b"2")]
        self.assertTrue(diff_indexes(index, list(reversed(index))).identical)

    def test_added_removed_modified(self) -> None:
        old = [entry("keep", b"k"), entry("gone", b"g"), entry("edit", b"1")]
        new = [entry("keep", b"k"), entry("edit", b"2"), entry("fresh", b"f")]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, ("fresh",))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.modified, ("edit",))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.identical)

    def test_mode_changes(self) -> None:
        old = [entry("run", b"x", 0o644), entry("b", b"1", 0o600)]
        new = [entry("run", b"x", 0o755), entry("b", b"2", 0o644)]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.mode_changed,
            (ModeChange("b", 0o600, 0o644), ModeChange("run", 0o644, 0o755)),
        )
        self.assertEqual(diff.modified, ("b",))
        unchecked = diff_indexes(old, new, check_modes=False)
        self.assertEqual(unchecked.mode_changed, ())
        self.assertTrue(diff_indexes(old[:1], new[:1], check_modes=False).identical)

    def test_rename_pairing(self) -> None:
        old = [entry("old/name", b"same")]
        new = [entry("new/name", b"same", 0o755)]
        diff = diff_indexes(old, new)
        self.assertEqual(diff.renamed, (Rename("old/name", "new/name", sha(b"same")),))
        self.assertEqual((diff.added, diff.removed), ((), ()))

    def test_rename_pairing_is_deterministic_with_duplicates(self) -> None:
        old = [entry("r2", b"dup"), entry("r1", b"dup"), entry("r3", b"dup")]
        new = [entry("n2", b"dup"), entry("n1", b"dup")]
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (
                Rename("r1", "n1", sha(b"dup")),
                Rename("r2", "n2", sha(b"dup")),
            ),
        )
        self.assertEqual(diff.removed, ("r3",))
        self.assertEqual(diff, diff_indexes(list(reversed(old)), list(reversed(new))))

    def test_rename_requires_matching_size_and_digest(self) -> None:
        old = [IndexEntry("a", EMPTY_SHA, 0o644, 0)]
        new = [IndexEntry("b", EMPTY_SHA, 0o644, 1)]
        diff = diff_indexes(old, new)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_renames_can_be_disabled(self) -> None:
        diff = diff_indexes([entry("a", b"x")], [entry("b", b"x")], detect_renames=False)
        self.assertEqual((diff.added, diff.removed, diff.renamed), (("b",), ("a",), ()))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], ["a"])  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            diff_indexes("a", [])  # type: ignore[arg-type]

    def test_end_to_end_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_bytes(b"hello")
            before = parse_index(format_index(build_index(root)))
            (root / "a.txt").rename(root / "b.txt")
            diff = diff_indexes(before, build_index(root))
        self.assertEqual(diff.renamed, (Rename("a.txt", "b.txt", sha(b"hello")),))


if __name__ == "__main__":
    unittest.main()
