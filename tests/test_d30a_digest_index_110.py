import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d30a_digest_index_110 import (
    DigestIndexError,
    IndexDiff,
    IndexEntry,
    ModeChange,
    Rename,
    build_index,
    diff_indexes,
    is_ignored,
    make_index,
    mode_violations,
    normalize_ignore,
    parse_index,
    render_index,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(path: str, digest: str = SHA_A, size: int = 1, mode: int = 0o644) -> IndexEntry:
    return IndexEntry(path=path, sha256=digest, size=size, mode=mode)


class IndexEntryTest(unittest.TestCase):
    def test_valid_entry_and_boundaries(self) -> None:
        self.assertEqual(entry("a/b.txt", size=0, mode=0).mode, 0)
        self.assertEqual(entry("x", mode=0o7777).mode, 0o7777)
        self.assertEqual(entry("name with spaces").path, "name with spaces")

    def test_rejects_bad_paths(self) -> None:
        bad = [
            "", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b",
            "a\nb", "a\n", "tab\there", "nul\x00", 5, None,
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                entry(path)  # type: ignore[arg-type]

    def test_rejects_bad_digests(self) -> None:
        for digest in ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", 1]:
            with self.subTest(digest=digest), self.assertRaises(DigestIndexError):
                entry("f", digest=digest)  # type: ignore[arg-type]

    def test_rejects_bad_size_and_mode(self) -> None:
        for size in [-1, 1.0, True, "1", None]:
            with self.subTest(size=size), self.assertRaises(DigestIndexError):
                entry("f", size=size)  # type: ignore[arg-type]
        for mode in [-1, 0o10000, 0o644 + 0.0, False, "644", None]:
            with self.subTest(mode=mode), self.assertRaises(DigestIndexError):
                entry("f", mode=mode)  # type: ignore[arg-type]


class IgnoreTest(unittest.TestCase):
    def test_normalize_sorts_and_dedupes(self) -> None:
        self.assertEqual(normalize_ignore(["*.pyc", "build", "*.pyc"]), ("*.pyc", "build"))
        self.assertEqual(normalize_ignore([]), ())

    def test_normalize_rejects_malformed(self) -> None:
        for bad in [[""], ["/abs"], ["a//b"], ["dir/"], [" x"], ["x "], ["x\n"], [3]]:
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                normalize_ignore(bad)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            normalize_ignore("*.pyc")

    def test_basename_and_directory_matching(self) -> None:
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("build/out/x.txt", ["build"]))
        self.assertTrue(is_ignored("a/build/x.txt", ["build"]))
        self.assertFalse(is_ignored("builder/x.txt", ["build"]))
        self.assertFalse(is_ignored("x.txt", []))

    def test_path_glob_matches_full_path(self) -> None:
        self.assertTrue(is_ignored("docs/a.tmp", ["docs/*.tmp"]))
        self.assertFalse(is_ignored("src/docs/a.tmp", ["docs/*.tmp"]))
        self.assertTrue(is_ignored("docs/sub/file", ["docs/sub"]))

    def test_matching_is_case_sensitive(self) -> None:
        self.assertFalse(is_ignored("A.PYC", ["*.pyc"]))


class MakeIndexTest(unittest.TestCase):
    def test_sorts_by_path(self) -> None:
        result = make_index([entry("b"), entry("a/z"), entry("a")])
        self.assertEqual([e.path for e in result], ["a", "a/z", "b"])
        self.assertEqual(make_index([]), ())

    def test_rejects_duplicates_and_wrong_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            make_index([entry("a"), entry("a", digest=SHA_B)])
        with self.assertRaises(DigestIndexError):
            make_index(["a"])  # type: ignore[list-item]
        with self.assertRaises(DigestIndexError):
            make_index("a")  # type: ignore[arg-type]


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

    def test_indexes_files_sorted_with_digest_size_mode(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/run.sh", b"#!/bin/sh\n", 0o755)
        self.write("a/empty", b"")
        result = build_index(str(self.root))
        self.assertEqual(
            result,
            (
                IndexEntry("a/empty", sha(b""), 0, 0o644),
                IndexEntry("a/run.sh", sha(b"#!/bin/sh\n"), 10, 0o755),
                IndexEntry("b.txt", sha(b"bee"), 3, 0o644),
            ),
        )

    def test_ignore_globs_prune_files_and_directories(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("build/out.bin", b"o")
        self.write("docs/a.tmp", b"t")
        self.write("docs/a.md", b"m")
        result = build_index(self.root, ignore=["*.pyc", "build", "docs/*.tmp"])
        self.assertEqual([e.path for e in result], ["docs/a.md", "keep.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlinks_are_skipped(self) -> None:
        self.write("real", b"r")
        (self.root / "link").symlink_to(self.root / "real")
        (self.root / "dirlink").symlink_to(self.root, target_is_directory=True)
        self.assertEqual([e.path for e in build_index(self.root)], ["real"])

    def test_rejects_missing_root_or_file_root(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")
        self.write("file", b"x")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "file")

    def test_rejects_bad_ignore(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root, ignore=["/abs"])

    def test_deterministic(self) -> None:
        for name in ["z", "m", "a", "k/q"]:
            self.write(name, name.encode())
        self.assertEqual(build_index(self.root), build_index(self.root))


class RenderParseTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        entries = (entry("b", SHA_B, 0, 0o755), entry("a dir/f", SHA_A, 12, 0o600))
        text = render_index(entries)
        self.assertEqual(
            text,
            f"{SHA_A} 0600 12 a dir/f\n{SHA_B} 0755 0 b\n",
        )
        self.assertEqual(parse_index(text), make_index(entries))

    def test_empty(self) -> None:
        self.assertEqual(render_index([]), "")
        self.assertEqual(parse_index(""), ())

    def test_rejects_malformed_records(self) -> None:
        good = f"{SHA_A} 0644 1 a\n"
        bad = [
            f"{SHA_A} 0644 1 a",  # no trailing newline
            good + "\n",  # blank line
            good + good,  # duplicate
            f"{SHA_A} 0644 1 b\n{SHA_A} 0644 1 a\n",  # unsorted
            f"{SHA_A} 644 1 a\n",  # mode width
            f"{SHA_A} 0844 1 a\n",  # non-octal mode
            f"{SHA_A} 10644 1 a\n",  # mode too wide
            f"{SHA_A} 0644 01 a\n",  # leading zero size
            f"{SHA_A} 0644 -1 a\n",  # negative size
            f"{SHA_A}  0644 1 a\n",  # double space
            f"{SHA_A} 0644 1 \n",  # empty path
            f"{SHA_A} 0644 1 /a\n",  # absolute path
            f"{SHA_A} 0644 1 a/../b\n",  # parent segment
            f"{SHA_A} 0644 1 a\r\n",  # carriage return
            f"{'A' * 64} 0644 1 a\n",  # uppercase digest
            f"{SHA_A[:-1]} 0644 1 a\n",  # short digest
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)
        with self.assertRaises(DigestIndexError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_error_names_line(self) -> None:
        with self.assertRaisesRegex(DigestIndexError, "line 2"):
            parse_index(f"{SHA_A} 0644 1 a\nbroken\n")


class DiffIndexesTest(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_indexes([], []).identical)
        same = [entry("a"), entry("b", SHA_B)]
        self.assertTrue(diff_indexes(same, list(reversed(same))).identical)

    def test_added_removed_modified_mode(self) -> None:
        old = [entry("keep"), entry("gone", SHA_B), entry("edit", SHA_A), entry("x", mode=0o644)]
        new = [entry("keep"), entry("new", SHA_C), entry("edit", SHA_C), entry("x", mode=0o755)]
        result = diff_indexes(old, new)
        self.assertEqual(
            result,
            IndexDiff(
                added=("new",),
                removed=("gone",),
                modified=("edit",),
                mode_changed=(ModeChange("x", 0o644, 0o755),),
                renamed=(),
            ),
        )
        self.assertFalse(result.identical)

    def test_size_change_counts_as_modified(self) -> None:
        result = diff_indexes([entry("f", size=1)], [entry("f", size=2)])
        self.assertEqual(result.modified, ("f",))

    def test_rename_pairing(self) -> None:
        old = [entry("old.txt", SHA_B, mode=0o644)]
        new = [entry("new.txt", SHA_B, mode=0o755)]
        result = diff_indexes(old, new)
        self.assertEqual(result.renamed, (Rename("old.txt", "new.txt", SHA_B, 0o644, 0o755),))
        self.assertTrue(result.renamed[0].mode_changed)
        self.assertEqual((result.added, result.removed), ((), ()))

    def test_rename_pairing_is_deterministic_with_leftovers(self) -> None:
        old = [entry("o2", SHA_A), entry("o1", SHA_A), entry("o3", SHA_A)]
        new = [entry("n2", SHA_A), entry("n1", SHA_A)]
        result = diff_indexes(old, new)
        self.assertEqual(
            [(r.old_path, r.new_path) for r in result.renamed],
            [("o1", "n1"), ("o2", "n2")],
        )
        self.assertEqual(result.removed, ("o3",))
        self.assertEqual(result.added, ())
        self.assertFalse(result.renamed[0].mode_changed)

    def test_unmatched_digest_is_not_a_rename(self) -> None:
        result = diff_indexes([entry("a", SHA_A)], [entry("b", SHA_B)])
        self.assertEqual((result.added, result.removed, result.renamed), (("b",), ("a",), ()))

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([entry("a"), entry("a")], [])
        with self.assertRaises(DigestIndexError):
            diff_indexes([], [{"path": "a"}])  # type: ignore[list-item]


class ModeViolationsTest(unittest.TestCase):
    def test_reports_disallowed_modes_sorted(self) -> None:
        entries = [entry("z", mode=0o777), entry("a", mode=0o644), entry("m", mode=0o600)]
        result = mode_violations(entries, {0o644, 0o755})
        self.assertEqual([e.path for e in result], ["m", "z"])
        self.assertEqual(mode_violations([], [0o644]), ())

    def test_rejects_bad_allowed(self) -> None:
        for allowed in [[], [-1], [0o10000], [True], ["644"]]:
            with self.subTest(allowed=allowed), self.assertRaises(DigestIndexError):
                mode_violations([entry("a")], allowed)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
