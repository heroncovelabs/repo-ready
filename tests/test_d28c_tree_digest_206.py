import hashlib
import os
import tempfile
import unittest
from collections.abc import Iterable
from pathlib import Path

from repo_ready.d28c_tree_digest_206 import (
    FileEntry,
    Manifest,
    ManifestDiff,
    TreeDigestError,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel_path: str, data: bytes) -> None:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class BuildManifestTests(TreeTestCase):
    def test_empty_directory_yields_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_records_sorted_entries_with_sizes_and_digests(self) -> None:
        self.write("b.txt", b"bravo")
        self.write("a/z.txt", b"zulu!")
        self.write("a/empty", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a/empty", 0, EMPTY_SHA),
                FileEntry("a/z.txt", 5, sha(b"zulu!")),
                FileEntry("b.txt", 5, sha(b"bravo")),
            ),
        )

    def test_empty_subdirectories_are_not_recorded(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_canonical_text_and_digest(self) -> None:
        self.write("x", b"1")
        manifest = build_manifest(self.root)
        expected_text = f"{sha(b'1')} 1 x\n"
        self.assertEqual(manifest.to_text(), expected_text)
        self.assertEqual(manifest.digest, sha(expected_text.encode()))

    def test_digest_is_independent_of_creation_order(self) -> None:
        for name in ("c", "a", "b"):
            self.write(name, name.encode())
        first = build_manifest(self.root)
        other = Path(self.root.parent) / "other"
        other.mkdir()
        for name in ("b", "c", "a"):
            (other / name).write_bytes(name.encode())
        self.assertEqual(build_manifest(other), first)
        self.assertEqual(build_manifest(other).digest, first.digest)

    def test_content_change_changes_digest(self) -> None:
        self.write("f", b"one")
        before = build_manifest(self.root).digest
        self.write("f", b"two")
        self.assertNotEqual(build_manifest(self.root).digest, before)

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 512 + b"tail"
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry, FileEntry("big.bin", len(data), sha(data)))

    def test_accepts_string_root(self) -> None:
        self.write("f", b"x")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_paths_with_spaces_and_unicode(self) -> None:
        self.write("dir one/café file.txt", b"x")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries[0].path, "dir one/café file.txt")
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)


class ExclusionTests(TreeTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write("keep.py", b"k")
        self.write("skip.pyc", b"s")
        self.write("pkg/mod.py", b"m")
        self.write("pkg/mod.pyc", b"c")
        self.write("build/out.txt", b"o")
        self.write(".git/HEAD", b"h")

    def paths(self, exclude: Iterable[str]) -> list[str]:
        return [entry.path for entry in build_manifest(self.root, exclude).entries]

    def test_no_patterns_includes_everything(self) -> None:
        self.assertEqual(
            self.paths([]),
            [
                ".git/HEAD",
                "build/out.txt",
                "keep.py",
                "pkg/mod.py",
                "pkg/mod.pyc",
                "skip.pyc",
            ],
        )

    def test_basename_pattern_matches_at_any_depth(self) -> None:
        self.assertEqual(
            self.paths(["*.pyc"]),
            [".git/HEAD", "build/out.txt", "keep.py", "pkg/mod.py"],
        )

    def test_directory_pattern_prunes_subtree(self) -> None:
        self.assertEqual(
            self.paths([".git", "build"]),
            ["keep.py", "pkg/mod.py", "pkg/mod.pyc", "skip.pyc"],
        )

    def test_relative_path_pattern(self) -> None:
        self.assertEqual(
            self.paths(["pkg/*.pyc"]),
            [".git/HEAD", "build/out.txt", "keep.py", "pkg/mod.py", "skip.pyc"],
        )

    def test_patterns_are_case_sensitive(self) -> None:
        self.assertIn("keep.py", self.paths(["KEEP.PY"]))

    def test_accepts_tuple_and_generator(self) -> None:
        expected = self.paths(["*.pyc"])
        self.assertEqual(self.paths(("*.pyc",)), expected)
        self.assertEqual(self.paths(p for p in ["*.pyc"]), expected)

    def test_string_exclude_is_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, "*.pyc")

    def test_empty_or_non_string_pattern_is_rejected(self) -> None:
        for bad in ([""], [None], [b"*.pyc"]):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_manifest(self.root, bad)  # type: ignore[arg-type]


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
class SymlinkTests(TreeTestCase):
    def test_file_symlink_is_rejected(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to("target")
        with self.assertRaisesRegex(TreeDigestError, "symlinks are not allowed: 'link'"):
            build_manifest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        (self.root / "real").mkdir()
        (self.root / "sub").mkdir()
        (self.root / "sub" / "loop").symlink_to("../real")
        with self.assertRaisesRegex(TreeDigestError, "sub/loop"):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        (self.root / "dangling").symlink_to("missing")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_excluded_symlink_is_skipped(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to("target")
        manifest = build_manifest(self.root, ["link"])
        self.assertEqual([e.path for e in manifest.entries], ["target"])

    def test_symlink_root_is_rejected(self) -> None:
        link = self.root.parent / "root-link"
        link.symlink_to(self.root)
        with self.assertRaisesRegex(TreeDigestError, "root must not be a symlink"):
            build_manifest(link)


class RootValidationTests(TreeTestCase):
    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")

    def test_file_root(self) -> None:
        self.write("f", b"x")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "f")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_special_file_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)


class FileEntryValidationTests(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        entry = FileEntry("a/b.txt", 0, EMPTY_SHA)
        self.assertEqual(entry.to_line(), f"{EMPTY_SHA} 0 a/b.txt")

    def test_invalid_paths(self) -> None:
        for bad in ("", "/abs", "a//b", "./a", "a/.", "a/../b", "..", "a/", "a\nb",
                    "a\rb", "a\0b", "a\\b", 7, None):
            with self.subTest(path=bad), self.assertRaises(TreeDigestError):
                FileEntry(bad, 0, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_sizes(self) -> None:
        for bad in (-1, True, 1.0, "1", None):
            with self.subTest(size=bad), self.assertRaises(TreeDigestError):
                FileEntry("f", bad, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_digests(self) -> None:
        for bad in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(sha256=bad), self.assertRaises(TreeDigestError):
                FileEntry("f", 0, bad)  # type: ignore[arg-type]

    def test_entry_is_frozen(self) -> None:
        entry = FileEntry("f", 0, EMPTY_SHA)
        with self.assertRaises(AttributeError):
            entry.size = 1  # type: ignore[misc]


class ManifestValidationTests(unittest.TestCase):
    def test_from_entries_sorts(self) -> None:
        b = FileEntry("b", 0, EMPTY_SHA)
        a = FileEntry("a", 0, EMPTY_SHA)
        self.assertEqual(Manifest.from_entries([b, a]).entries, (a, b))

    def test_unsorted_entries_rejected(self) -> None:
        b = FileEntry("b", 0, EMPTY_SHA)
        a = FileEntry("a", 0, EMPTY_SHA)
        with self.assertRaisesRegex(TreeDigestError, "sorted"):
            Manifest((b, a))

    def test_duplicate_paths_rejected(self) -> None:
        a = FileEntry("a", 0, EMPTY_SHA)
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            Manifest.from_entries([a, FileEntry("a", 1, sha(b"x"))])

    def test_non_tuple_and_non_entry_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest([FileEntry("a", 0, EMPTY_SHA)])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            Manifest(("a",))  # type: ignore[arg-type]


class ParseManifestTests(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest(()))

    def test_round_trip(self) -> None:
        manifest = Manifest.from_entries(
            [FileEntry("z z", 3, sha(b"abc")), FileEntry("a/b", 0, EMPTY_SHA)]
        )
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_malformed_records(self) -> None:
        line = f"{EMPTY_SHA} 0 a"
        cases = {
            "missing newline": line,
            "blank line": "\n",
            "too few fields": f"{EMPTY_SHA} 0\n",
            "double space": f"{EMPTY_SHA}  0 a\n",
            "leading zero size": f"{EMPTY_SHA} 01 a\n",
            "negative size": f"{EMPTY_SHA} -1 a\n",
            "signed size": f"{EMPTY_SHA} +1 a\n",
            "uppercase digest": f"{EMPTY_SHA.upper()} 0 a\n",
            "short digest": f"{EMPTY_SHA[:-1]} 0 a\n",
            "absolute path": f"{EMPTY_SHA} 0 /a\n",
            "carriage return": f"{line}\r\n",
            "unsorted": f"{EMPTY_SHA} 0 b\n{line}\n",
            "duplicate": f"{line}\n{line}\n",
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} x b\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]


class DiffManifestsTests(unittest.TestCase):
    def make(self, **files: bytes) -> Manifest:
        return Manifest.from_entries(
            FileEntry(path, len(data), sha(data)) for path, data in files.items()
        )

    def test_identical(self) -> None:
        a = self.make(x=b"1", y=b"2")
        diff = diff_manifests(a, self.make(y=b"2", x=b"1"))
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.identical)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).identical)

    def test_added_removed_changed_sorted(self) -> None:
        a = self.make(gone2=b"", gone1=b"", same=b"s", edit_b=b"1", edit_a=b"1")
        b = self.make(new2=b"", new1=b"", same=b"s", edit_b=b"2", edit_a=b"22")
        diff = diff_manifests(a, b)
        self.assertEqual(diff.added, ("new1", "new2"))
        self.assertEqual(diff.removed, ("gone1", "gone2"))
        self.assertEqual(diff.changed, ("edit_a", "edit_b"))
        self.assertFalse(diff.identical)

    def test_against_empty(self) -> None:
        a = self.make(x=b"1")
        self.assertEqual(diff_manifests(Manifest(()), a).added, ("x",))
        self.assertEqual(diff_manifests(a, Manifest(())).removed, ("x",))

    def test_non_manifest_rejected(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(Manifest(()), ())  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
