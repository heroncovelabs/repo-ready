import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_056 import (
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


def write_tree(root: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class TestFileEntry(unittest.TestCase):
    def test_valid_entry_and_line(self) -> None:
        entry = FileEntry("a/b c.txt", 0, EMPTY_SHA)
        self.assertEqual(entry.to_line(), f"{EMPTY_SHA} 0 a/b c.txt")

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\x00", "\udcff", 3, None):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                FileEntry(path, 0, EMPTY_SHA)

    def test_rejects_bad_size(self) -> None:
        for size in (-1, True, 1.0, "1", None):
            with self.subTest(size=size), self.assertRaises(TreeDigestError):
                FileEntry("a", size, EMPTY_SHA)

    def test_rejects_bad_sha(self) -> None:
        for digest in ("", EMPTY_SHA.upper(), EMPTY_SHA[:-1], EMPTY_SHA + "0", "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                FileEntry("a", 0, digest)


class TestManifest(unittest.TestCase):
    def test_empty_manifest(self) -> None:
        manifest = Manifest()
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_entries_are_sorted(self) -> None:
        b = FileEntry("b", 1, sha(b"b"))
        a = FileEntry("a", 1, sha(b"a"))
        manifest = Manifest((b, a))
        self.assertEqual(manifest.entries, (a, b))
        self.assertEqual(manifest, Manifest([a, b]))
        self.assertEqual(manifest.digest, Manifest((a, b)).digest)

    def test_rejects_duplicates_and_bad_entries(self) -> None:
        entry = FileEntry("a", 0, EMPTY_SHA)
        for entries in ((entry, FileEntry("a", 1, sha(b"x"))), ("a",), "a", None, (None,)):
            with self.subTest(entries=entries), self.assertRaises(TreeDigestError):
                Manifest(entries)


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, Manifest())
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_hashes_nested_files_in_sorted_order(self) -> None:
        write_tree(self.root, {"z.txt": b"zz", "a/b/c.bin": b"\x00\x01", "a/empty": b"", "a b/x": b"x"})
        (self.root / "empty_dir").mkdir()
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a b/x", 1, sha(b"x")),
                FileEntry("a/b/c.bin", 2, sha(b"\x00\x01")),
                FileEntry("a/empty", 0, EMPTY_SHA),
                FileEntry("z.txt", 2, sha(b"zz")),
            ),
        )

    def test_large_file_spanning_chunks(self) -> None:
        data = os.urandom(200_000)
        write_tree(self.root, {"big": data})
        self.assertEqual(build_manifest(self.root).entries, (FileEntry("big", len(data), sha(data)),))

    def test_deterministic_and_ignores_mtime(self) -> None:
        write_tree(self.root, {"a": b"1", "d/b": b"2"})
        first = build_manifest(self.root)
        os.utime(self.root / "a", (0, 0))
        second = build_manifest(self.root)
        self.assertEqual(first, second)
        self.assertEqual(first.digest, second.digest)

    def test_digest_changes_with_content(self) -> None:
        write_tree(self.root, {"a": b"1"})
        before = build_manifest(self.root).digest
        write_tree(self.root, {"a": b"2"})
        self.assertNotEqual(before, build_manifest(self.root).digest)

    def test_exclusions(self) -> None:
        write_tree(
            self.root,
            {
                "keep.py": b"k",
                "drop.pyc": b"d",
                "pkg/__pycache__/m.pyc": b"c",
                "pkg/mod.py": b"m",
                "docs/a.tmp": b"t",
                "docs/sub/b.tmp": b"t",
                "other/docs/c.tmp": b"t",
            },
        )
        manifest = build_manifest(self.root, exclude=["*.pyc", "__pycache__", "docs/*.tmp"])
        self.assertEqual(
            [entry.path for entry in manifest.entries],
            ["keep.py", "other/docs/c.tmp", "pkg/mod.py"],
        )

    def test_exclusion_matching_everything(self) -> None:
        write_tree(self.root, {"a": b"1", "d/b": b"2"})
        self.assertEqual(build_manifest(self.root, exclude=("*",)), Manifest())

    def test_rejects_symlinks(self) -> None:
        write_tree(self.root, {"target": b"t"})
        (self.root / "sub").mkdir()
        try:
            os.symlink(self.root / "target", self.root / "sub" / "link")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        with self.assertRaisesRegex(TreeDigestError, "sub/link"):
            build_manifest(self.root)
        self.assertEqual(len(build_manifest(self.root, exclude=["link"]).entries), 1)

    def test_rejects_symlink_root(self) -> None:
        (self.root / "real").mkdir()
        try:
            os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root / "alias")

    def test_rejects_bad_root(self) -> None:
        write_tree(self.root, {"file": b"x"})
        for root in (self.root / "missing", self.root / "file", 5, None):
            with self.subTest(root=root), self.assertRaises(TreeDigestError):
                build_manifest(root)

    def test_rejects_bad_exclude(self) -> None:
        for exclude in ("*.pyc", None, [""], ["  "], [3], {"*.pyc"}):
            with self.subTest(exclude=exclude), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=exclude)


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        write_tree(self.root, {"a b/c": b"1", "d": b"", "e\x0cf": b"2"})
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest())

    def test_sorts_unsorted_input(self) -> None:
        text = f"{sha(b'b')} 1 b\n{sha(b'a')} 1 a\n"
        self.assertEqual([entry.path for entry in parse_manifest(text).entries], ["a", "b"])

    def test_rejects_malformed_records(self) -> None:
        cases = [
            f"{EMPTY_SHA} 0 a",
            "\n",
            f"{EMPTY_SHA} 0\n",
            f"{EMPTY_SHA}  0 a\n",
            f"{EMPTY_SHA} 01 a\n",
            f"{EMPTY_SHA} -1 a\n",
            f"{EMPTY_SHA} x a\n",
            f"{EMPTY_SHA.upper()} 0 a\n",
            f"{EMPTY_SHA} 0 /a\n",
            f"{EMPTY_SHA} 0 a\r\n",
            f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} 0 a\n",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(f"{EMPTY_SHA} 0 a\nbogus\n")

    def test_rejects_non_string(self) -> None:
        for text in (None, b"", ["x"]):
            with self.subTest(text=text), self.assertRaises(TreeDigestError):
                parse_manifest(text)


class TestDiffManifests(unittest.TestCase):
    def test_identical_and_empty(self) -> None:
        self.assertTrue(diff_manifests(Manifest(), Manifest()).is_empty)
        manifest = Manifest((FileEntry("a", 0, EMPTY_SHA),))
        self.assertEqual(diff_manifests(manifest, manifest), ManifestDiff((), (), ()))

    def test_added_removed_changed_sorted(self) -> None:
        old = Manifest(
            (
                FileEntry("same", 1, sha(b"s")),
                FileEntry("gone2", 0, EMPTY_SHA),
                FileEntry("gone1", 0, EMPTY_SHA),
                FileEntry("edit", 1, sha(b"a")),
                FileEntry("grow", 1, sha(b"g")),
            )
        )
        new = Manifest(
            (
                FileEntry("same", 1, sha(b"s")),
                FileEntry("new2", 0, EMPTY_SHA),
                FileEntry("new1", 0, EMPTY_SHA),
                FileEntry("edit", 1, sha(b"b")),
                FileEntry("grow", 2, sha(b"g")),
            )
        )
        diff = diff_manifests(old, new)
        self.assertEqual(diff, ManifestDiff(("new1", "new2"), ("gone1", "gone2"), ("edit", "grow")))
        self.assertFalse(diff.is_empty)

    def test_from_and_to_empty(self) -> None:
        manifest = Manifest((FileEntry("b", 0, EMPTY_SHA), FileEntry("a", 0, EMPTY_SHA)))
        self.assertEqual(diff_manifests(Manifest(), manifest).added, ("a", "b"))
        self.assertEqual(diff_manifests(manifest, Manifest()).removed, ("a", "b"))

    def test_rejects_non_manifests(self) -> None:
        for old, new in ((Manifest(), None), ({}, Manifest()), ("", "")):
            with self.subTest(old=old, new=new), self.assertRaises(TreeDigestError):
                diff_manifests(old, new)


if __name__ == "__main__":
    unittest.main()
