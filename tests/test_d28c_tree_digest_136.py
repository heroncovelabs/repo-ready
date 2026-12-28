import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_136 import (
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
    tree_digest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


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
    def test_empty_directory_gives_empty_manifest(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA256)

    def test_records_files_sorted_with_size_and_digest(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"")
        self.write("a-c.txt", b"dash")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("a-c.txt", 4, sha(b"dash")),
                ManifestEntry("a/z.txt", 0, EMPTY_SHA256),
                ManifestEntry("b.txt", 3, sha(b"bee")),
            ),
        )
        self.assertEqual(
            manifest.to_text(),
            f"{sha(b'dash')} 4 a-c.txt\n{EMPTY_SHA256} 0 a/z.txt\n{sha(b'bee')} 3 b.txt\n",
        )
        self.assertEqual(manifest.digest, sha(manifest.to_text().encode("utf-8")))

    def test_large_file_spanning_chunks(self) -> None:
        data = bytes(range(256)) * 600
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_digest_is_deterministic_and_ignores_empty_dirs(self) -> None:
        self.write("x/y.txt", b"same")
        first = tree_digest(self.root)
        (self.root / "empty").mkdir()
        self.assertEqual(tree_digest(str(self.root)), first)
        self.write("x/y.txt", b"different")
        self.assertNotEqual(tree_digest(self.root), first)

    def test_unicode_and_space_paths(self) -> None:
        self.write("dir with space/naïve file.txt", b"u")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries[0].path, "dir with space/naïve file.txt")
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_basename_exclusion_applies_at_any_depth(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/deep/drop.pyc", b"d")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([entry.path for entry in manifest.entries], ["keep.py"])

    def test_path_exclusion_and_directory_pruning(self) -> None:
        self.write("build/out.o", b"o")
        self.write("src/build/kept.txt", b"k")
        self.write("src/main.c", b"m")
        manifest = build_manifest(self.root, exclude=("src/build",))
        self.assertEqual(
            [entry.path for entry in manifest.entries], ["build/out.o", "src/main.c"]
        )
        manifest = build_manifest(self.root, exclude=("build",))
        self.assertEqual([entry.path for entry in manifest.entries], ["src/main.c"])

    def test_exclusion_is_case_sensitive(self) -> None:
        self.write("README.md", b"r")
        manifest = build_manifest(self.root, exclude=["readme.md"])
        self.assertEqual([entry.path for entry in manifest.entries], ["README.md"])

    def test_file_symlink_is_rejected(self) -> None:
        self.write("target.txt", b"t")
        os.symlink(self.root / "target.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symbolic link.*link.txt"):
            build_manifest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        self.write("real/f.txt", b"f")
        os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symbolic link.*alias"):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        os.symlink(self.root / "missing", self.root / "dangling")
        with self.assertRaisesRegex(TreeDigestError, "symbolic link"):
            build_manifest(self.root)

    def test_excluded_symlink_is_skipped(self) -> None:
        self.write("f.txt", b"f")
        os.symlink(self.root / "f.txt", self.root / "link")
        manifest = build_manifest(self.root, exclude=["link"])
        self.assertEqual([entry.path for entry in manifest.entries], ["f.txt"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_fifo_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_root_symlink_is_rejected(self) -> None:
        link = self.root.parent / "root-link"
        os.symlink(self.root, link, target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "root must not be a symbolic link"):
            build_manifest(link)

    def test_missing_root_and_file_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "does not exist"):
            build_manifest(self.root / "nope")
        self.write("file.txt", b"f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "file.txt")

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "root must be a path"):
            build_manifest(42)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TreeDigestError, "not a single string"):
            build_manifest(self.root, exclude="*.pyc")
        with self.assertRaisesRegex(TreeDigestError, "iterable"):
            build_manifest(self.root, exclude=5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TreeDigestError, "non-empty str"):
            build_manifest(self.root, exclude=[""])
        with self.assertRaisesRegex(TreeDigestError, "non-empty str"):
            build_manifest(self.root, exclude=[None])  # type: ignore[list-item]


class EntryAndManifestTests(unittest.TestCase):
    def test_entry_boundary_values(self) -> None:
        entry = ManifestEntry("a", 0, "0" * 64)
        self.assertEqual(entry.to_line(), "0" * 64 + " 0 a\n")
        self.assertEqual(ManifestEntry("a", 2**63, "f" * 64).size, 2**63)

    def test_entry_rejects_invalid_fields(self) -> None:
        good = EMPTY_SHA256
        cases = [
            ("", 0, good),
            ("/abs", 0, good),
            ("a//b", 0, good),
            ("a/", 0, good),
            ("./a", 0, good),
            ("a/../b", 0, good),
            ("a\nb", 0, good),
            ("a\x00b", 0, good),
            ("bad\udcff", 0, good),
            (5, 0, good),
            ("a", -1, good),
            ("a", True, good),
            ("a", 1.0, good),
            ("a", 0, good.upper()),
            ("a", 0, good[:-1]),
            ("a", 0, None),
        ]
        for path, size, digest in cases:
            with self.subTest(path=path, size=size, digest=digest):
                with self.assertRaises(TreeDigestError):
                    ManifestEntry(path, size, digest)  # type: ignore[arg-type]

    def test_manifest_sorts_entries(self) -> None:
        b = ManifestEntry("b", 1, EMPTY_SHA256)
        a = ManifestEntry("a", 1, EMPTY_SHA256)
        self.assertEqual(TreeManifest((b, a)).entries, (a, b))
        self.assertEqual(TreeManifest((b, a)), TreeManifest([a, b]))  # type: ignore[arg-type]
        self.assertEqual(TreeManifest().digest, EMPTY_SHA256)

    def test_manifest_rejects_duplicates_and_bad_items(self) -> None:
        entry = ManifestEntry("a", 1, EMPTY_SHA256)
        with self.assertRaisesRegex(TreeDigestError, "duplicate path"):
            TreeManifest((entry, ManifestEntry("a", 2, EMPTY_SHA256)))
        with self.assertRaisesRegex(TreeDigestError, "must be ManifestEntry"):
            TreeManifest(("a",))  # type: ignore[arg-type]


class ParseManifestTests(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest())

    def test_round_trip(self) -> None:
        manifest = TreeManifest(
            (
                ManifestEntry("a b/c", 3, sha(b"abc")),
                ManifestEntry("z", 0, EMPTY_SHA256),
            )
        )
        parsed = parse_manifest(manifest.to_text())
        self.assertEqual(parsed, manifest)
        self.assertEqual(parsed.digest, manifest.digest)

    def test_malformed_records(self) -> None:
        good = EMPTY_SHA256
        cases = {
            f"{good} 0 a": "end with a newline",
            "\n": "line 1: expected",
            f"{good} 0\n": "line 1: expected",
            f"{good} 01 a\n": "line 1: size",
            f"{good} -1 a\n": "line 1: size",
            f"{good} x a\n": "line 1: size",
            f"{good.upper()} 0 a\n": "line 1: sha256",
            f"{good} 0 /a\n": "line 1: path must be relative",
            f"{good} 0 a\r\n": "line 1: path contains",
            f"{good} 0 b\n{good} 0 a\n": "line 2: path is duplicate or out of order",
            f"{good} 0 a\n{good} 1 a\n": "line 2: path is duplicate or out of order",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(TreeDigestError, message):
                    parse_manifest(text)

    def test_rejects_non_str(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "must be a str"):
            parse_manifest(b"")  # type: ignore[arg-type]


class DiffManifestsTests(TreeTestCase):
    def test_identical_and_empty_manifests(self) -> None:
        empty = diff_manifests(TreeManifest(), TreeManifest())
        self.assertEqual(empty, ManifestDiff((), (), ()))
        self.assertTrue(empty.is_empty)
        self.write("a", b"a")
        manifest = build_manifest(self.root)
        self.assertTrue(diff_manifests(manifest, manifest).is_empty)

    def test_added_removed_changed_sorted(self) -> None:
        self.write("keep", b"same")
        self.write("gone2", b"x")
        self.write("gone1", b"x")
        self.write("edit", b"before")
        self.write("grow", b"abc")
        old = build_manifest(self.root)
        for name in ("gone1", "gone2"):
            (self.root / name).unlink()
        self.write("edit", b"after!")
        self.write("grow", b"abcd")
        self.write("new/b", b"b")
        self.write("new/a", b"a")
        diff = diff_manifests(old, build_manifest(self.root))
        self.assertEqual(diff.added, ("new/a", "new/b"))
        self.assertEqual(diff.removed, ("gone1", "gone2"))
        self.assertEqual(diff.changed, ("edit", "grow"))
        self.assertFalse(diff.is_empty)

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "old must be a TreeManifest"):
            diff_manifests("", TreeManifest())  # type: ignore[arg-type]
        with self.assertRaisesRegex(TreeDigestError, "new must be a TreeManifest"):
            diff_manifests(TreeManifest(), None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
