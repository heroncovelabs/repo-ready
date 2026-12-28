import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_196 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, relative: str, data: bytes) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TestBuildManifest(TreeTestCase):
    def test_hashes_files_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/c.txt", b"")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a/c.txt", 0, EMPTY_SHA256),
                FileEntry("a/z.txt", 3, sha(b"zed")),
                FileEntry("b.txt", 3, sha(b"bee")),
            ),
        )

    def test_render_and_digest_are_canonical(self) -> None:
        self.write("x y.txt", b"hello")
        manifest = build_manifest(str(self.root))
        expected = f"{sha(b'hello')}  5  x y.txt\n"
        self.assertEqual(manifest.render(), expected)
        self.assertEqual(manifest.digest, sha(expected.encode("utf-8")))

    def test_empty_directory(self) -> None:
        (self.root / "empty").mkdir()
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.render(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA256)

    def test_is_deterministic_and_independent_of_root_location(self) -> None:
        self.write("one/two.bin", bytes(range(256)) * 300)
        self.write("three", b"3")
        with tempfile.TemporaryDirectory() as other:
            for relative in ("three", "one/two.bin"):
                target = Path(other) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((self.root / relative).read_bytes())
            self.assertEqual(build_manifest(self.root), build_manifest(other))
        self.assertEqual(build_manifest(self.root).digest, build_manifest(self.root).digest)

    def test_large_file_spanning_chunks(self) -> None:
        data = b"x" * ((1 << 16) * 2 + 1)
        self.write("big", data)
        self.assertEqual(build_manifest(self.root).entries, (FileEntry("big", len(data), sha(data)),))

    def test_exclude_patterns(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/deep/mod.pyc", b"d")
        self.write("build/out.txt", b"o")
        self.write("Build.txt", b"case")
        manifest = build_manifest(self.root, exclude=["*.pyc", "build"])
        self.assertEqual([entry.path for entry in manifest.entries], ["Build.txt", "keep.py"])

    def test_excluded_directory_is_pruned_before_symlink_check(self) -> None:
        self.write("keep.txt", b"k")
        (self.root / "vendor").mkdir()
        os.symlink(self.root / "keep.txt", self.root / "vendor" / "link")
        manifest = build_manifest(self.root, exclude=("vendor",))
        self.assertEqual([entry.path for entry in manifest.entries], ["keep.txt"])

    def test_excluding_everything_yields_empty_manifest(self) -> None:
        self.write("a", b"a")
        self.assertEqual(build_manifest(self.root, exclude=["*"]).entries, ())

    def test_rejects_symlinks(self) -> None:
        self.write("real.txt", b"r")
        os.symlink(self.root / "real.txt", self.root / "link.txt")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    def test_rejects_symlinked_directory_and_root(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root / "alias")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_rejects_invalid_root(self) -> None:
        self.write("file.txt", b"f")
        for root in (self.root / "missing", self.root / "file.txt"):
            with self.subTest(root=root), self.assertRaisesRegex(TreeDigestError, "not a directory"):
                build_manifest(root)
        for root in (None, 3, b"/tmp"):
            with self.subTest(root=root), self.assertRaises(TreeDigestError):
                build_manifest(root)  # type: ignore[arg-type]

    def test_rejects_invalid_exclude(self) -> None:
        for exclude in ("*.pyc", b"*.pyc", 5, [""], ["  "], [None], ["a\x00b"]):
            with self.subTest(exclude=exclude), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=exclude)  # type: ignore[arg-type]


class TestFileEntryAndManifest(unittest.TestCase):
    def test_rejects_malformed_entries(self) -> None:
        bad = [
            {"path": ""},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": "a\nb"},
            {"path": "a\\b"},
            {"path": 7},
            {"size": -1},
            {"size": True},
            {"size": 1.0},
            {"sha256": "ABC"},
            {"sha256": EMPTY_SHA256.upper()},
            {"sha256": EMPTY_SHA256[:-1]},
            {"sha256": None},
        ]
        for overrides in bad:
            kwargs = {"path": "ok.txt", "size": 0, "sha256": EMPTY_SHA256, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(TreeDigestError):
                FileEntry(**kwargs)

    def test_boundary_sizes_are_accepted(self) -> None:
        self.assertEqual(FileEntry("a", 0, EMPTY_SHA256).size, 0)
        self.assertEqual(FileEntry("a", 2**63, EMPTY_SHA256).to_line(), f"{EMPTY_SHA256}  {2**63}  a")

    def test_manifest_rejects_unsorted_duplicate_or_wrong_types(self) -> None:
        a = FileEntry("a", 0, EMPTY_SHA256)
        b = FileEntry("b", 0, EMPTY_SHA256)
        for entries in ((b, a), (a, a), [a], (a, "b")):
            with self.subTest(entries=entries), self.assertRaises(TreeDigestError):
                TreeManifest(entries)  # type: ignore[arg-type]


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("dir/with  two spaces.txt", b"s")
        self.write(" leading", b"l")
        self.write("plain", b"p")
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.render()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), TreeManifest(()))

    def test_rejects_malformed_text(self) -> None:
        line = f"{EMPTY_SHA256}  0  a\n"
        bad = [
            f"{EMPTY_SHA256}  0  a",
            "\n",
            f"{EMPTY_SHA256} 0 a\n",
            f"{EMPTY_SHA256}  01  a\n",
            f"{EMPTY_SHA256}  -1  a\n",
            f"{EMPTY_SHA256}  x  a\n",
            f"{EMPTY_SHA256}  0  \n",
            f"{EMPTY_SHA256}  0  /a\n",
            f"{'g' * 64}  0  a\n",
            line + line,
            f"{EMPTY_SHA256}  0  b\n" + line,
            line + "\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA256}  0  a\nnot a record\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_rejects_non_string(self) -> None:
        for text in (None, b"", ["line"]):
            with self.subTest(text=text), self.assertRaises(TreeDigestError):
                parse_manifest(text)  # type: ignore[arg-type]


class TestDiffManifests(TreeTestCase):
    def test_reports_added_removed_and_changed(self) -> None:
        self.write("same", b"s")
        self.write("gone", b"g")
        self.write("edit", b"before")
        self.write("touch", b"aa")
        old = build_manifest(self.root)
        (self.root / "gone").unlink()
        self.write("edit", b"after!")
        self.write("touch", b"aaa")
        self.write("new/b", b"b")
        self.write("new/a", b"a")
        diff = diff_manifests(old, build_manifest(self.root))
        self.assertEqual(
            diff,
            ManifestDiff(added=("new/a", "new/b"), removed=("gone",), changed=("edit", "touch")),
        )
        self.assertFalse(diff.is_empty)

    def test_identical_and_empty_manifests(self) -> None:
        self.write("a", b"a")
        manifest = build_manifest(self.root)
        self.assertTrue(diff_manifests(manifest, manifest).is_empty)
        empty = TreeManifest(())
        self.assertTrue(diff_manifests(empty, empty).is_empty)
        self.assertEqual(diff_manifests(empty, manifest).added, ("a",))
        self.assertEqual(diff_manifests(manifest, empty).removed, ("a",))

    def test_rejects_non_manifests(self) -> None:
        empty = TreeManifest(())
        for old, new in ((empty, None), ("", empty), (empty, ())):
            with self.subTest(old=old, new=new), self.assertRaises(TreeDigestError):
                diff_manifests(old, new)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
