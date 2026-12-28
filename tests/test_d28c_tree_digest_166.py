import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_166 import (
    Manifest,
    ManifestDiff,
    ManifestEntry,
    TreeDigestError,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, relative: str, data: bytes = b"") -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, Manifest(()))
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA256)

    def test_records_sorted_relative_posix_paths(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("a/z.txt", b"zed")
        self.write("a/c.txt")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("a/c.txt", 0, EMPTY_SHA256),
                ManifestEntry("a/z.txt", 3, sha(b"zed")),
                ManifestEntry("b.txt", 5, sha(b"beta\n")),
            ),
        )

    def test_empty_subdirectories_are_not_recorded(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_accepts_string_root(self) -> None:
        self.write("f", b"x")
        self.assertEqual(build_manifest(str(self.root)), build_manifest(self.root))

    def test_large_file_spans_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_digest_is_deterministic_and_content_sensitive(self) -> None:
        self.write("a.txt", b"one")
        first = build_manifest(self.root)
        self.assertEqual(first.digest, build_manifest(self.root).digest)
        self.assertEqual(first.digest, sha(first.to_text().encode()))
        self.write("a.txt", b"two")
        self.assertNotEqual(first.digest, build_manifest(self.root).digest)

    def test_results_are_frozen(self) -> None:
        manifest = build_manifest(self.root)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            manifest.entries = ()  # type: ignore[misc]


class TestExclusions(TreeTestCase):
    def test_glob_matches_relative_path_at_any_depth(self) -> None:
        self.write("keep.py")
        self.write("drop.pyc")
        self.write("pkg/deep.pyc")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py"])

    def test_excluded_directory_is_pruned(self) -> None:
        self.write("src/main.py")
        self.write(".git/HEAD")
        self.write("build/out/x.o")
        manifest = build_manifest(self.root, exclude=(".git", "build"))
        self.assertEqual([e.path for e in manifest.entries], ["src/main.py"])

    def test_excluded_symlink_is_not_rejected(self) -> None:
        self.write("real.txt")
        os.symlink(self.root / "real.txt", self.root / "link")
        manifest = build_manifest(self.root, exclude=["link"])
        self.assertEqual([e.path for e in manifest.entries], ["real.txt"])

    def test_matching_is_case_sensitive(self) -> None:
        self.write("README.md")
        manifest = build_manifest(self.root, exclude=["readme.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.md"])

    def test_exclude_everything(self) -> None:
        self.write("a/b")
        self.assertEqual(build_manifest(self.root, exclude=["*"]).entries, ())

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="*.pyc")

    def test_rejects_non_string_pattern(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=[3])  # type: ignore[list-item]

    def test_rejects_empty_pattern(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "non-empty"):
            build_manifest(self.root, exclude=[""])


class TestRejections(TreeTestCase):
    def test_symlink_to_file_rejected(self) -> None:
        self.write("real.txt")
        os.symlink(self.root / "real.txt", self.root / "link")
        with self.assertRaisesRegex(TreeDigestError, "^symlink not allowed: link$"):
            build_manifest(self.root)

    def test_nested_dangling_symlink_rejected(self) -> None:
        (self.root / "d").mkdir()
        os.symlink(self.root / "missing", self.root / "d" / "dangling")
        with self.assertRaisesRegex(TreeDigestError, "d/dangling"):
            build_manifest(self.root)

    def test_symlinked_directory_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "alias"):
            build_manifest(self.root)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type: pipe"):
            build_manifest(self.root)

    def test_root_symlink_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root / "alias")

    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")

    def test_file_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.write("f"))

    def test_invalid_root_type(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(42)  # type: ignore[arg-type]


class TestEntryValidation(unittest.TestCase):
    def test_bad_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb"):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                ManifestEntry(path, 0, EMPTY_SHA256)

    def test_bad_sizes(self) -> None:
        for size in (-1, 1.0, True, "1"):
            with self.subTest(size=size), self.assertRaises(TreeDigestError):
                ManifestEntry("a", size, EMPTY_SHA256)  # type: ignore[arg-type]

    def test_bad_digests(self) -> None:
        for digest in ("", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                ManifestEntry("a", 0, digest)  # type: ignore[arg-type]

    def test_zero_size_boundary(self) -> None:
        self.assertEqual(ManifestEntry("a", 0, EMPTY_SHA256).to_line(), f"{EMPTY_SHA256} 0 a")

    def test_manifest_rejects_unsorted_and_duplicates(self) -> None:
        a = ManifestEntry("a", 0, EMPTY_SHA256)
        b = ManifestEntry("b", 0, EMPTY_SHA256)
        with self.assertRaisesRegex(TreeDigestError, "sorted"):
            Manifest((b, a))
        with self.assertRaisesRegex(TreeDigestError, "duplicate"):
            Manifest.from_entries([a, a])
        self.assertEqual(Manifest.from_entries([b, a]).entries, (a, b))

    def test_manifest_rejects_non_entries(self) -> None:
        for entries in ([ManifestEntry("a", 0, EMPTY_SHA256)], ("a",)):
            with self.subTest(entries=entries), self.assertRaises(TypeError):
                Manifest(entries)  # type: ignore[arg-type]


class TestParseManifest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("dir/with space.txt", b"spaced")
        self.write("x", b"x")
        manifest = build_manifest(self.root)
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest(()))

    def test_malformed_records(self) -> None:
        good = f"{EMPTY_SHA256} 0 a\n"
        cases = {
            "missing newline": good.rstrip("\n"),
            "too few fields": f"{EMPTY_SHA256} 0\n",
            "blank line": "\n",
            "negative size": f"{EMPTY_SHA256} -1 a\n",
            "leading zero": f"{EMPTY_SHA256} 01 a\n",
            "signed size": f"{EMPTY_SHA256} +1 a\n",
            "uppercase digest": f"{EMPTY_SHA256.upper()} 0 a\n",
            "absolute path": f"{EMPTY_SHA256} 0 /a\n",
            "double space": f"{EMPTY_SHA256}  0 a\n",
            "unsorted": f"{EMPTY_SHA256} 0 b\n{EMPTY_SHA256} 0 a\n",
            "duplicate": good + good,
            "crlf": good.replace("\n", "\r\n"),
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA256} 0 a\n{EMPTY_SHA256} x b\n"
        with self.assertRaisesRegex(TreeDigestError, "^line 2: invalid size$"):
            parse_manifest(text)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_manifest(b"")  # type: ignore[arg-type]


class TestDiffManifests(unittest.TestCase):
    def manifest(self, **files: bytes) -> Manifest:
        return Manifest.from_entries(
            ManifestEntry(name, len(data), sha(data)) for name, data in files.items()
        )

    def test_identical(self) -> None:
        diff = diff_manifests(self.manifest(a=b"1"), self.manifest(a=b"1"))
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.identical)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).identical)

    def test_added_removed_changed_sorted(self) -> None:
        a = self.manifest(z=b"1", keep=b"k", m=b"old", gone=b"g")
        b = self.manifest(keep=b"k", m=b"new", z=b"2", c=b"c", b=b"b")
        diff = diff_manifests(a, b)
        self.assertEqual(diff.added, ("b", "c"))
        self.assertEqual(diff.removed, ("gone",))
        self.assertEqual(diff.changed, ("m", "z"))
        self.assertFalse(diff.identical)

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(Manifest(()), "")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
