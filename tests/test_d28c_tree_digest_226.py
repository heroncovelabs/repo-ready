import dataclasses
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_226 import (
    Manifest,
    ManifestDiff,
    ManifestEntry,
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
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes = b"") -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class TestBuildManifest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, Manifest(()))
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA)

    def test_records_sorted_files(self) -> None:
        self.write("b.txt", b"beta\n")
        self.write("a/z.txt", b"zed")
        self.write("a/empty")
        manifest = build_manifest(self.root)
        self.assertEqual(
            manifest.entries,
            (
                ManifestEntry("a/empty", 0, EMPTY_SHA),
                ManifestEntry("a/z.txt", 3, sha(b"zed")),
                ManifestEntry("b.txt", 5, sha(b"beta\n")),
            ),
        )

    def test_canonical_text_and_digest(self) -> None:
        self.write("x", b"x")
        manifest = build_manifest(self.root)
        text = f"{sha(b'x')} 1 x\n"
        self.assertEqual(manifest.to_text(), text)
        self.assertEqual(manifest.digest, sha(text.encode()))

    def test_empty_directories_are_not_recorded(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_large_file_spans_chunks(self) -> None:
        data = bytes(range(256)) * 1000
        self.write("big.bin", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_deterministic_and_accepts_str_root(self) -> None:
        for name in ("c", "a", "b/d"):
            self.write(name, name.encode())
        first = build_manifest(self.root)
        self.assertEqual(first, build_manifest(str(self.root)))
        self.assertEqual(first.digest, build_manifest(self.root).digest)

    def test_content_change_changes_digest(self) -> None:
        path = self.write("f", b"one")
        before = build_manifest(self.root).digest
        path.write_bytes(b"two")
        self.assertNotEqual(before, build_manifest(self.root).digest)

    def test_unicode_paths(self) -> None:
        self.write("café.txt", b"x")
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries[0].path, "café.txt")
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)


class TestExclusions(TreeTestCase):
    def test_glob_matches_any_depth(self) -> None:
        self.write("keep.py")
        self.write("drop.pyc")
        self.write("pkg/drop.pyc")
        manifest = build_manifest(self.root, exclude=["*.pyc"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py"])

    def test_excluded_directory_is_pruned(self) -> None:
        self.write("build/out.o")
        self.write("src/build/kept")
        self.write("src/main.c")
        manifest = build_manifest(self.root, exclude=("build",))
        self.assertEqual([e.path for e in manifest.entries], ["src/build/kept", "src/main.c"])

    def test_case_sensitive(self) -> None:
        self.write("README.md")
        manifest = build_manifest(self.root, exclude=["readme.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.md"])

    def test_excluded_symlink_is_allowed(self) -> None:
        self.write("target")
        os.symlink("target", self.root / "link")
        manifest = build_manifest(self.root, exclude=["link"])
        self.assertEqual([e.path for e in manifest.entries], ["target"])

    def test_invalid_patterns(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude="*.pyc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude={"*.pyc"})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_manifest(self.root, exclude=[1])  # type: ignore[list-item]
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root, exclude=[""])


class TestBuildErrors(TreeTestCase):
    def test_symlinked_file_rejected(self) -> None:
        self.write("target")
        os.symlink("target", self.root / "link")
        with self.assertRaisesRegex(TreeDigestError, "symlinks are not allowed: 'link'"):
            build_manifest(self.root)

    def test_symlinked_directory_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "alias", target_is_directory=True)
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_dangling_symlink_rejected(self) -> None:
        os.symlink("missing", self.root / "dangling")
        with self.assertRaises(TreeDigestError):
            build_manifest(self.root)

    def test_symlinked_root_rejected(self) -> None:
        (self.root / "real").mkdir()
        os.symlink("real", self.root / "alias", target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "root must not be a symlink"):
            build_manifest(self.root / "alias")

    def test_fifo_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_missing_or_file_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.root / "missing")
        with self.assertRaisesRegex(TreeDigestError, "existing directory"):
            build_manifest(self.write("file"))

    def test_root_type(self) -> None:
        with self.assertRaises(TypeError):
            build_manifest(123)  # type: ignore[arg-type]

    def test_newline_in_name_rejected(self) -> None:
        self.write("bad\nname")
        with self.assertRaisesRegex(TreeDigestError, "control characters"):
            build_manifest(self.root)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TreeDigestError, ValueError))


class TestManifestEntry(unittest.TestCase):
    def test_valid_boundaries(self) -> None:
        self.assertEqual(ManifestEntry("a", 0, EMPTY_SHA).size, 0)
        self.assertEqual(ManifestEntry("a/b c", 2**63, "f" * 64).path, "a/b c")

    def test_invalid_paths(self) -> None:
        for path in ("", "/abs", "a//b", "a/", "./a", "a/../b", "..", "tab\there", "nul\x00"):
            with self.subTest(path=path), self.assertRaises(TreeDigestError):
                ManifestEntry(path, 0, EMPTY_SHA)

    def test_invalid_size(self) -> None:
        with self.assertRaises(TreeDigestError):
            ManifestEntry("a", -1, EMPTY_SHA)
        for size in (True, 1.0, "1"):
            with self.subTest(size=size), self.assertRaises(TypeError):
                ManifestEntry("a", size, EMPTY_SHA)  # type: ignore[arg-type]

    def test_invalid_sha256(self) -> None:
        for digest in ("", "a" * 63, "a" * 65, "A" * 64, "g" * 64):
            with self.subTest(digest=digest), self.assertRaises(TreeDigestError):
                ManifestEntry("a", 0, digest)
        with self.assertRaises(TypeError):
            ManifestEntry("a", 0, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ManifestEntry(1, 0, EMPTY_SHA)  # type: ignore[arg-type]

    def test_frozen(self) -> None:
        entry = ManifestEntry("a", 0, EMPTY_SHA)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.size = 1  # type: ignore[misc]


class TestManifest(unittest.TestCase):
    def test_entries_are_sorted(self) -> None:
        b = ManifestEntry("b", 0, EMPTY_SHA)
        a = ManifestEntry("a", 0, EMPTY_SHA)
        self.assertEqual(Manifest([b, a]).entries, (a, b))
        self.assertEqual(Manifest([b, a]), Manifest((a, b)))

    def test_duplicates_rejected(self) -> None:
        entry = ManifestEntry("a", 0, EMPTY_SHA)
        with self.assertRaisesRegex(TreeDigestError, "duplicate path"):
            Manifest((entry, ManifestEntry("a", 1, "0" * 64)))
        with self.assertRaises(TreeDigestError):
            Manifest((entry, entry))

    def test_invalid_entries(self) -> None:
        with self.assertRaises(TypeError):
            Manifest("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Manifest(({"path": "a"},))  # type: ignore[arg-type]


class TestParseManifest(unittest.TestCase):
    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest(()))

    def test_round_trip(self) -> None:
        manifest = Manifest(
            (
                ManifestEntry("dir/with space", 7, sha(b"spaced!")),
                ManifestEntry("a", 0, EMPTY_SHA),
            )
        )
        self.assertEqual(parse_manifest(manifest.to_text()), manifest)

    def test_malformed_records(self) -> None:
        good = f"{EMPTY_SHA} 0 a\n"
        cases = {
            "missing newline": good.rstrip("\n"),
            "too few fields": f"{EMPTY_SHA} 0\n",
            "blank line": "\n",
            "bad sha": f"{'Z' * 64} 0 a\n",
            "short sha": f"{'a' * 10} 0 a\n",
            "negative size": f"{EMPTY_SHA} -1 a\n",
            "leading zero": f"{EMPTY_SHA} 01 a\n",
            "non-numeric size": f"{EMPTY_SHA} x a\n",
            "empty path": f"{EMPTY_SHA} 0 \n",
            "absolute path": f"{EMPTY_SHA} 0 /a\n",
            "parent path": f"{EMPTY_SHA} 0 ../a\n",
            "crlf": f"{EMPTY_SHA} 0 a\r\n",
            "unsorted": f"{EMPTY_SHA} 0 b\n{good}",
            "duplicate": good + good,
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_reports_line_number(self) -> None:
        text = f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} zero b\n"
        with self.assertRaisesRegex(TreeDigestError, r"^line 2: invalid size$"):
            parse_manifest(text)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_manifest(b"")  # type: ignore[arg-type]


class TestDiffManifests(TreeTestCase):
    def test_identical(self) -> None:
        self.write("a", b"1")
        diff = diff_manifests(build_manifest(self.root), build_manifest(self.root))
        self.assertTrue(diff.identical)
        self.assertEqual(diff, ManifestDiff((), (), ()))

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(), Manifest()).identical)

    def test_added_removed_changed_sorted(self) -> None:
        for name in ("same", "gone2", "gone1", "edit", "resize"):
            self.write(name, b"v1")
        before = build_manifest(self.root)
        (self.root / "gone1").unlink()
        (self.root / "gone2").unlink()
        self.write("edit", b"v2")
        self.write("resize", b"v1-longer")
        self.write("new2")
        self.write("new1")
        diff = diff_manifests(before, build_manifest(self.root))
        self.assertFalse(diff.identical)
        self.assertEqual(diff.added, ("new1", "new2"))
        self.assertEqual(diff.removed, ("gone1", "gone2"))
        self.assertEqual(diff.changed, ("edit", "resize"))

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaises(TypeError):
            diff_manifests(Manifest(), ())  # type: ignore[arg-type]

    def test_result_is_frozen(self) -> None:
        diff = diff_manifests(Manifest(), Manifest())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            diff.added = ("x",)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
