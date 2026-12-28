import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28c_tree_digest_126 import (
    FileEntry,
    Manifest,
    ManifestDiff,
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
        self.root = Path(tmp.name) / "tree"
        self.root.mkdir()

    def write(self, rel: str, data: bytes) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class BuildManifestTest(TreeTestCase):
    def test_empty_directory(self) -> None:
        manifest = build_manifest(self.root)
        self.assertEqual(manifest.entries, ())
        self.assertEqual(manifest.to_text(), "")
        self.assertEqual(manifest.digest, EMPTY_SHA256)

    def test_hashes_files_sorted_by_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/x.bin", b"\x00\x01")
        self.write("a-b", b"")
        manifest = build_manifest(str(self.root))
        self.assertEqual(
            manifest.entries,
            (
                FileEntry("a-b", 0, EMPTY_SHA256),
                FileEntry("a/x.bin", 2, sha(b"\x00\x01")),
                FileEntry("b.txt", 3, sha(b"bee")),
            ),
        )
        binary_sha = sha(b"\x00\x01")
        expected_text = (
            f"{EMPTY_SHA256} 0 a-b\n"
            f"{binary_sha} 2 a/x.bin\n"
            f"{sha(b'bee')} 3 b.txt\n"
        )
        self.assertEqual(manifest.to_text(), expected_text)
        self.assertEqual(manifest.digest, sha(expected_text.encode()))

    def test_large_file_spanning_chunks(self) -> None:
        data = b"z" * ((1 << 16) * 2 + 1)
        self.write("big", data)
        (entry,) = build_manifest(self.root).entries
        self.assertEqual(entry, FileEntry("big", len(data), sha(data)))

    def test_digest_is_deterministic_and_content_sensitive(self) -> None:
        self.write("f", b"one")
        first = build_manifest(self.root)
        self.assertEqual(first, build_manifest(self.root))
        self.write("f", b"two")
        self.assertNotEqual(first.digest, build_manifest(self.root).digest)

    def test_empty_subdirectories_are_ignored(self) -> None:
        (self.root / "empty" / "nested").mkdir(parents=True)
        self.assertEqual(build_manifest(self.root).entries, ())

    def test_exclude_by_basename_and_path(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/mod.pyc", b"d")
        self.write("pkg/keep.txt", b"k")
        self.write("docs/notes.md", b"n")
        manifest = build_manifest(self.root, exclude=["*.pyc", "docs/*"])
        self.assertEqual([e.path for e in manifest.entries], ["keep.py", "pkg/keep.txt"])

    def test_excluded_directory_is_pruned(self) -> None:
        self.write(".git/HEAD", b"ref")
        self.write("src/main.py", b"m")
        manifest = build_manifest(self.root, exclude=(".git",))
        self.assertEqual([e.path for e in manifest.entries], ["src/main.py"])

    def test_exclude_is_case_sensitive(self) -> None:
        self.write("README.MD", b"r")
        manifest = build_manifest(self.root, exclude=["*.md"])
        self.assertEqual([e.path for e in manifest.entries], ["README.MD"])

    def test_exclude_generator_is_accepted(self) -> None:
        self.write("a.log", b"l")
        manifest = build_manifest(self.root, exclude=(p for p in ["*.log"]))
        self.assertEqual(manifest.entries, ())


@unittest.skipUnless(hasattr(os, "symlink"), "symlinks unavailable")
class SymlinkTest(TreeTestCase):
    def test_file_symlink_is_rejected(self) -> None:
        self.write("target", b"t")
        (self.root / "link").symlink_to("target")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    def test_dangling_symlink_is_rejected(self) -> None:
        (self.root / "dangling").symlink_to("missing")
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(self.root)

    def test_directory_symlink_is_rejected(self) -> None:
        (self.root / "sub").mkdir()
        (self.root / "sub" / "loop").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "sub/loop"):
            build_manifest(self.root)

    def test_excluded_symlink_is_ignored(self) -> None:
        (self.root / "link").symlink_to("missing")
        self.assertEqual(build_manifest(self.root, exclude=["link"]).entries, ())

    def test_root_symlink_is_rejected(self) -> None:
        link = self.root.parent / "root-link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(TreeDigestError, "symlink"):
            build_manifest(link)


class BuildManifestErrorTest(TreeTestCase):
    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unavailable")
    def test_fifo_is_rejected(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(TreeDigestError, "unsupported file type"):
            build_manifest(self.root)

    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "missing")

    def test_root_is_a_file(self) -> None:
        self.write("file", b"f")
        with self.assertRaisesRegex(TreeDigestError, "not a directory"):
            build_manifest(self.root / "file")

    def test_exclude_as_plain_string(self) -> None:
        with self.assertRaisesRegex(TreeDigestError, "not a single str"):
            build_manifest(self.root, exclude="*.pyc")

    def test_invalid_patterns(self) -> None:
        for bad in ([""], [None], ["ok", 3]):
            with self.subTest(bad=bad), self.assertRaises(TreeDigestError):
                build_manifest(self.root, exclude=bad)  # type: ignore[arg-type]


class FileEntryValidationTest(unittest.TestCase):
    def test_boundary_values_accepted(self) -> None:
        entry = FileEntry("a", 0, "0" * 64)
        self.assertEqual(entry.to_line(), "0" * 64 + " 0 a")
        self.assertEqual(FileEntry("dir/with space", 2**63, "f" * 64).size, 2**63)

    def test_invalid_fields(self) -> None:
        cases = [
            ("", 0, EMPTY_SHA256),
            ("/abs", 0, EMPTY_SHA256),
            ("trailing/", 0, EMPTY_SHA256),
            ("a//b", 0, EMPTY_SHA256),
            ("./a", 0, EMPTY_SHA256),
            ("a/../b", 0, EMPTY_SHA256),
            ("back\\slash", 0, EMPTY_SHA256),
            ("new\nline", 0, EMPTY_SHA256),
            ("nul\x00", 0, EMPTY_SHA256),
            ("bad\udcff", 0, EMPTY_SHA256),
            (None, 0, EMPTY_SHA256),
            ("a", -1, EMPTY_SHA256),
            ("a", True, EMPTY_SHA256),
            ("a", 1.0, EMPTY_SHA256),
            ("a", 0, EMPTY_SHA256.upper()),
            ("a", 0, EMPTY_SHA256[:-1]),
            ("a", 0, "g" * 64),
            ("a", 0, None),
        ]
        for path, size, digest in cases:
            with self.subTest(path=path, size=size, digest=digest):
                with self.assertRaises(TreeDigestError):
                    FileEntry(path, size, digest)  # type: ignore[arg-type]


class ManifestValidationTest(unittest.TestCase):
    def test_rejects_unsorted_or_duplicate_entries(self) -> None:
        a = FileEntry("a", 0, EMPTY_SHA256)
        b = FileEntry("b", 0, EMPTY_SHA256)
        for entries in ((b, a), (a, a)):
            with self.subTest(entries=entries), self.assertRaisesRegex(TreeDigestError, "sorted"):
                Manifest(entries)

    def test_rejects_non_tuple_or_foreign_items(self) -> None:
        with self.assertRaises(TreeDigestError):
            Manifest([FileEntry("a", 0, EMPTY_SHA256)])  # type: ignore[arg-type]
        with self.assertRaises(TreeDigestError):
            Manifest(("a",))  # type: ignore[arg-type]


class ParseManifestTest(TreeTestCase):
    def test_round_trip(self) -> None:
        self.write("x", b"x")
        self.write("dir/name with spaces", b"y")
        manifest = build_manifest(self.root)
        parsed = parse_manifest(manifest.to_text())
        self.assertEqual(parsed, manifest)
        self.assertEqual(parsed.digest, manifest.digest)

    def test_empty_text(self) -> None:
        self.assertEqual(parse_manifest(""), Manifest(()))

    def test_malformed_records(self) -> None:
        good = f"{EMPTY_SHA256} 0 a\n"
        cases = {
            "missing newline": good[:-1],
            "blank line": "\n",
            "too few fields": f"{EMPTY_SHA256} 0\n",
            "negative size": f"{EMPTY_SHA256} -1 a\n",
            "leading zero size": f"{EMPTY_SHA256} 01 a\n",
            "non-numeric size": f"{EMPTY_SHA256} x a\n",
            "bad digest": f"{'Z' * 64} 0 a\n",
            "double space": f"{EMPTY_SHA256}  0 a\n",
            "crlf": f"{EMPTY_SHA256} 0 a\r\n",
            "absolute path": f"{EMPTY_SHA256} 0 /a\n",
            "duplicate": good + good,
            "unsorted": f"{EMPTY_SHA256} 0 b\n" + good,
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(TreeDigestError):
                parse_manifest(text)

    def test_error_names_line_number(self) -> None:
        text = f"{EMPTY_SHA256} 0 a\n{EMPTY_SHA256} 0\n"
        with self.assertRaisesRegex(TreeDigestError, "line 2"):
            parse_manifest(text)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TreeDigestError):
            parse_manifest(b"")  # type: ignore[arg-type]


class DiffManifestsTest(unittest.TestCase):
    @staticmethod
    def manifest(*entries: tuple[str, bytes]) -> Manifest:
        return Manifest(tuple(FileEntry(p, len(d), sha(d)) for p, d in sorted(entries)))

    def test_identical_manifests(self) -> None:
        m = self.manifest(("a", b"1"))
        diff = diff_manifests(m, m)
        self.assertEqual(diff, ManifestDiff((), (), ()))
        self.assertTrue(diff.is_empty)

    def test_empty_manifests(self) -> None:
        self.assertTrue(diff_manifests(Manifest(()), Manifest(())).is_empty)

    def test_added_removed_changed_sorted(self) -> None:
        old = self.manifest(("keep", b"k"), ("z-gone", b"g"), ("a-gone", b"g"), ("edit", b"1"))
        new = self.manifest(("keep", b"k"), ("y-new", b"n"), ("b-new", b"n"), ("edit", b"2"))
        diff = diff_manifests(old, new)
        self.assertEqual(diff.added, ("b-new", "y-new"))
        self.assertEqual(diff.removed, ("a-gone", "z-gone"))
        self.assertEqual(diff.changed, ("edit",))
        self.assertFalse(diff.is_empty)

    def test_size_only_change_is_detected(self) -> None:
        old = Manifest((FileEntry("a", 1, EMPTY_SHA256),))
        new = Manifest((FileEntry("a", 2, EMPTY_SHA256),))
        self.assertEqual(diff_manifests(old, new).changed, ("a",))

    def test_rejects_non_manifest(self) -> None:
        with self.assertRaises(TreeDigestError):
            diff_manifests(Manifest(()), "text")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
