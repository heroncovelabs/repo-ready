import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28a_artifact_digest_117 import (
    ArtifactDigestError,
    FileDigest,
    Manifest,
    compute_file_digest,
    hash_tree,
    manifest_from_json,
    manifest_to_json,
    tree_digest_from_entries,
)

H = hashlib.sha256
EMPTY = H(b"").hexdigest()
HELLO = H(b"hello").hexdigest()
WORLD = H(b"world").hexdigest()


def _write(root: Path, rel: str, data: bytes = b"") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()


class TestComputeFileDigest(_TmpCase):
    def test_known_digest(self) -> None:
        _write(self.root, "a.txt", b"hello")
        self.assertEqual(compute_file_digest(self.root / "a.txt"), HELLO)

    def test_empty_file(self) -> None:
        _write(self.root, "e", b"")
        self.assertEqual(compute_file_digest(str(self.root / "e")), EMPTY)

    def test_large_file_is_chunked(self) -> None:
        data = b"x" * (3 * (1 << 16) + 7)
        _write(self.root, "big", data)
        self.assertEqual(compute_file_digest(self.root / "big"), H(data).hexdigest())

    def test_missing_file_raises(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "cannot stat"):
            compute_file_digest(self.root / "nope")

    def test_directory_rejected(self) -> None:
        (self.root / "d").mkdir()
        with self.assertRaisesRegex(ArtifactDigestError, "not a regular file"):
            compute_file_digest(self.root / "d")

    def test_bad_type_rejected(self) -> None:
        for bad in (None, 3, b"bytes"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "str or PathLike"):
                    compute_file_digest(bad)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_rejected(self) -> None:
        _write(self.root, "target", b"hello")
        try:
            os.symlink(self.root / "target", self.root / "link")
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic links"):
            compute_file_digest(self.root / "link")


class TestFileDigestValidation(unittest.TestCase):
    def test_valid(self) -> None:
        fd = FileDigest(path="a/b.txt", sha256=HELLO, size=5)
        self.assertEqual(fd.size, 5)

    def test_zero_size_allowed(self) -> None:
        FileDigest(path="e", sha256=EMPTY, size=0)

    def test_bad_paths(self) -> None:
        for bad in ("", "/abs", "a/../b", "./a", "a//b", "a/", "a\\b", "a\x00b", 7):
            with self.subTest(path=bad):
                with self.assertRaises(ArtifactDigestError):
                    FileDigest(path=bad, sha256=HELLO, size=1)  # type: ignore[arg-type]

    def test_bad_sha256(self) -> None:
        for bad in ("", "ABC", HELLO.upper(), HELLO[:-1], "g" * 64, None):
            with self.subTest(sha=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "sha256"):
                    FileDigest(path="a", sha256=bad, size=1)  # type: ignore[arg-type]

    def test_bad_size(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "int"):
            FileDigest(path="a", sha256=HELLO, size=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "int"):
            FileDigest(path="a", sha256=HELLO, size="5")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "non-negative"):
            FileDigest(path="a", sha256=HELLO, size=-1)


class TestHashTree(_TmpCase):
    def test_empty_directory(self) -> None:
        m = hash_tree(self.root)
        self.assertEqual(m.entries, ())
        self.assertEqual(m.tree_digest, tree_digest_from_entries(()))

    def test_single_file(self) -> None:
        _write(self.root, "a.txt", b"hello")
        m = hash_tree(self.root)
        self.assertEqual(m.entries, (FileDigest("a.txt", HELLO, 5),))

    def test_nested_and_sorted(self) -> None:
        _write(self.root, "z.txt", b"world")
        _write(self.root, "sub/a.txt", b"hello")
        _write(self.root, "a.txt", b"")
        m = hash_tree(str(self.root))
        self.assertEqual([e.path for e in m.entries], ["a.txt", "sub/a.txt", "z.txt"])
        self.assertEqual(m.entries[0].sha256, EMPTY)
        self.assertEqual(m.entries[2].sha256, WORLD)

    def test_deterministic_across_creation_order(self) -> None:
        a = Path(tempfile.mkdtemp())
        b = Path(tempfile.mkdtemp())
        try:
            for rel in ("x/1", "y", "x/2"):
                _write(a, rel, rel.encode())
            for rel in ("x/2", "y", "x/1"):
                _write(b, rel, rel.encode())
            self.assertEqual(hash_tree(a), hash_tree(b))
        finally:
            import shutil
            shutil.rmtree(a)
            shutil.rmtree(b)

    def test_tree_digest_changes_with_content_and_name(self) -> None:
        _write(self.root, "f", b"hello")
        d1 = hash_tree(self.root).tree_digest
        _write(self.root, "f", b"world")
        d2 = hash_tree(self.root).tree_digest
        self.assertNotEqual(d1, d2)
        (self.root / "f").rename(self.root / "g")
        d3 = hash_tree(self.root).tree_digest
        self.assertNotEqual(d2, d3)

    def test_ignore_by_basename_glob(self) -> None:
        _write(self.root, "keep.py", b"hello")
        _write(self.root, "skip.pyc", b"x")
        _write(self.root, "pkg/mod.pyc", b"x")
        m = hash_tree(self.root, ignore_patterns=["*.pyc"])
        self.assertEqual([e.path for e in m.entries], ["keep.py"])

    def test_ignore_by_relative_path(self) -> None:
        _write(self.root, "build/out.bin", b"x")
        _write(self.root, "src/build/keep.bin", b"y")
        m = hash_tree(self.root, ignore_patterns=["build/*"])
        self.assertEqual([e.path for e in m.entries], ["src/build/keep.bin"])

    def test_ignored_directory_not_descended(self) -> None:
        _write(self.root, "cache/a", b"x")
        _write(self.root, "b", b"y")
        m = hash_tree(self.root, ignore_patterns=("cache",))
        self.assertEqual([e.path for e in m.entries], ["b"])

    def test_ignore_everything_gives_empty_manifest(self) -> None:
        _write(self.root, "a", b"x")
        m = hash_tree(self.root, ignore_patterns=["*"])
        self.assertEqual(m.entries, ())

    def test_ignore_does_not_change_other_digests(self) -> None:
        _write(self.root, "a", b"hello")
        _write(self.root, "junk", b"zzz")
        full = hash_tree(self.root)
        filtered = hash_tree(self.root, ignore_patterns=["junk"])
        self.assertEqual(filtered.entries, (FileDigest("a", HELLO, 5),))
        self.assertNotEqual(full.tree_digest, filtered.tree_digest)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_file_rejected(self) -> None:
        _write(self.root, "target", b"hello")
        try:
            os.symlink(self.root / "target", self.root / "link")
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic links.*link"):
            hash_tree(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_directory_rejected(self) -> None:
        (self.root / "real").mkdir()
        _write(self.root / "real", "f", b"x")
        try:
            os.symlink(self.root / "real", self.root / "alias", target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaisesRegex(ArtifactDigestError, "symbolic links.*alias"):
            hash_tree(self.root)

    @unittest.skipUnless(hasattr(os, "symlink"), "symlinks unsupported")
    def test_symlink_root_rejected(self) -> None:
        real = self.root / "real"
        real.mkdir()
        link = self.root / "rootlink"
        try:
            os.symlink(real, link, target_is_directory=True)
        except OSError:
            self.skipTest("cannot create symlink")
        with self.assertRaisesRegex(ArtifactDigestError, "must not be a symbolic link"):
            hash_tree(link)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "fifos unsupported")
    def test_special_file_rejected(self) -> None:
        try:
            os.mkfifo(self.root / "pipe")
        except OSError:
            self.skipTest("cannot create fifo")
        with self.assertRaisesRegex(ArtifactDigestError, "special file: pipe"):
            hash_tree(self.root)

    def test_missing_root(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "does not exist"):
            hash_tree(self.root / "missing")

    def test_root_is_file(self) -> None:
        _write(self.root, "f", b"x")
        with self.assertRaisesRegex(ArtifactDigestError, "not a directory"):
            hash_tree(self.root / "f")

    def test_invalid_root_type(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "root must be"):
            hash_tree(None)  # type: ignore[arg-type]

    def test_invalid_patterns(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "not a string"):
            hash_tree(self.root, ignore_patterns="*.pyc")
        for bad in ([""], ["   "], [3], [None]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ArtifactDigestError, "ignore pattern"):
                    hash_tree(self.root, ignore_patterns=bad)  # type: ignore[arg-type]

    def test_none_patterns_allowed(self) -> None:
        _write(self.root, "a", b"x")
        self.assertEqual(hash_tree(self.root, None), hash_tree(self.root, []))


class TestManifestValidation(unittest.TestCase):
    def test_tree_digest_must_match_entries(self) -> None:
        entries = (FileDigest("a", HELLO, 5),)
        with self.assertRaisesRegex(ArtifactDigestError, "does not match"):
            Manifest(entries=entries, tree_digest=EMPTY)

    def test_entries_must_be_sorted_and_unique(self) -> None:
        a = FileDigest("a", HELLO, 5)
        b = FileDigest("b", WORLD, 5)
        with self.assertRaisesRegex(ArtifactDigestError, "sorted"):
            Manifest((b, a), tree_digest_from_entries((a, b)))
        with self.assertRaisesRegex(ArtifactDigestError, "duplicate"):
            Manifest((a, a), tree_digest_from_entries((a, a)))

    def test_entries_must_be_tuple_of_filedigest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "tuple"):
            Manifest(entries=[], tree_digest=EMPTY)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ArtifactDigestError, "FileDigest"):
            Manifest(entries=("x",), tree_digest=EMPTY)  # type: ignore[arg-type]


class TestJson(_TmpCase):
    def test_round_trip(self) -> None:
        _write(self.root, "a.txt", b"hello")
        _write(self.root, "d/b.txt", b"world")
        m = hash_tree(self.root)
        text = manifest_to_json(m)
        self.assertEqual(manifest_from_json(text), m)

    def test_output_is_deterministic_and_sorted(self) -> None:
        _write(self.root, "b", b"x")
        _write(self.root, "a", b"y")
        text = manifest_to_json(hash_tree(self.root))
        self.assertEqual(text, manifest_to_json(hash_tree(self.root)))
        data = json.loads(text)
        self.assertEqual([f["path"] for f in data["files"]], ["a", "b"])
        self.assertEqual(data["version"], 1)
        self.assertTrue(text.endswith("\n"))

    def test_empty_manifest_json(self) -> None:
        text = manifest_to_json(hash_tree(self.root))
        self.assertEqual(manifest_from_json(text).entries, ())

    def test_serialise_rejects_non_manifest(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "Manifest"):
            manifest_to_json({"files": []})  # type: ignore[arg-type]

    def _doc(self, **overrides: object) -> str:
        base: dict = {
            "version": 1,
            "tree_digest": tree_digest_from_entries(()),
            "files": [],
        }
        base.update(overrides)
        return json.dumps(base)

    def test_parse_rejects_malformed(self) -> None:
        cases = {
            "not json": "{nope",
            "not object": "[]",
            "missing key": json.dumps({"version": 1, "files": []}),
            "extra key": self._doc(extra=1),
            "wrong version": self._doc(version=2),
            "bool version": self._doc(version=True),
            "files not list": self._doc(files={}),
            "record not object": self._doc(files=["x"]),
            "record extra key": self._doc(
                files=[{"path": "a", "sha256": HELLO, "size": 5, "x": 1}]
            ),
            "record bad sha": self._doc(files=[{"path": "a", "sha256": "zz", "size": 5}]),
            "record bad path": self._doc(files=[{"path": "../a", "sha256": HELLO, "size": 5}]),
            "record bad size": self._doc(files=[{"path": "a", "sha256": HELLO, "size": "5"}]),
            "bad tree digest": self._doc(tree_digest="0" * 64),
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ArtifactDigestError):
                    manifest_from_json(text)

    def test_parse_rejects_non_str(self) -> None:
        with self.assertRaisesRegex(ArtifactDigestError, "must be a str"):
            manifest_from_json(b"{}")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
