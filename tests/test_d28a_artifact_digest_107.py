import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from repo_ready.d28a_artifact_digest_107 import (
    DigestError,
    FileDigest,
    TreeDigest,
    combine_digests,
    digest_tree,
    parse_manifest_json,
    render_manifest_json,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TreeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, root: Path | None = None) -> None:
        path = (root or self.root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class TestDigestTree(TreeTestCase):
    def test_hashes_files_sorted_by_relative_posix_path(self) -> None:
        self.write("b.txt", b"bee")
        self.write("a/z.txt", b"zed")
        self.write("a/c.txt", b"")
        tree = digest_tree(self.root)
        self.assertEqual(
            tree.files,
            (
                FileDigest(path="a/c.txt", size=0, sha256=EMPTY_SHA),
                FileDigest(path="a/z.txt", size=3, sha256=sha(b"zed")),
                FileDigest(path="b.txt", size=3, sha256=sha(b"bee")),
            ),
        )
        self.assertEqual(tree.digest, combine_digests(tree.files))
        self.assertEqual(tree.total_size, 6)

    def test_tree_digest_matches_documented_format(self) -> None:
        self.write("x", b"1")
        expected = sha(f"x\0{1}\0{sha(b'1')}\n".encode())
        self.assertEqual(digest_tree(self.root).digest, expected)

    def test_empty_directory(self) -> None:
        (self.root / "empty").mkdir()
        tree = digest_tree(self.root)
        self.assertEqual(tree.files, ())
        self.assertEqual(tree.digest, EMPTY_SHA)
        self.assertEqual(tree.total_size, 0)

    def test_accepts_str_root(self) -> None:
        self.write("f", b"data")
        self.assertEqual(digest_tree(str(self.root)), digest_tree(self.root))

    def test_independent_of_root_location_and_creation_order(self) -> None:
        other_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(other_tmp.cleanup)
        other = Path(other_tmp.name)
        for rel, data in (("a", b"1"), ("d/b", b"2"), ("d/c", b"3")):
            self.write(rel, data)
        for rel, data in (("d/c", b"3"), ("d/b", b"2"), ("a", b"1")):
            self.write(rel, data, root=other)
        os.utime(other / "a", (0, 0))
        self.assertEqual(digest_tree(self.root), digest_tree(other))

    def test_content_and_rename_change_digest(self) -> None:
        self.write("f", b"one")
        before = digest_tree(self.root).digest
        self.write("f", b"two")
        edited = digest_tree(self.root).digest
        (self.root / "f").rename(self.root / "g")
        renamed = digest_tree(self.root).digest
        self.assertEqual(len({before, edited, renamed}), 3)

    def test_large_file_spans_multiple_chunks(self) -> None:
        data = bytes(range(256)) * 1024
        self.write("big.bin", data)
        (entry,) = digest_tree(self.root).files
        self.assertEqual((entry.size, entry.sha256), (len(data), sha(data)))

    def test_ignore_by_name_and_relative_path(self) -> None:
        self.write("keep.py", b"k")
        self.write("drop.pyc", b"d")
        self.write("pkg/mod.pyc", b"d")
        self.write("pkg/mod.py", b"m")
        self.write("docs/a.md", b"a")
        tree = digest_tree(self.root, ignore=["*.pyc", "docs/*"])
        self.assertEqual([f.path for f in tree.files], ["keep.py", "pkg/mod.py"])

    def test_ignored_directory_is_pruned(self) -> None:
        self.write(".git/HEAD", b"ref")
        self.write("src/main.py", b"m")
        os.symlink("missing", self.root / ".git" / "dangling")
        tree = digest_tree(self.root, ignore=(".git",))
        self.assertEqual([f.path for f in tree.files], ["src/main.py"])

    def test_ignore_is_case_sensitive_and_accepts_generator(self) -> None:
        self.write("README", b"r")
        self.write("readme", b"r")
        tree = digest_tree(self.root, ignore=(p for p in ["readme"]))
        self.assertEqual([f.path for f in tree.files], ["README"])

    def test_ignore_everything_gives_empty_tree(self) -> None:
        self.write("a", b"1")
        self.assertEqual(digest_tree(self.root, ignore=["*"]).files, ())

    def test_ignore_is_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            digest_tree(self.root, ["*"])  # type: ignore[misc]

    def test_rejects_symlinked_file(self) -> None:
        self.write("real", b"r")
        os.symlink(self.root / "real", self.root / "link")
        with self.assertRaisesRegex(DigestError, "symbolic links are not supported: link"):
            digest_tree(self.root)

    def test_rejects_nested_symlinked_directory(self) -> None:
        self.write("a/real/f", b"r")
        os.symlink(self.root / "a" / "real", self.root / "a" / "alias")
        with self.assertRaisesRegex(DigestError, "a/alias"):
            digest_tree(self.root)

    def test_rejects_symlinked_root(self) -> None:
        (self.root / "real").mkdir()
        os.symlink(self.root / "real", self.root / "alias")
        with self.assertRaisesRegex(DigestError, "root is a symbolic link"):
            digest_tree(self.root / "alias")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires mkfifo")
    def test_rejects_special_files(self) -> None:
        os.mkfifo(self.root / "pipe")
        with self.assertRaisesRegex(DigestError, "unsupported file type: pipe"):
            digest_tree(self.root)

    def test_invalid_roots(self) -> None:
        self.write("file", b"x")
        cases = {
            "": "must not be empty",
            str(self.root / "missing"): "not a directory",
            str(self.root / "file"): "not a directory",
        }
        for root, message in cases.items():
            with self.subTest(root=root), self.assertRaisesRegex(DigestError, message):
                digest_tree(root)
        for root in (None, 3, b"/tmp"):
            with self.subTest(root=root), self.assertRaisesRegex(DigestError, "root must be"):
                digest_tree(root)  # type: ignore[arg-type]

    def test_invalid_ignore(self) -> None:
        for ignore in ("*.pyc", b"*.pyc"):
            with self.subTest(ignore=ignore), self.assertRaisesRegex(DigestError, "single string"):
                digest_tree(self.root, ignore=ignore)  # type: ignore[arg-type]
        with self.assertRaisesRegex(DigestError, "must be iterable"):
            digest_tree(self.root, ignore=5)  # type: ignore[arg-type]
        for ignore in ([""], ["  "], [None], ["ok", 3]):
            with self.subTest(ignore=ignore), self.assertRaisesRegex(DigestError, "non-empty strings"):
                digest_tree(self.root, ignore=ignore)  # type: ignore[arg-type]

    def test_results_are_frozen(self) -> None:
        self.write("a", b"1")
        tree = digest_tree(self.root)
        with self.assertRaises(FrozenInstanceError):
            tree.digest = "x"  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            tree.files[0].size = 2  # type: ignore[misc]

    def test_does_not_modify_tree(self) -> None:
        self.write("a/b", b"1")
        before = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        digest_tree(self.root)
        after = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        self.assertEqual(before, after)


class TestCombineDigests(unittest.TestCase):
    def test_order_independent(self) -> None:
        files = [FileDigest("b", 1, sha(b"b")), FileDigest("a", 1, sha(b"a"))]
        self.assertEqual(combine_digests(files), combine_digests(reversed(files)))

    def test_empty(self) -> None:
        self.assertEqual(combine_digests([]), EMPTY_SHA)


class TestManifestJson(TreeTestCase):
    def manifest(self) -> dict:
        self.write("b", b"2")
        self.write("a/x", b"1")
        return json.loads(render_manifest_json(digest_tree(self.root)))

    def test_renders_stable_json(self) -> None:
        self.write("a", b"1")
        tree = digest_tree(self.root)
        self.assertEqual(
            render_manifest_json(tree),
            "{\n"
            '  "algorithm": "sha256",\n'
            f'  "digest": "{tree.digest}",\n'
            '  "files": [\n'
            "    {\n"
            '      "path": "a",\n'
            f'      "sha256": "{sha(b"1")}",\n'
            '      "size": 1\n'
            "    }\n"
            "  ],\n"
            '  "version": 1\n'
            "}\n",
        )

    def test_renders_empty_tree(self) -> None:
        data = json.loads(render_manifest_json(digest_tree(self.root)))
        self.assertEqual(data, {"algorithm": "sha256", "digest": EMPTY_SHA, "files": [], "version": 1})

    def test_render_rejects_non_tree(self) -> None:
        with self.assertRaisesRegex(DigestError, "expected a TreeDigest, got dict"):
            render_manifest_json({})  # type: ignore[arg-type]

    def test_round_trip(self) -> None:
        self.write("dir/ü.txt", "ü".encode())
        self.write("z", b"")
        tree = digest_tree(self.root)
        text = render_manifest_json(tree)
        self.assertIn("ü.txt", text)
        self.assertEqual(parse_manifest_json(text), tree)

    def test_parse_sorts_records(self) -> None:
        data = self.manifest()
        data["files"].reverse()
        tree = parse_manifest_json(json.dumps(data))
        self.assertEqual([f.path for f in tree.files], ["a/x", "b"])

    def test_parse_rejects_malformed_documents(self) -> None:
        cases = {
            "not json": "not valid JSON",
            "[]": "must be a JSON object",
            "3": "must be a JSON object",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(DigestError, message):
                parse_manifest_json(text)
        with self.assertRaisesRegex(DigestError, "must be a str"):
            parse_manifest_json(b"{}")  # type: ignore[arg-type]

    def test_parse_rejects_bad_header_fields(self) -> None:
        cases = [
            ("version", 2, "unsupported manifest version"),
            ("version", True, "unsupported manifest version"),
            ("algorithm", "md5", "unsupported manifest algorithm"),
            ("digest", "ABC", "digest must be 64"),
            ("digest", None, "digest must be 64"),
            ("files", {}, "files must be a list"),
        ]
        for key, value, message in cases:
            data = self.manifest()
            data[key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(DigestError, message):
                parse_manifest_json(json.dumps(data))

    def test_parse_rejects_malformed_records(self) -> None:
        good = {"path": "a", "size": 1, "sha256": sha(b"1")}
        cases = [
            ("record", "must be an object"),
            ({**good, "path": ""}, r"files\[0\]\.path"),
            ({**good, "path": "/abs"}, r"files\[0\]\.path"),
            ({**good, "path": "a/../b"}, r"files\[0\]\.path"),
            ({**good, "path": "a//b"}, r"files\[0\]\.path"),
            ({**good, "path": "a\\b"}, r"files\[0\]\.path"),
            ({**good, "path": 7}, r"files\[0\]\.path"),
            ({**good, "size": -1}, r"files\[0\]\.size"),
            ({**good, "size": 1.5}, r"files\[0\]\.size"),
            ({**good, "size": False}, r"files\[0\]\.size"),
            ({**good, "sha256": "f" * 63}, r"files\[0\]\.sha256"),
            ({k: v for k, v in good.items() if k != "sha256"}, r"files\[0\]\.sha256"),
        ]
        for record, message in cases:
            data = {"version": 1, "algorithm": "sha256", "digest": EMPTY_SHA, "files": [record]}
            with self.subTest(record=record), self.assertRaisesRegex(DigestError, message):
                parse_manifest_json(json.dumps(data))

    def test_parse_rejects_duplicate_paths(self) -> None:
        data = self.manifest()
        data["files"].append(dict(data["files"][0]))
        with self.assertRaisesRegex(DigestError, "duplicate path in manifest: 'a/x'"):
            parse_manifest_json(json.dumps(data))

    def test_parse_rejects_digest_mismatch(self) -> None:
        data = self.manifest()
        data["files"][0]["size"] += 1
        with self.assertRaisesRegex(DigestError, "does not match"):
            parse_manifest_json(json.dumps(data))

    def test_parsed_tree_type(self) -> None:
        self.assertIsInstance(parse_manifest_json(json.dumps(self.manifest())), TreeDigest)


if __name__ == "__main__":
    unittest.main()
