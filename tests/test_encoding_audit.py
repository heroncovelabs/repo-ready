import os
import tempfile
import unittest

from repo_ready.encoding_audit import audit_text_encoding


class TestEncodingAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, rel: str, data: bytes) -> None:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)

    def test_clean_tree_is_ok(self) -> None:
        self._write("a.py", b"x = 1\n")
        self._write("b.md", b"# title\n\ntext\n")
        result = audit_text_encoding(self.root)
        self.assertTrue(result["ok"])
        self.assertEqual(result["files_scanned"], 2)
        self.assertEqual(result["non_utf8"], [])
        self.assertEqual(result["bom"], [])
        self.assertEqual(result["mixed_line_endings"], [])
        self.assertEqual(result["missing_trailing_newline"], [])

    def test_non_utf8_flagged(self) -> None:
        self._write("bad.py", b"x = '\xff\xfe'\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["non_utf8"], ["bad.py"])
        self.assertFalse(result["ok"])

    def test_utf8_multibyte_not_flagged(self) -> None:
        self._write("u.md", "héllo wörld ✓\n".encode("utf-8"))
        result = audit_text_encoding(self.root)
        self.assertEqual(result["non_utf8"], [])
        self.assertTrue(result["ok"])

    def test_bom_flagged_but_valid_utf8(self) -> None:
        self._write("bom.json", b"\xef\xbb\xbf{}\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["bom"], ["bom.json"])
        self.assertEqual(result["non_utf8"], [])
        self.assertFalse(result["ok"])

    def test_bom_not_at_start_is_not_flagged(self) -> None:
        self._write("m.py", b"x = 1\n\xef\xbb\xbf\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["bom"], [])

    def test_mixed_line_endings_flagged(self) -> None:
        self._write("mix.go", b"a\r\nb\nc\r\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["mixed_line_endings"], ["mix.go"])
        self.assertFalse(result["ok"])

    def test_pure_crlf_not_mixed(self) -> None:
        self._write("win.ts", b"a\r\nb\r\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["mixed_line_endings"], [])
        self.assertTrue(result["ok"])

    def test_pure_lf_not_mixed(self) -> None:
        self._write("unix.ts", b"a\nb\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["mixed_line_endings"], [])

    def test_missing_trailing_newline_flagged(self) -> None:
        self._write("t.py", b"x = 1")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["missing_trailing_newline"], ["t.py"])
        self.assertFalse(result["ok"])

    def test_crlf_end_is_trailing_newline(self) -> None:
        self._write("c.py", b"x = 1\r\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["missing_trailing_newline"], [])

    def test_empty_file_not_flagged(self) -> None:
        self._write("empty.py", b"")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["missing_trailing_newline"], [])
        self.assertEqual(result["files_scanned"], 1)
        self.assertTrue(result["ok"])

    def test_extension_filter(self) -> None:
        self._write("skip.txt", b"\xff no newline")
        self._write("keep.py", b"x")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["missing_trailing_newline"], ["keep.py"])
        self.assertEqual(result["non_utf8"], [])

    def test_custom_extensions(self) -> None:
        self._write("skip.py", b"x")
        self._write("take.txt", b"\xff\n")
        result = audit_text_encoding(self.root, extensions=(".txt",))
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["non_utf8"], ["take.txt"])

    def test_nested_paths_are_posix_relative_and_sorted(self) -> None:
        self._write("z/b.py", b"x")
        self._write("a/c.py", b"x")
        self._write("a/b.py", b"x")
        result = audit_text_encoding(self.root)
        self.assertEqual(
            result["missing_trailing_newline"],
            ["a/b.py", "a/c.py", "z/b.py"],
        )

    def test_git_dir_skipped(self) -> None:
        self._write(".git/hook.py", b"x")
        self._write("ok.py", b"x = 1\n")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["files_scanned"], 1)
        self.assertEqual(result["missing_trailing_newline"], [])

    def test_empty_root_is_ok(self) -> None:
        result = audit_text_encoding(self.root)
        self.assertEqual(result["files_scanned"], 0)
        self.assertTrue(result["ok"])

    def test_multiple_issues_same_file(self) -> None:
        self._write("many.py", b"\xef\xbb\xbfa\r\nb\nc")
        result = audit_text_encoding(self.root)
        self.assertEqual(result["bom"], ["many.py"])
        self.assertEqual(result["mixed_line_endings"], ["many.py"])
        self.assertEqual(result["missing_trailing_newline"], ["many.py"])
        self.assertEqual(result["non_utf8"], [])


if __name__ == "__main__":
    unittest.main()
