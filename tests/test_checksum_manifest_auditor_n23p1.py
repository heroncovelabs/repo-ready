import unittest

from repo_ready.checksum_manifest_auditor_n23p1 import (
    ManifestError,
    audit_manifest_text,
    parse_manifest,
)

A = "a" * 64
B = "b" * 64


def codes(text: str) -> list[tuple[int, str]]:
    return [(f.line, f.code) for f in audit_manifest_text(text)]


class TestParse(unittest.TestCase):
    def test_text_and_binary(self) -> None:
        es = parse_manifest(f"{A}  a.txt\n{B} *b.bin\n")
        self.assertEqual([e.path for e in es], ["a.txt", "b.bin"])
        self.assertEqual([e.binary for e in es], [False, True])
        self.assertEqual([e.line for e in es], [1, 2])

    def test_blank_and_comments(self) -> None:
        self.assertEqual(len(parse_manifest(f"# c\n\n{A}  a\n")), 1)

    def test_empty(self) -> None:
        self.assertEqual(parse_manifest(""), [])

    def test_path_with_spaces(self) -> None:
        self.assertEqual(parse_manifest(f"{A}  a b.txt")[0].path, "a b.txt")

    def test_malformed(self) -> None:
        for bad in ["nodigest", f"{A} x", f"{A}  ", f"{A}", f"{A}-a.txt"]:
            with self.assertRaises(ManifestError, msg=bad):
                parse_manifest(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(ManifestError):
            parse_manifest(None)  # type: ignore[arg-type]


class TestAudit(unittest.TestCase):
    def test_clean(self) -> None:
        self.assertEqual(codes(f"{A}  a\n{B}  d/b\n"), [])

    def test_bad_digest(self) -> None:
        for d in ["a" * 63, "a" * 65, "A" * 64, "g" * 64]:
            self.assertEqual(codes(f"{d}  a"), [(1, "bad-digest")], d)

    def test_duplicates(self) -> None:
        self.assertEqual(codes(f"{A}  a\n{B}  ./a\n{A}  d/../a"),
                         [(2, "duplicate-path"), (3, "duplicate-path")])

    def test_traversal(self) -> None:
        for p in ["../x", "a/../../x", "/etc/passwd", "C:/x", "a\\b", ".", "a/.."]:
            self.assertEqual(codes(f"{A}  {p}"), [(1, "path-traversal")], p)

    def test_inner_dotdot_ok(self) -> None:
        self.assertEqual(codes(f"{A}  a/../b"), [])

    def test_near_miss_names(self) -> None:
        self.assertEqual(codes(f"{A}  ..foo\n{B}  a..b"), [])

    def test_deterministic_order(self) -> None:
        out = audit_manifest_text(f"{'x' * 64}  ../a\n{A}  b\n{A}  b")
        self.assertEqual([(f.line, f.code) for f in out],
                         [(1, "bad-digest"), (1, "path-traversal"), (3, "duplicate-path")])
        self.assertEqual(out, audit_manifest_text(f"{'x' * 64}  ../a\n{A}  b\n{A}  b"))


if __name__ == "__main__":
    unittest.main()
