import unittest

from repo_ready.checksum_manifest_auditor_a23p1_d23m2_062 import (
    audit_manifest,
    path_problem,
)

A = "a" * 64
B = "b" * 64


def codes(text):
    return [i.code for i in audit_manifest(text).issues]


class TestAudit(unittest.TestCase):
    def test_happy(self):
        r = audit_manifest(f"{A}  a.txt\n\n{B} *dir/b.bin\r\n")
        self.assertTrue(r.ok)
        self.assertEqual(r.entries, ((A, "a.txt"), (B, "dir/b.bin")))

    def test_empty(self):
        self.assertTrue(audit_manifest("").ok)

    def test_bad_digest(self):
        self.assertEqual(codes("abc  x\n"), ["invalid-digest"])
        self.assertEqual(codes(f"{'A' * 64}  x\n"), ["invalid-digest"])
        self.assertEqual(codes(f"{'g' * 64}  x\n"), ["invalid-digest"])
        self.assertEqual(codes(f"{'a' * 65}  x\n"), ["invalid-digest"])

    def test_malformed(self):
        self.assertEqual(codes("justone\n"), ["malformed-line"])
        self.assertEqual(codes(f"{A}x\n"), ["malformed-line"])

    def test_duplicates(self):
        r = audit_manifest(f"{A}  a\n{B}  ./a\n{B}  b//../b\n")
        self.assertEqual([i.code for i in r.issues], ["duplicate-path", "path-traversal"])
        self.assertEqual(r.issues[0].line, 2)
        self.assertEqual(len(r.entries), 1)

    def test_traversal(self):
        for p in ["../x", "a/../../x", "/etc/passwd", "C:/x", "..\\x", "\\x", "a/.."]:
            self.assertIn(codes(f"{A}  {p}\n")[0], ("path-traversal", "absolute-path"), p)

    def test_near_miss_safe(self):
        self.assertTrue(audit_manifest(f"{A}  ..a/b..c/.hidden\n").ok)

    def test_empty_path(self):
        self.assertEqual(codes(f"{A}  \n"), ["empty-path"])
        self.assertEqual(codes(f"{A}  .\n"), ["empty-path"])

    def test_nul(self):
        self.assertEqual(path_problem("a\x00b"), "nul-in-path")

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            audit_manifest(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            path_problem(1)  # type: ignore[arg-type]

    def test_deterministic(self):
        t = f"x  y\n{A}  ../a\n"
        self.assertEqual(audit_manifest(t), audit_manifest(t))


if __name__ == "__main__":
    unittest.main()
