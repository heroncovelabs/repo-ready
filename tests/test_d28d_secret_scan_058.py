import unittest

from repo_ready.d28d_secret_scan_058 import (
    LineFinding,
    TokenRule,
    redact,
    scan_lines,
    shannon_entropy,
)

TOK = "ghp_aB3dE5gH7jK9mN1pQ3sT5v"
RULE = TokenRule("gh", "ghp_", 20, 3.0)


class ScanTests(unittest.TestCase):
    def test_entropy(self):
        self.assertEqual(shannon_entropy(""), 0.0)
        self.assertAlmostEqual(shannon_entropy("ab"), 1.0)

    def test_redact(self):
        self.assertEqual(redact("abcdefgh"), "ab********")
        self.assertEqual(redact("abc"), "********")

    def test_finding(self):
        res = scan_lines(["x", f"key={TOK}"], [RULE])
        self.assertEqual(res, [LineFinding(2, "gh", "key=ghp_aB********")])
        self.assertNotIn(TOK, res[0].redacted_line)

    def test_empty(self):
        self.assertEqual(scan_lines([], [RULE]), [])
        self.assertEqual(scan_lines(["a"], []), [])

    def test_allowlist(self):
        self.assertEqual(scan_lines([TOK], [RULE], [TOK]), [])

    def test_boundaries(self):
        self.assertEqual(scan_lines(["ghp_aaaaaaaaaaaaaaaaaaaa"], [RULE]), [])
        self.assertEqual(scan_lines(["ghp_a1"], [RULE]), [])

    def test_ordering(self):
        r2 = TokenRule("a", "ghp_", 20, 3.0)
        res = scan_lines([TOK, TOK], [RULE, r2])
        self.assertEqual([(f.line, f.rule) for f in res], [(1, "a"), (1, "gh"), (2, "a"), (2, "gh")])

    def test_invalid(self):
        with self.assertRaises(TypeError):
            scan_lines("abc", [RULE])
        with self.assertRaises(TypeError):
            scan_lines([1], [RULE])
        with self.assertRaises(TypeError):
            scan_lines(["a"], ["x"])
        with self.assertRaises(TypeError):
            scan_lines(["a"], [RULE], [1])
        with self.assertRaises(ValueError):
            scan_lines(["a"], [TokenRule(" ", "p")])
        with self.assertRaises(ValueError):
            scan_lines(["a"], [TokenRule("n", "")])
        with self.assertRaises(ValueError):
            scan_lines(["a"], [TokenRule("n", "p", 0)])
        with self.assertRaises(ValueError):
            scan_lines(["a"], [TokenRule("n", "p", 5, -1.0)])


if __name__ == "__main__":
    unittest.main()
