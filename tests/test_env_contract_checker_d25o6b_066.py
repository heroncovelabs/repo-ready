import unittest

from repo_ready.env_contract_checker_d25o6b_066 import (
    MASK,
    check_text,
    format_report,
    parse_env_example,
)

EXAMPLE = """
# comment
PORT= # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a" # type: url
API_TOKEN= # type: secret
DB_PASSWORD=
NAME='x # y'
"""

VALID = {"PORT": "80", "API_TOKEN": "t", "DB_PASSWORD": "p", "HOME_URL": "http://h.io"}


class TestEnvContract(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertTrue(s["PORT"].required)
        self.assertFalse(s["DEBUG"].required)
        self.assertEqual(s["NAME"].default, "x # y")
        self.assertEqual(s["HOME_URL"].type, "url")
        self.assertTrue(s["API_TOKEN"].secret)
        self.assertTrue(s["DB_PASSWORD"].secret)

    def test_valid(self):
        self.assertEqual(check_text(EXAMPLE, VALID), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_missing_and_extra(self):
        issues = check_text(EXAMPLE, {"PORT": "1", "ZZ": "v"})
        kinds = [(i.kind, i.key) for i in issues]
        self.assertIn(("missing", "API_TOKEN"), kinds)
        self.assertIn(("missing", "DB_PASSWORD"), kinds)
        self.assertIn(("extra", "ZZ"), kinds)

    def test_type_errors(self):
        env = dict(VALID, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        bad = {i.key for i in check_text(EXAMPLE, env) if i.kind == "type_mismatch"}
        self.assertEqual(bad, {"PORT", "DEBUG", "HOME_URL"})

    def test_masking(self):
        text = format_report(
            check_text(
                "API_TOKEN= # type: int\n",
                {"API_TOKEN": "rawtok", "X_SECRET": "rawvalue1"},
            )
        )
        self.assertNotIn("rawtok", text)
        self.assertNotIn("rawvalue1", text)
        self.assertIn(MASK, text)

    def test_secret_type_mismatch_masked(self):
        text = format_report(check_text("K= # type: secret\n", {"K": "  "}))
        self.assertIn("type_mismatch", text)

    def test_deterministic(self):
        env = {"B": "1", "A": "2"}
        self.assertEqual(check_text(EXAMPLE, env), check_text(EXAMPLE, env))


if __name__ == "__main__":
    unittest.main()
