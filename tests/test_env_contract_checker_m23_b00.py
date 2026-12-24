import unittest

from repo_ready.env_contract_checker_m23_b00 import (
    EXTRA,
    MISSING,
    TYPE_MISMATCH,
    check_text,
    mask,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080 # type: int
DEBUG=false # type: bool
# type: url
API_URL=
DB_PASSWORD="" # type: secret
NAME='my app'
"""


class ParseTests(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertFalse(s["PORT"].required)
        self.assertEqual(s["API_URL"].type, "url")
        self.assertTrue(s["API_URL"].required)
        self.assertTrue(s["DB_PASSWORD"].sensitive)
        self.assertEqual(s["NAME"].default, "my app")

    def test_unknown_type(self):
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")


class CheckTests(unittest.TestCase):
    def good(self):
        return {"API_URL": "https://x.io", "DB_PASSWORD": "pw"}

    def test_valid(self):
        r = check_text(EXAMPLE, self.good())
        self.assertTrue(r.ok)
        self.assertEqual(r.render(), "env contract: ok")

    def test_missing(self):
        r = check_text(EXAMPLE, {})
        self.assertEqual(
            [(f.kind, f.key) for f in r.findings],
            [(MISSING, "API_URL"), (MISSING, "DB_PASSWORD")],
        )

    def test_extra_masked(self):
        env = dict(self.good(), STRIPE_TOKEN="tok-raw", OTHER="v")
        r = check_text(EXAMPLE, env)
        out = r.render()
        self.assertEqual({f.key for f in r.findings if f.kind == EXTRA},
                         {"OTHER", "STRIPE_TOKEN"})
        self.assertNotIn("tok-raw", out)

    def test_type_errors(self):
        env = dict(self.good(), PORT="abc", DEBUG="maybe", API_URL="nope")
        r = check_text(EXAMPLE, env)
        self.assertEqual(
            {f.key for f in r.findings if f.kind == TYPE_MISMATCH},
            {"PORT", "DEBUG", "API_URL"},
        )

    def test_secret_type_mismatch_masked(self):
        out = check_text("APP_TOKEN=x # type: int\n", {"APP_TOKEN": "hunter2"}).render()
        self.assertNotIn("hunter2", out)
        self.assertIn(mask("hunter2"), out)

    def test_secret_annotation_masked(self):
        out = check_text("K=1 # type: secret\nOTHER=\n", {"K": "s3cret", "OTHER": "x", "ZZ": "y"}).render()
        self.assertNotIn("s3cret", out)

    def test_deterministic(self):
        a = check_text(EXAMPLE, {"Z": "1", "A": "2"}).render()
        b = check_text(EXAMPLE, {"A": "2", "Z": "1"}).render()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
