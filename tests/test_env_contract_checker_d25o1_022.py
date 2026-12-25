import unittest

from repo_ready.env_contract_checker_d25o1_022 import (
    MASK,
    check_environment,
    check_text,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
PORT=8080  # type: int
DEBUG=false # type: bool
SITE_URL="https://example.com/a#b" # type: url
API_SECRET= # type: secret
DB_PASSWORD=changeme
NAME='my app'
# type: int
# optional
RETRIES=3
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "SITE_URL": "https://x.io",
    "API_SECRET": "s3cr3t",
    "DB_PASSWORD": "hunter2",
    "NAME": "n",
}


class ParseTests(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(list(s)[:2], ["PORT", "DEBUG"])
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["SITE_URL"].example, "https://example.com/a#b")
        self.assertEqual(s["NAME"].example, "my app")
        self.assertEqual(s["API_SECRET"].type, "secret")
        self.assertTrue(s["DB_PASSWORD"].sensitive)
        self.assertEqual(s["RETRIES"].type, "int")
        self.assertFalse(s["RETRIES"].required)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            parse_env_example("not a pair")
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float")


class CheckTests(unittest.TestCase):
    def test_valid(self):
        r = check_text(EXAMPLE, GOOD)
        self.assertTrue(r.ok)
        self.assertIn("OK", r.format())

    def test_missing_and_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["STRIPE_TOKEN"] = "tok_live_abc"
        env["OTHER"] = "plain"
        r = check_text(EXAMPLE, env)
        self.assertEqual([i.key for i in r.of_kind("missing")], ["PORT"])
        self.assertEqual([i.key for i in r.of_kind("extra")], ["OTHER", "STRIPE_TOKEN"])
        self.assertNotIn("tok_live_abc", r.format())
        self.assertNotIn("plain", r.format())

    def test_optional_may_be_absent(self):
        self.assertTrue(check_text(EXAMPLE, GOOD).ok)

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", SITE_URL="nope", RETRIES="x")
        r = check_text(EXAMPLE, env)
        self.assertEqual(
            sorted(i.key for i in r.of_kind("type")),
            ["DEBUG", "PORT", "RETRIES", "SITE_URL"],
        )
        self.assertIn("'abc'", r.format())

    def test_secret_masking(self):
        specs = parse_env_example(
            "DB_PASSWORD=1 # type: int\nAPI_KEY=a # type: secret\nZ=1 # type: int"
        )
        env = {"DB_PASSWORD": "rawpw", "API_KEY": " ", "Z": "rawz", "MY_TOKEN": "rawtok"}
        out = check_environment(specs, env).format()
        self.assertNotIn("rawpw", out)
        self.assertNotIn("rawtok", out)
        self.assertIn(MASK, out)
        self.assertIn("rawz", out)
        self.assertEqual(mask_value("abc"), MASK)

    def test_empty_secret_rejected(self):
        r = check_text(EXAMPLE, dict(GOOD, API_SECRET="  "))
        self.assertEqual([i.key for i in r.of_kind("type")], ["API_SECRET"])

    def test_deterministic(self):
        env = {"B": "1", "A": "2"}
        self.assertEqual(check_text("", env).format(), check_text("", env).format())


if __name__ == "__main__":
    unittest.main()
