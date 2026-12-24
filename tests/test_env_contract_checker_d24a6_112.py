import unittest

from repo_ready.env_contract_checker_d24a6_112 import (
    MASK,
    check_env,
    check_text,
    format_report,
    is_sensitive,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a # b" # type: url
API_TOKEN= # type: secret
DB_PASSWORD=changeme
NAME='x y'
EMPTY_OK= # optional
"""


class TestParse(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["PORT"].default, "8080")
        self.assertEqual(s["HOME_URL"].default, "https://example.com/a # b")
        self.assertEqual(s["NAME"].default, "x y")
        self.assertEqual(s["API_TOKEN"].type, "secret")
        self.assertFalse(s["EMPTY_OK"].required)
        self.assertTrue(s["PORT"].required)

    def test_errors(self):
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: nope")
        with self.assertRaises(ValueError):
            parse_env_example("not valid")
        with self.assertRaises(ValueError):
            parse_env_example("A=1\nA=2")


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)
        self.good = {
            "PORT": "80",
            "DEBUG": "true",
            "HOME_URL": "http://h.io",
            "API_TOKEN": "tok",
            "DB_PASSWORD": "pw",
            "NAME": "n",
        }

    def test_valid(self):
        self.assertEqual(check_env(self.spec, self.good), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_missing_and_extra(self):
        env = dict(self.good)
        del env["PORT"]
        env["ZED"] = "1"
        env["ALPHA"] = "1"
        issues = check_env(self.spec, env)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [("missing", "PORT"), ("extra", "ALPHA"), ("extra", "ZED")],
        )

    def test_type_errors(self):
        env = dict(self.good, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        kinds = {i.key: i.kind for i in check_env(self.spec, env)}
        self.assertEqual(kinds, {"PORT": "type", "DEBUG": "type", "HOME_URL": "type"})

    def test_secret_masking(self):
        env = dict(self.good, API_TOKEN="", DB_PASSWORD="hunter2", EXTRA_SECRET="zzz9")
        env["PORT"] = "bad"
        out = format_report(check_env(self.spec, env))
        self.assertNotIn("hunter2", out)
        self.assertNotIn("zzz9", out)
        self.assertIn("'bad'", out)
        self.assertIn(MASK, out)

    def test_secret_type_error_masked(self):
        out = check_text("K=1 # type: secret", {"K": ""})
        self.assertIn(MASK, out)

    def test_sensitive_named_int(self):
        out = check_text("MY_TOKEN_ID=1 # type: int", {"MY_TOKEN_ID": "rawvalue"})
        self.assertIn("MY_TOKEN_ID", out)
        self.assertNotIn("rawvalue", out)

    def test_is_sensitive(self):
        self.assertTrue(is_sensitive("DB_PASSWORD"))
        self.assertTrue(is_sensitive("X", "secret"))
        self.assertFalse(is_sensitive("PORT"))

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_text(EXAMPLE, env), check_text(EXAMPLE, env))


if __name__ == "__main__":
    unittest.main()
