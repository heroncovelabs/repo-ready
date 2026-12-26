import unittest

from repo_ready.env_contract_checker_d26o8b_130 import (
    MASK,
    check_env_text,
    is_sensitive,
    parse_env_example,
    render_issues,
)

EXAMPLE = """\
# comment line
PORT=8080  # type: int
DEBUG=false # type: bool
# type: url
API_URL="https://example.com/a # b"
DB_PASSWORD=changeme
export NAME='hello world'
SIGNING=abc # type: secret
LOG_LEVEL=info # optional
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "API_URL": "https://x.io",
    "DB_PASSWORD": "pw",
    "NAME": "n",
    "SIGNING": "s",
}


class ParseTests(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["DEBUG"].type, "bool")
        self.assertEqual(s["API_URL"].type, "url")
        self.assertEqual(s["API_URL"].default, "https://example.com/a # b")
        self.assertEqual(s["NAME"].default, "hello world")
        self.assertEqual(s["SIGNING"].type, "secret")
        self.assertEqual(s["DB_PASSWORD"].type, "str")
        self.assertTrue(s["DB_PASSWORD"].sensitive)
        self.assertFalse(s["LOG_LEVEL"].required)
        self.assertNotIn("comment", s)

    def test_unknown_type(self):
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")


class CheckTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check_env_text(EXAMPLE, GOOD), [])

    def test_missing_and_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["EXTRA"] = "1"
        issues = check_env_text(EXAMPLE, env)
        self.assertEqual([(i.kind, i.key) for i in issues], [("missing", "PORT"), ("extra", "EXTRA")])

    def test_optional_may_be_absent(self):
        self.assertEqual(check_env_text(EXAMPLE, GOOD), [])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        issues = check_env_text(EXAMPLE, env)
        self.assertEqual([i.key for i in issues], ["API_URL", "DEBUG", "PORT"])
        self.assertTrue(all(i.kind == "type_mismatch" for i in issues))
        self.assertIn("'abc'", issues[2].message)

    def test_masking(self):
        env = dict(GOOD, SIGNING="", DB_PASSWORD="hunter2", API_URL="bad")
        text = "TOKEN_X=1 # type: int\n" + EXAMPLE
        env["TOKEN_X"] = "rawsecret99"
        issues = check_env_text(text, env)
        out = render_issues(issues)
        self.assertNotIn("rawsecret99", out)
        self.assertNotIn("hunter2", out)
        self.assertIn(MASK, out)
        env["UNKNOWN_SECRET"] = "leak-me"
        out = render_issues(check_env_text(text, env))
        self.assertNotIn("leak-me", out)

    def test_sensitive_names(self):
        self.assertTrue(is_sensitive("aws_secret_access_key"))
        self.assertFalse(is_sensitive("PORT"))

    def test_deterministic(self):
        env = {"Z": "1", "A": "1"}
        self.assertEqual(check_env_text(EXAMPLE, env), check_env_text(EXAMPLE, dict(reversed(env.items()))))


if __name__ == "__main__":
    unittest.main()
