import unittest

from repo_ready.env_contract_checker_d25o6a_081 import (
    check_env,
    is_sensitive_name,
    parse_env_example,
    render_report,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://x.example # not comment" # type: url
DB_PASSWORD=changeme
APP_SECRET='s' # type: secret
NAME=plain
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "API_URL": "https://a.example",
    "DB_PASSWORD": "pw",
    "APP_SECRET": "abc",
    "NAME": "n",
}


class T(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["API_URL"].default, "https://x.example # not comment")
        self.assertEqual(s["API_URL"].type, "url")
        self.assertIsNone(s["NAME"].type)
        self.assertEqual(s["APP_SECRET"].default, "s")

    def test_valid(self):
        self.assertEqual(check_env(parse_env_example(EXAMPLE), GOOD), [])
        self.assertEqual(render_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["OTHER"] = "x"
        f = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual([(x.kind, x.key) for x in f], [("missing", "PORT"), ("extra", "OTHER")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope", APP_SECRET="")
        f = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual(sorted(x.key for x in f), ["API_URL", "APP_SECRET", "DEBUG", "PORT"])
        self.assertTrue(all(x.kind == "type_mismatch" for x in f))

    def test_masking(self):
        text = "TOKEN_X=a # type: int\nPLAIN=b # type: secret\nAPI_URL=u # type: url\n"
        env = {"TOKEN_X": "rawtoken", "PLAIN": "", "API_URL": "user:rawpw@bad"}
        out = render_report(check_env(parse_env_example(text), env))
        self.assertNotIn("rawtoken", out)
        self.assertNotIn("rawpw", out)
        self.assertIn("***", out)

    def test_sensitive_name(self):
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_malformed(self):
        for bad in ("NOEQUALS", "1A=x", "A=1 # type: float", 'A="x', "A=1\nA=2", 'A="x" y'):
            with self.assertRaises(ValueError, msg=bad):
                parse_env_example(bad)


if __name__ == "__main__":
    unittest.main()
