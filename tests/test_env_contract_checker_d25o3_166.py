import unittest

from repo_ready.env_contract_checker_d25o3_166 import (
    check_env_example,
    format_report,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://x.test/a # b" # type: url
DB_PASSWORD=changeme
SESSION=abc # type: secret
NAME='hello world'
CACHE=1 # optional
"""

GOOD = {
    "PORT": "80", "DEBUG": "true", "API_URL": "https://a.test",
    "DB_PASSWORD": "pw", "SESSION": "s", "NAME": "n",
}


class T(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["API_URL"].type, "url")
        self.assertEqual(s["SESSION"].type, "secret")
        self.assertEqual(s["NAME"].type, "str")
        self.assertTrue(s["CACHE"].optional)

    def test_valid(self):
        self.assertEqual(check_env_example(EXAMPLE, GOOD), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_and_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["EXTRA"] = "x"
        env["OTHER_TOKEN"] = "rawtok"
        d = check_env_example(EXAMPLE, env)
        self.assertEqual([(x.kind, x.key) for x in d],
                         [("missing", "PORT"), ("extra", "EXTRA"), ("extra", "OTHER_TOKEN")])
        self.assertNotIn("rawtok", format_report(d))

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        d = check_env_example(EXAMPLE, env)
        self.assertEqual({x.key for x in d}, {"PORT", "DEBUG", "API_URL"})
        self.assertIn("'abc'", format_report(d))

    def test_secret_masking(self):
        env = dict(GOOD, SESSION="", DB_PASSWORD=123)
        text = format_report(check_env_example(EXAMPLE, env))
        self.assertIn("SESSION", text)
        self.assertIn("***", text)
        self.assertNotIn("123", text)

    def test_secret_type_mismatch_masked(self):
        ex = "NAME=x # type: secret\nCOUNT=1 # type: int\n"
        d = check_env_example(ex, {"NAME": "", "COUNT": "zzz"})
        self.assertEqual(len(d), 2)
        ex2 = "PLAIN=1 # type: int\n"
        self.assertNotIn("***", format_report(check_env_example(ex2, {"PLAIN": "q"})))

    def test_malformed(self):
        for bad in ("NOEQUALS", "1A=x", "A=b # type: wat", "A='x", "A=1\nA=2"):
            with self.assertRaises(ValueError):
                parse_env_example(bad)


if __name__ == "__main__":
    unittest.main()
