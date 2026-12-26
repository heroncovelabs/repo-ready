import unittest

from repo_ready.env_contract_checker_d26o8a_118 import (
    MASK,
    check_env_example,
    format_report,
    parse_env_example,
)

EXAMPLE = """
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a # b" # type: url
API_TOKEN=changeme
DB_PASS='x' # type: secret
NOTE=hello # just a comment
OPT=1 # type: int, optional
"""

GOOD = {
    "PORT": "80", "DEBUG": "true", "HOME_URL": "http://h.io",
    "API_TOKEN": "t", "DB_PASS": "p", "NOTE": "n",
}


class TestChecker(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["HOME_URL"].default, "https://example.com/a # b")
        self.assertEqual(s["DB_PASS"].default, "x")
        self.assertIsNone(s["NOTE"].type)
        self.assertFalse(s["OPT"].required)

    def test_valid(self):
        self.assertEqual(check_env_example(EXAMPLE, GOOD), [])
        self.assertTrue(format_report([]).startswith("OK"))

    def test_missing_extra(self):
        env = dict(GOOD, ZED="1")
        del env["PORT"]
        f = check_env_example(EXAMPLE, env)
        self.assertEqual([(x.kind, x.key) for x in f], [("missing", "PORT"), ("extra", "ZED")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        f = check_env_example(EXAMPLE, env)
        self.assertEqual([x.key for x in f], ["DEBUG", "HOME_URL", "PORT"])
        self.assertIn("'abc'", format_report(f))

    def test_secret_masking(self):
        env = dict(GOOD, API_TOKEN="", DB_PASS="")
        env["PORT"] = "p"
        txt = "top-secret-raw"
        spec = "A_SECRET=x # type: int\nU=http://a # type: url\nDB_PASS=1 # type: secret\n"
        f = check_env_example(spec, {"A_SECRET": txt, "U": "x://u:" + txt + "@h", "DB_PASS": ""})
        out = format_report(f)
        self.assertNotIn(txt, out)
        self.assertIn(MASK, out)
        f = check_env_example("U=http://a # type: url\n", {"U": "u:" + txt + "@h"})
        self.assertNotIn(txt, format_report(f))
        self.assertIn(MASK, format_report(f))

    def test_malformed(self):
        for bad in ["NOEQUALS", "1A=x", "A=1 # type: float", "A='x", "A=1\nA=2", "A='x' junk"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_env_example(bad)


if __name__ == "__main__":
    unittest.main()
