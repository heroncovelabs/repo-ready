import unittest

from repo_ready.env_contract_checker_d27o10c_243 import (
    EnvContractError,
    check_text,
    format_report,
    parse_env_example,
)

EXAMPLE = """
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://x.example # not comment" # type: url
DB_PASSWORD=changeme
KEY2=abc # type: secret
NAME='hello'
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "API_URL": "https://a.example",
    "DB_PASSWORD": "p",
    "KEY2": "k",
    "NAME": "n",
}


class TestEnvContract(unittest.TestCase):
    def test_parse(self):
        spec = parse_env_example(EXAMPLE)
        self.assertEqual(spec["PORT"].type, "int")
        self.assertEqual(spec["API_URL"].default, "https://x.example # not comment")
        self.assertEqual(spec["NAME"].default, "hello")
        self.assertEqual(spec["NAME"].type, "str")
        self.assertTrue(spec["DB_PASSWORD"].sensitive)
        self.assertTrue(spec["KEY2"].sensitive)

    def test_valid(self):
        self.assertEqual(check_text(EXAMPLE, GOOD), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["OTHER"] = "1"
        kinds = {(i.kind, i.name) for i in check_text(EXAMPLE, env)}
        self.assertEqual(kinds, {("missing", "PORT"), ("extra", "OTHER")})

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        names = [i.name for i in check_text(EXAMPLE, env)]
        self.assertEqual(names, ["API_URL", "DEBUG", "PORT"])

    def test_secret_masking(self):
        env = dict(GOOD, KEY2="", DB_PASSWORD="hunter2")
        env["EXTRA_TOKEN"] = "rawtoken"
        spec_text = EXAMPLE + "SESSION_TOKEN=x # type: int\n"
        env["SESSION_TOKEN"] = "rawsession"
        out = format_report(check_text(spec_text, env))
        self.assertIn("SESSION_TOKEN", out)
        self.assertNotIn("rawsession", out)
        self.assertNotIn("rawtoken", out)
        self.assertNotIn("hunter2", out)
        self.assertIn("***", out)

    def test_malformed(self):
        for bad in ("NOEQUALS", "1BAD=x", "A=1 # type: float", "A='x", "A=1\nA=2", "A='x' y"):
            with self.assertRaises(EnvContractError):
                parse_env_example(bad)


if __name__ == "__main__":
    unittest.main()
