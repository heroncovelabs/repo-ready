import unittest

from repo_ready.env_contract_checker_d25o2_018 import (
    check_text,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """
# comment
# type: int
PORT=8080
DEBUG=false # type: bool
HOME_URL="https://example.com" # type: url
API_SECRET='' # type: secret
DB_PASSWORD=
NAME="a b"
# optional
LOG_LEVEL=info
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "HOME_URL": "https://x.io",
    "API_SECRET": "s3",
    "DB_PASSWORD": "pw",
    "NAME": "n",
}


class TestEnvContract(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["DEBUG"].type, "bool")
        self.assertEqual(s["HOME_URL"].default, "https://example.com")
        self.assertEqual(s["NAME"].default, "a b")
        self.assertEqual(s["API_SECRET"].type, "secret")
        self.assertFalse(s["LOG_LEVEL"].required)

    def test_valid(self):
        self.assertEqual(check_text(EXAMPLE, GOOD), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["ZED"] = "1"
        kinds = [(i.kind, i.key) for i in check_text(EXAMPLE, env)]
        self.assertIn(("missing", "PORT"), kinds)
        self.assertIn(("extra", "ZED"), kinds)

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        issues = check_text(EXAMPLE, env)
        self.assertEqual({i.key for i in issues}, {"PORT", "DEBUG", "HOME_URL"})
        self.assertTrue(all(i.kind == "type_mismatch" for i in issues))

    def test_secret_masking(self):
        text = "API_TOKEN=1 # type: int\nY=1 # type: int\n"
        out = format_report(check_text(text, {"API_TOKEN": "raw-token", "Y": "rawy"}))
        self.assertNotIn("raw-token", out)
        self.assertIn("'rawy'", out)
        self.assertIn("****", out)
        out = format_report(check_text("X=1 # type: int\nSECRETX=a\n", {"X": "1", "SECRETX": "q", "EXTRA_PASSWORD": "hunter2"}))
        self.assertNotIn("hunter2", out)

    def test_sensitive_name(self):
        self.assertTrue(is_sensitive_name("my_api_key"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_deterministic(self):
        a = check_text("", {"B": "1", "A": "2"})
        b = check_text("", {"A": "2", "B": "1"})
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
