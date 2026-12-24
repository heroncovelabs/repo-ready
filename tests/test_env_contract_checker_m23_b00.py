import unittest

from repo_ready.env_contract_checker_m23_b00 import (
    check_env,
    format_report,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://x.example # not comment" # type: url
DB_PASSWORD=changeme
SESSION=abc # type: secret
NAME='hello world'
export PLAIN=1
"""


class TestEnvContract(unittest.TestCase):
    def good(self):
        return {
            "PORT": "80", "DEBUG": "true", "API_URL": "http://a.io",
            "DB_PASSWORD": "pw", "SESSION": "s", "NAME": "n", "PLAIN": "x",
        }

    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["API_URL"].default, "https://x.example # not comment")
        self.assertEqual(s["NAME"].default, "hello world")
        self.assertEqual(s["SESSION"].type, "secret")
        self.assertEqual(s["PLAIN"].type, "str")

    def test_valid(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(check_env(s, self.good()), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_extra(self):
        s = parse_env_example(EXAMPLE)
        c = self.good()
        del c["PORT"]
        c["EXTRA"] = "1"
        kinds = [(f.kind, f.key) for f in check_env(s, c)]
        self.assertEqual(kinds, [("missing", "PORT"), ("extra", "EXTRA")])

    def test_type_errors(self):
        s = parse_env_example(EXAMPLE)
        c = self.good()
        c.update(PORT="abc", DEBUG="maybe", API_URL="nope")
        keys = [f.key for f in check_env(s, c) if f.kind == "type_mismatch"]
        self.assertEqual(keys, ["API_URL", "DEBUG", "PORT"])

    def test_secret_masking(self):
        s = parse_env_example(EXAMPLE)
        c = self.good()
        c["DB_PASSWORD"] = 123
        c["SESSION"] = ""
        c["EXTRA_TOKEN"] = "rawtokenvalue"
        out = format_report(check_env(s, c))
        self.assertIn("DB_PASSWORD", out)
        self.assertIn("***", out)
        self.assertNotIn("123", out)
        self.assertNotIn("rawtokenvalue", out)

    def test_malformed(self):
        for bad in ("NOEQUALS", "1A=x", "A='x", "A='x' junk", "A=1 # type: float",
                    "A=1\nA=2"):
            with self.assertRaises(ValueError):
                parse_env_example(bad)

    def test_malformed_does_not_leak(self):
        with self.assertRaises(ValueError) as cm:
            parse_env_example("API_KEY='topsecretvalue' junk")
        self.assertNotIn("topsecretvalue", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
