import unittest

from repo_ready.env_contract_checker_d25o2_066 import (
    MASK,
    check_env,
    format_report,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a b" # type: url
API_TOKEN=changeme
DB_PASS='x' # type: secret
NAME=app
# optional
# type: int
WORKERS=2
"""


class EnvContractTests(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)
        self.ok = {
            "PORT": "80",
            "DEBUG": "true",
            "HOME_URL": "http://h.io",
            "API_TOKEN": "tok",
            "DB_PASS": "pw",
            "NAME": "n",
        }

    def test_parse(self):
        s = self.specs
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["HOME_URL"].default, "https://example.com/a b")
        self.assertEqual(s["API_TOKEN"].type, "secret")
        self.assertEqual(s["NAME"].type, "str")
        self.assertFalse(s["WORKERS"].required)
        self.assertEqual(s["WORKERS"].type, "int")

    def test_valid(self):
        self.assertEqual(check_env(self.specs, self.ok), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(self.ok)
        del env["PORT"]
        env["EXTRA"] = "x"
        env["EXTRA_SECRET"] = "hunter2"
        got = [(i.kind, i.key) for i in check_env(self.specs, env)]
        self.assertEqual(
            got, [("missing", "PORT"), ("extra", "EXTRA"), ("extra", "EXTRA_SECRET")]
        )

    def test_type_errors(self):
        env = dict(self.ok, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        keys = {i.key for i in check_env(self.specs, env) if i.kind == "type_mismatch"}
        self.assertEqual(keys, {"PORT", "DEBUG", "HOME_URL"})

    def test_secret_masking(self):
        env = dict(self.ok, EXTRA_SECRET="hunter2", API_TOKEN="s3cr3t", PASSWORD="pw-raw")
        report = format_report(check_env(self.specs, env))
        for raw in ("hunter2", "pw-raw", "s3cr3t"):
            self.assertNotIn(raw, report)
        self.assertIn(MASK, report)

    def test_secret_type_mismatch_masked(self):
        specs = parse_env_example("SECRET_N=1 # type: int\n")
        rep = format_report(check_env(specs, {"SECRET_N": "rawvalue"}))
        self.assertNotIn("rawvalue", rep)
        self.assertIn(MASK, rep)

    def test_non_secret_value_shown(self):
        rep = format_report(check_env(self.specs, dict(self.ok, PORT="abc")))
        self.assertIn("'abc'", rep)

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_env(self.specs, env), check_env(self.specs, env))


if __name__ == "__main__":
    unittest.main()
