import unittest

from repo_ready.env_contract_checker_d26o8a_142 import (
    check_env,
    format_report,
    is_sensitive_name,
    mask,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080 # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a b" # type: url
API_TOKEN= # type: secret
# type: secret
DB_PASSWORD='x'
NAME=app # optional
"""


class TestEnvContract(unittest.TestCase):
    def setUp(self):
        self.spec = parse_env_example(EXAMPLE)
        self.good = {
            "PORT": "80",
            "DEBUG": "true",
            "HOME_URL": "http://h.io",
            "API_TOKEN": "tok-abc",
            "DB_PASSWORD": "pw",
        }

    def test_parse(self):
        self.assertEqual(self.spec["PORT"].type, "int")
        self.assertEqual(self.spec["HOME_URL"].default, "https://example.com/a b")
        self.assertEqual(self.spec["DB_PASSWORD"].type, "secret")
        self.assertFalse(self.spec["NAME"].required)

    def test_valid(self):
        self.assertEqual(check_env(self.spec, self.good), [])
        self.assertEqual(format_report([]), "env contract OK")

    def test_missing(self):
        env = dict(self.good)
        del env["PORT"]
        issues = check_env(self.spec, env)
        self.assertEqual([(i.kind, i.key) for i in issues], [("missing", "PORT")])

    def test_extra_and_masked(self):
        env = dict(self.good, STRIPE_SECRET="sk-live-123", OTHER="v")
        text = format_report(check_env(self.spec, env))
        self.assertIn("extra: OTHER", text)
        self.assertIn("extra: STRIPE_SECRET", text)
        self.assertNotIn("sk-live-123", text)

    def test_type_errors(self):
        env = dict(self.good, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        kinds = {i.key for i in check_env(self.spec, env) if i.kind == "type_mismatch"}
        self.assertEqual(kinds, {"PORT", "DEBUG", "HOME_URL"})

    def test_secret_masked_on_mismatch(self):
        spec = parse_env_example("KEY=a # type: secret\nPASSWORD=1 # type: int\n")
        text = format_report(check_env(spec, {"KEY": "", "PASSWORD": "hunter2"}))
        self.assertNotIn("hunter2", text)
        self.assertIn("type_mismatch: PASSWORD", text)

    def test_helpers(self):
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertFalse(is_sensitive_name("PORT"))
        self.assertEqual(mask("abc"), "****")

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_env(self.spec, env), check_env(self.spec, env))


if __name__ == "__main__":
    unittest.main()
