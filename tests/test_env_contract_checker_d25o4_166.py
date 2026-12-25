import unittest

from repo_ready.env_contract_checker_d25o4_166 import (
    MASK,
    check_env,
    is_sensitive,
    parse_env_example,
    render_report,
)

EXAMPLE = """
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a # b" # type: url
API_TOKEN=changeme # type: secret
DB_PASSWORD='hunter2'
NAME=app
"""


class TestEnvContract(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)
        self.good = {
            "PORT": "80",
            "DEBUG": "true",
            "HOME_URL": "http://x.io",
            "API_TOKEN": "t0ps3cret",
            "DB_PASSWORD": "pw-value",
            "NAME": "n",
        }

    def test_parse(self):
        self.assertEqual(self.specs["PORT"].type, "int")
        self.assertEqual(self.specs["HOME_URL"].example, "https://example.com/a # b")
        self.assertEqual(self.specs["HOME_URL"].type, "url")
        self.assertTrue(self.specs["API_TOKEN"].secret)
        self.assertTrue(self.specs["DB_PASSWORD"].secret)
        self.assertEqual(self.specs["DB_PASSWORD"].example, "hunter2")
        self.assertFalse(self.specs["NAME"].secret)

    def test_valid(self):
        self.assertEqual(check_env(self.specs, self.good), [])
        self.assertIn("OK", render_report([]))

    def test_missing_and_extra(self):
        env = dict(self.good, EXTRA="x")
        del env["PORT"]
        issues = check_env(EXAMPLE, env)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [("missing", "PORT"), ("extra", "EXTRA")],
        )

    def test_type_errors(self):
        env = dict(self.good, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        issues = check_env(self.specs, env)
        self.assertEqual([i.key for i in issues], ["DEBUG", "HOME_URL", "PORT"])
        self.assertTrue(all(i.kind == "type" for i in issues))
        self.assertIn("'abc'", render_report(issues))

    def test_secret_masking(self):
        specs = parse_env_example("SECRET_N=1 # type: int\nOTHER=1 # type: secret")
        env = {"SECRET_N": "raw-secret-value", "OTHER": "other-raw", "LEAK_TOKEN": "leaky"}
        issues = check_env(specs, env)
        report = render_report(issues)
        for raw in ("raw-secret-value", "other-raw", "leaky"):
            self.assertNotIn(raw, report)
            self.assertNotIn(raw, repr(issues))
        self.assertIn(MASK, report)

    def test_sensitive_names(self):
        self.assertTrue(is_sensitive("aws_secret_key"))
        self.assertFalse(is_sensitive("PORT"))

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_env(self.specs, env), check_env(self.specs, env))


if __name__ == "__main__":
    unittest.main()
