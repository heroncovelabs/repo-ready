import unittest

from repo_ready.env_contract_checker_d26o8b_006 import (
    MASK,
    check_env,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
SITE_URL="https://example.com/a # b" # type: url
API_SECRET= # type: secret
DB_PASSWORD=changeme
NAME='hello world'
export REGION=eu
"""


class TestEnvContract(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)
        self.good = {
            "PORT": "80",
            "DEBUG": "true",
            "SITE_URL": "https://x.io",
            "API_SECRET": "s3cr3t",
            "DB_PASSWORD": "pw",
            "NAME": "n",
            "REGION": "us",
        }

    def test_parse(self):
        s = self.specs
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["SITE_URL"].default, "https://example.com/a # b")
        self.assertEqual(s["SITE_URL"].type, "url")
        self.assertEqual(s["NAME"].default, "hello world")
        self.assertEqual(s["API_SECRET"].type, "secret")
        self.assertIn("REGION", s)

    def test_valid(self):
        self.assertEqual(check_env(self.specs, self.good), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_and_extra(self):
        env = dict(self.good)
        del env["PORT"]
        env["OTHER"] = "x"
        issues = check_env(self.specs, env)
        self.assertEqual(
            [(i.kind, i.name) for i in issues], [("missing", "PORT"), ("extra", "OTHER")]
        )

    def test_type_errors(self):
        env = dict(self.good, PORT="abc", DEBUG="maybe", SITE_URL="nope")
        issues = check_env(self.specs, env)
        self.assertEqual([i.name for i in issues], ["DEBUG", "PORT", "SITE_URL"])
        self.assertTrue(all(i.kind == "type" for i in issues))
        self.assertIn("'abc'", issues[1].message)

    def test_masking(self):
        specs = parse_env_example("N=1 # type: int\nSESSION_TOKEN=# type: int\nPLAIN=a # type: secret\n")
        env = {"N": "hunter2", "SESSION_TOKEN": "tok123", "PLAIN": " ", "ZZ_PASSWORD": "pw999"}
        report = format_report(check_env(specs, env))
        self.assertIn(MASK, report)
        self.assertNotIn("tok123", report)
        self.assertNotIn("pw999", report)
        self.assertIn("'hunter2'", report)

    def test_sensitive_name(self):
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_env(self.specs, env), check_env(self.specs, env))


if __name__ == "__main__":
    unittest.main()
