import unittest

from repo_ready.env_contract_checker_d24a6_024 import (
    MASK,
    check_env,
    format_report,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://example.com/a b" # type: url
API_TOKEN= # type: secret
DB_PASSWORD=
NAME='app'
export REGION=us
"""


class EnvContractTests(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def valid_env(self):
        return {
            "PORT": "1", "DEBUG": "true", "HOME_URL": "http://x.io",
            "API_TOKEN": "tok", "DB_PASSWORD": "pw", "NAME": "n", "REGION": "eu",
        }

    def test_parse(self):
        s = self.specs
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["PORT"].default, "8080")
        self.assertEqual(s["HOME_URL"].default, "https://example.com/a b")
        self.assertEqual(s["API_TOKEN"].type, "secret")
        self.assertEqual(s["NAME"].default, "app")
        self.assertIn("REGION", s)
        self.assertTrue(s["DB_PASSWORD"].sensitive)

    def test_valid(self):
        self.assertEqual(check_env(self.specs, self.valid_env()), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_and_extra(self):
        env = self.valid_env()
        del env["API_TOKEN"]
        env["MY_SECRET_X"] = "topsecretvalue"
        env["OTHER"] = "v"
        issues = check_env(self.specs, env)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [("missing", "API_TOKEN"), ("extra", "MY_SECRET_X"), ("extra", "OTHER")],
        )
        self.assertEqual(
            check_env(self.specs, env, strict_extra=False)[0].key, "API_TOKEN"
        )
        self.assertNotIn("topsecretvalue", format_report(issues))

    def test_type_errors(self):
        env = self.valid_env()
        env.update(PORT="abc", DEBUG="maybe", HOME_URL="nope")
        issues = check_env(self.specs, env)
        self.assertEqual([i.key for i in issues], ["DEBUG", "HOME_URL", "PORT"])
        self.assertTrue(all(i.kind == "type" for i in issues))

    def test_secret_masking(self):
        specs = parse_env_example("API_TOKEN= # type: secret\nCOUNT=1 # type: int\n")
        env = {"API_TOKEN": "", "COUNT": "rawvalue-123", "DB_PASSWORD": "hunter2"}
        report = format_report(check_env(specs, env))
        self.assertNotIn("hunter2", report)
        self.assertIn("rawvalue-123", report)  # non-sensitive shown
        specs = parse_env_example("AUTH_CODE=1 # type: int\n")
        report = format_report(check_env(specs, {"AUTH_CODE": "s3cr3t!"}))
        self.assertNotIn("s3cr3t", report)
        self.assertIn(MASK, report)

    def test_deterministic(self):
        env = {"Z": "1", "A": "2"}
        self.assertEqual(check_env(self.specs, env), check_env(self.specs, env))


if __name__ == "__main__":
    unittest.main()
