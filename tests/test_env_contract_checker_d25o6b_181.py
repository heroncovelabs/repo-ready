import unittest

from repo_ready.env_contract_checker_d25o6b_181 import (
    MASK,
    check_env,
    format_report,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = (
    "# comment line\n"
    "PORT=8080  # type: int\n"
    "DEBUG=false # type: bool\n"
    'HOME_URL="https://example.com/a#b" # type: url\n'
    "API_TOKEN=changeme # type: secret\n"
    "DB_PASSWORD=\n"
    "NAME='my app'\n"
    "# type: int\n"
    "# optional\n"
    "RETRIES=3\n"
)


class TestParse(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["HOME_URL"].default, "https://example.com/a#b")
        self.assertEqual(s["HOME_URL"].type, "url")
        self.assertEqual(s["NAME"].default, "my app")
        self.assertTrue(s["API_TOKEN"].secret)
        self.assertTrue(s["DB_PASSWORD"].secret)
        self.assertFalse(s["PORT"].secret)
        self.assertEqual(s["RETRIES"].type, "int")
        self.assertFalse(s["RETRIES"].required)

    def test_preceding_comment_type(self):
        s = parse_env_example("# type: bool\nX=1\n")
        self.assertEqual(s["X"].type, "bool")

    def test_errors(self):
        with self.assertRaises(ValueError):
            parse_env_example("garbage\n")
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")


GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "HOME_URL": "http://x.io",
    "API_TOKEN": "tok",
    "DB_PASSWORD": "pw",
    "NAME": "n",
}


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid(self):
        self.assertEqual(check_env(self.specs, GOOD), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing(self):
        env = dict(GOOD)
        del env["NAME"]
        issues = check_env(self.specs, env)
        self.assertEqual([(i.kind, i.key) for i in issues], [("missing", "NAME")])

    def test_missing_optional_ok(self):
        self.assertNotIn("RETRIES", GOOD)
        self.assertEqual(check_env(self.specs, GOOD), [])

    def test_extra(self):
        issues = check_env(self.specs, {**GOOD, "ZED": "1", "ALPHA": "2"})
        self.assertEqual(
            [(i.kind, i.key) for i in issues], [("extra", "ALPHA"), ("extra", "ZED")]
        )

    def test_type_errors(self):
        env = {**GOOD, "PORT": "abc", "DEBUG": "maybe", "HOME_URL": "nope"}
        issues = check_env(self.specs, env)
        self.assertEqual([i.key for i in issues], ["DEBUG", "HOME_URL", "PORT"])
        self.assertTrue(all(i.kind == "type" for i in issues))

    def test_deterministic(self):
        env = {**GOOD, "PORT": "x", "Q": "1"}
        del env["NAME"]
        rev = dict(reversed(list(env.items())))
        self.assertEqual(check_env(self.specs, env), check_env(self.specs, rev))


class TestMasking(unittest.TestCase):
    def test_sensitive_names(self):
        self.assertTrue(is_sensitive_name("stripe_api_key"))
        self.assertFalse(is_sensitive_name("PORT"))

    def test_secret_masked(self):
        specs = parse_env_example(
            "API_TOKEN=x # type: int\nDB_PASSWORD=y\nPLAIN=1 # type: int\n"
        )
        env = {"API_TOKEN": "hunter2-raw", "DB_PASSWORD": "", "PLAIN": "visible-bad"}
        issues = check_env(specs, env)
        report = format_report(issues)
        self.assertNotIn("hunter2-raw", report)
        self.assertIn(MASK, report)
        self.assertIn("visible-bad", report)
        self.assertEqual(len(issues), 2)

    def test_secret_type_empty_masked(self):
        specs = parse_env_example("K=x # type: secret\n")
        issues = check_env(specs, {"K": "  "})
        self.assertEqual(len(issues), 1)
        self.assertIn(MASK, issues[0].message)

    def test_extra_key_value_not_leaked(self):
        report = format_report(check_env({}, {"MY_SECRET": "leakme"}))
        self.assertNotIn("leakme", report)


if __name__ == "__main__":
    unittest.main()
