import unittest

from repo_ready.env_contract_checker_d26o7a_166 import (
    MASK,
    check_env,
    format_issues,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# database
DB_URL=https://db.example.com  # type: url
PORT=8080 # type: int
DEBUG="false" # type: bool
# type: secret
SESSION_KEY=changeme
API_TOKEN=abc
NAME='hello # world'
EMPTY=
OPT=1 # type: int # optional
"""


class TestParse(unittest.TestCase):
    def test_parse(self) -> None:
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["DB_URL"].type, "url")
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["DEBUG"].default, "false")
        self.assertEqual(s["SESSION_KEY"].type, "secret")
        self.assertTrue(s["SESSION_KEY"].sensitive)
        self.assertTrue(s["API_TOKEN"].sensitive)
        self.assertEqual(s["NAME"].default, "hello # world")
        self.assertFalse(s["OPT"].required)
        self.assertFalse(s["PORT"].sensitive)

    def test_unknown_type(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float\n")

    def test_sensitive_name(self) -> None:
        self.assertTrue(is_sensitive_name("db_password"))
        self.assertFalse(is_sensitive_name("PORT"))


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)
        self.good = {
            "DB_URL": "https://x.io",
            "PORT": "1",
            "DEBUG": "true",
            "SESSION_KEY": "k",
            "API_TOKEN": "t",
            "NAME": "n",
            "EMPTY": "",
        }

    def test_valid(self) -> None:
        self.assertEqual(check_env(self.specs, self.good), [])

    def test_missing_and_extra(self) -> None:
        env = dict(self.good)
        del env["PORT"]
        env["ZED"] = "1"
        env["ABC"] = "1"
        issues = check_env(self.specs, env)
        self.assertEqual(
            [(i.kind, i.name) for i in issues],
            [("missing", "PORT"), ("extra", "ABC"), ("extra", "ZED")],
        )

    def test_type_errors(self) -> None:
        env = dict(self.good, PORT="abc", DEBUG="maybe", DB_URL="not a url")
        names = {i.name for i in check_env(self.specs, env) if i.kind == "type"}
        self.assertEqual(names, {"PORT", "DEBUG", "DB_URL"})

    def test_masking(self) -> None:
        specs = parse_env_example(
            "API_TOKEN=x # type: int\nDB_PASSWORD=x # type: int\n"
        )
        issues = check_env(
            specs, {"API_TOKEN": "hunter2", "DB_PASSWORD": "s3cret!", "X_SECRET": "leak"}
        )
        out = format_issues(issues) + repr(issues)
        for raw in ("hunter2", "s3cret!", "leak"):
            self.assertNotIn(raw, out)
        self.assertIn(MASK, out)

    def test_secret_type_empty_masked(self) -> None:
        env = dict(self.good, SESSION_KEY="")
        issues = check_env(self.specs, env)
        self.assertEqual([i.name for i in issues], ["SESSION_KEY"])

    def test_nonsecret_shown_and_deterministic(self) -> None:
        env = dict(self.good, PORT="abc")
        a = format_issues(check_env(self.specs, env))
        self.assertIn("'abc'", a)
        self.assertEqual(a, format_issues(check_env(self.specs, env)))


if __name__ == "__main__":
    unittest.main()
