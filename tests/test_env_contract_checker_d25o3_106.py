import unittest

from repo_ready.env_contract_checker_d25o3_106 import (
    MASK,
    EnvContractError,
    check_env,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080 # type: int
DEBUG="false" # type: bool
SITE_URL=https://example.com # type: url
API_TOKEN= # type: secret
NAME='hello world'
# type: int, optional
WORKERS=
DB_PASSWORD=
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "SITE_URL": "https://a.io/x",
    "API_TOKEN": "tok-123",
    "NAME": "x",
    "DB_PASSWORD": "pw",
}


class TestParse(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["DEBUG"].default, "false")
        self.assertEqual(s["NAME"].default, "hello world")
        self.assertTrue(s["API_TOKEN"].sensitive)
        self.assertTrue(s["DB_PASSWORD"].sensitive)
        self.assertFalse(s["PORT"].sensitive)
        self.assertFalse(s["WORKERS"].required)
        self.assertTrue(s["API_TOKEN"].required)

    def test_errors_do_not_leak(self):
        with self.assertRaises(EnvContractError) as c:
            parse_env_example('TOKEN="abc123" junk\n')
        self.assertNotIn("abc123", str(c.exception))
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1\nA=2\n")
        with self.assertRaises(EnvContractError):
            parse_env_example("A=1 # type: nope\n")
        with self.assertRaises(EnvContractError):
            parse_env_example("not an assignment\n")

    def test_sensitive_name(self):
        self.assertTrue(is_sensitive_name("my_api_key"))
        self.assertFalse(is_sensitive_name("PORT"))


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.specs = parse_env_example(EXAMPLE)

    def test_valid(self):
        r = check_env(self.specs, GOOD)
        self.assertTrue(r.ok)
        self.assertEqual(r.render(), "ok")

    def test_missing_and_extra(self):
        env = dict(GOOD, EXTRA="1", EXTRA_SECRET="topsecretvalue")
        del env["API_TOKEN"]
        r = check_env(self.specs, env)
        kinds = [(i.kind, i.key) for i in r.issues]
        self.assertEqual(
            kinds,
            [("missing", "API_TOKEN"),("extra", "EXTRA"), ("extra", "EXTRA_SECRET")],
        )
        self.assertNotIn("topsecretvalue", r.render())
        self.assertTrue(check_env(self.specs, env, allow_extra=True).issues)

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", SITE_URL="nope")
        r = check_env(self.specs, env)
        self.assertEqual([i.key for i in r.issues], ["DEBUG", "PORT", "SITE_URL"])
        self.assertTrue(all(i.kind == "type" for i in r.issues))

    def test_secret_masking(self):
        specs = parse_env_example("API_PORT=1 # type: int\nSESSION_TOKEN=x # type: int\n")
        env = {"API_PORT": "1", "SESSION_TOKEN": "hunter2xyz", "MY_PASSWORD": "pw9999"}
        text = check_env(specs, env).render()
        self.assertNotIn("hunter2xyz", text)
        self.assertNotIn("pw9999", text)
        self.assertIn(MASK, text)

    def test_optional_empty_ok_and_deterministic(self):
        env = dict(GOOD, WORKERS="")
        self.assertTrue(check_env(self.specs, env).ok)
        bad = {"Z": "1", "A": "2"}
        rev = dict(reversed(list(bad.items())))
        self.assertEqual(check_env(self.specs, bad), check_env(self.specs, rev))


if __name__ == "__main__":
    unittest.main()
