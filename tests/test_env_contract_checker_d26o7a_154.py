import unittest

from repo_ready.env_contract_checker_d26o7a_154 import (
    MASK,
    check_environment,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
export SITE='https://example.com' # type: url
API_TOKEN= # type: secret
NAME="hello # not comment"
LOG=info # optional
"""
GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "SITE": "http://a.b",
    "API_TOKEN": "s3cr3t",
    "NAME": "x",
}


class TestParse(unittest.TestCase):
    def test_parse(self) -> None:
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["SITE"].default, "https://example.com")
        self.assertEqual(s["NAME"].default, "hello # not comment")
        self.assertEqual(s["NAME"].type, "str")
        self.assertTrue(s["API_TOKEN"].sensitive)
        self.assertFalse(s["LOG"].required)

    def test_bad_lines(self) -> None:
        with self.assertRaises(ValueError):
            parse_env_example("NOEQUALS")
        with self.assertRaises(ValueError):
            parse_env_example("A=1 # type: float")
        with self.assertRaises(ValueError):
            parse_env_example("1A=1")


class TestCheck(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = parse_env_example(EXAMPLE)

    def test_valid(self) -> None:
        r = check_environment(self.specs, GOOD)
        self.assertTrue(r.ok)
        self.assertEqual(r.format(), "env contract: ok")

    def test_missing_and_extra(self) -> None:
        env = dict(GOOD, STRAY="1", DB_PASSWORD="hunter2")
        del env["PORT"]
        r = check_environment(self.specs, env)
        self.assertEqual([i.key for i in r.of_kind("missing")], ["PORT"])
        self.assertEqual(
            [i.key for i in r.of_kind("extra")], ["DB_PASSWORD", "STRAY"]
        )
        self.assertNotIn("hunter2", r.format())

    def test_optional_may_be_absent(self) -> None:
        self.assertTrue(check_environment(self.specs, GOOD).ok)

    def test_type_errors(self) -> None:
        env = dict(GOOD, PORT="abc", DEBUG="maybe", SITE="nope")
        r = check_environment(self.specs, env)
        self.assertEqual(
            [i.key for i in r.of_kind("type")], ["DEBUG", "PORT", "SITE"]
        )

    def test_secret_masked_in_type_error(self) -> None:
        r = check_environment(self.specs, dict(GOOD, API_TOKEN=""))
        self.assertEqual(len(r.of_kind("type")), 1)
        specs = parse_env_example("DB_PASSWORD=x # type: int")
        r = check_environment(specs, {"DB_PASSWORD": "rawvalue"})
        self.assertIn(MASK, r.format())
        self.assertNotIn("rawvalue", r.format())

    def test_annotated_secret_masked(self) -> None:
        specs = parse_env_example("FOO=x # type: secret")
        r = check_environment(specs, {"FOO": ""})
        self.assertIn(MASK, r.format())

    def test_deterministic(self) -> None:
        env = dict(GOOD, ZED="1", ALPHA="2", PORT="x")
        a = check_environment(self.specs, env).format()
        rev = dict(reversed(list(env.items())))
        self.assertEqual(a, check_environment(self.specs, rev).format())


class TestHelpers(unittest.TestCase):
    def test_mask(self) -> None:
        self.assertEqual(mask_value("abc"), MASK)
        self.assertTrue(is_sensitive_name("my_api_key"))
        self.assertFalse(is_sensitive_name("PORT"))


if __name__ == "__main__":
    unittest.main()
