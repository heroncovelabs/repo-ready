import unittest

from repo_ready.env_contract_checker_d24a6_136 import (
    MASK,
    EnvContractError,
    check_env,
    format_issues,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=  # type: bool
API_URL=  # type: url
DB_PASSWORD=
NAME="hello # world"
SESSION_KEY=''  # type: secret
OPT=  # optional
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "API_URL": "https://x.io",
    "DB_PASSWORD": "pw",
    "SESSION_KEY": "k",
    "NAME": "n",
}


class TestParse(unittest.TestCase):
    def test_parse(self) -> None:
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertFalse(s["PORT"].required)
        self.assertTrue(s["DEBUG"].required)
        self.assertEqual(s["NAME"].default, "hello # world")
        self.assertTrue(s["DB_PASSWORD"].secret)
        self.assertTrue(s["SESSION_KEY"].secret)
        self.assertFalse(s["OPT"].required)

    def test_errors(self) -> None:
        for bad in ("junk", "1A=x", "A=1\nA=2", "A=1 # type: nope", 'A="oops'):
            with self.assertRaises(EnvContractError):
                parse_env_example(bad)


class TestCheck(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(check_env(EXAMPLE, GOOD), [])

    def test_missing_and_extra(self) -> None:
        env = dict(GOOD, STRAY="1", OTHER_TOKEN="abc123")
        del env["DEBUG"]
        issues = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual(
            [(i.kind, i.key) for i in issues],
            [("missing", "DEBUG"), ("extra", "OTHER_TOKEN"), ("extra", "STRAY")],
        )
        self.assertNotIn("abc123", format_issues(issues))

    def test_type_errors(self) -> None:
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        issues = check_env(EXAMPLE, env)
        self.assertEqual([i.key for i in issues], ["API_URL", "DEBUG", "PORT"])
        self.assertTrue(all(i.kind == "type" for i in issues))

    def test_secret_masking(self) -> None:
        text = "TOKEN=  # type: int\nPLAIN=  # type: secret\n"
        env = {"TOKEN": "hunter2", "PLAIN": "", "X_SECRET": "s3cr3t"}
        out = format_issues(check_env(text, env))
        self.assertNotIn("hunter2", out)
        self.assertNotIn("s3cr3t", out)
        self.assertIn(MASK, out)

    def test_deterministic(self) -> None:
        env = {"B": "1", "A": "2"}
        self.assertEqual(check_env("", env), check_env("", env))


if __name__ == "__main__":
    unittest.main()
