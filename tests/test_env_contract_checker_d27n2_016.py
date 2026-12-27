import unittest

from repo_ready.env_contract_checker_d27n2_016 import (
    MASK,
    EnvContractError,
    check_env_text,
    parse_env_example,
    render_report,
)

EXAMPLE = """\
# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://x.test/a # b" # type: url
DB_PASSWORD=changeme
SESSION=abc # type: secret
NAME='hello world'
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "API_URL": "https://a.test",
    "DB_PASSWORD": "pw",
    "SESSION": "s",
    "NAME": "n",
}


class TestParse(unittest.TestCase):
    def test_parse(self) -> None:
        specs = parse_env_example(EXAMPLE)
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["API_URL"].example, "https://x.test/a # b")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertEqual(specs["NAME"].example, "hello world")
        self.assertTrue(specs["DB_PASSWORD"].sensitive)
        self.assertTrue(specs["SESSION"].sensitive)
        self.assertFalse(specs["PORT"].sensitive)

    def test_descriptive_comments(self) -> None:
        specs = parse_env_example("A=1 # listen port\nB=2 # type: int # the b\nC=3 # why # type: bool\n")
        self.assertEqual([specs[k].type for k in "ABC"], ["str", "int", "bool"])
        self.assertEqual(specs["A"].example, "1")

    def test_malformed(self) -> None:
        for bad in ("JUNK", "1A=x", "A=1 # type: float", "A=1 # type:", 'A="x', "A=1\nA=2", 'A="x" y'):
            with self.subTest(bad=bad), self.assertRaises(EnvContractError):
                parse_env_example(bad)


class TestCheck(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(check_env_text(EXAMPLE, GOOD), [])
        self.assertEqual(render_report([]), "env contract: OK\n")

    def test_missing_and_extra(self) -> None:
        env = dict(GOOD)
        del env["PORT"]
        env["EXTRA"] = "1"
        diags = check_env_text(EXAMPLE, env)
        self.assertEqual([(d.kind, d.key) for d in diags], [("missing", "PORT"), ("extra", "EXTRA")])

    def test_type_errors(self) -> None:
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        diags = check_env_text(EXAMPLE, env)
        self.assertEqual(
            [(d.kind, d.key) for d in diags],
            [("type_mismatch", "API_URL"), ("type_mismatch", "DEBUG"), ("type_mismatch", "PORT")],
        )
        self.assertIn("'abc'", render_report(diags))

    def test_secret_masking(self) -> None:
        env = dict(GOOD, SESSION="", EXTRA_TOKEN="raw-extra")
        text = "TOKEN_X=1 # type: int\nSESSION=a # type: secret\nDB_PASSWORD=x # type: int\n"
        diags = check_env_text(text, {"TOKEN_X": "raw-tok", "SESSION": "", "DB_PASSWORD": "raw-pw", "MY_KEY": "raw-key"})
        report = render_report(diags)
        for raw in ("raw-tok", "raw-pw", "raw-key"):
            self.assertNotIn(raw, report)
        self.assertIn(MASK, report)
        self.assertIn("extra: undocumented key MY_KEY", report)
        self.assertEqual(len(check_env_text(EXAMPLE, env)), 2)

    def test_bad_env_type(self) -> None:
        with self.assertRaises(EnvContractError):
            check_env_text("A=1", {"A": 1})


if __name__ == "__main__":
    unittest.main()
