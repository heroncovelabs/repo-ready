import unittest

from repo_ready.env_contract_checker_m23_b00 import (
    EnvContractError,
    check_text,
    parse_env_example,
    render_report,
)

EXAMPLE = """# comment
PORT=8080 # type: int
DEBUG=false # type: bool
API_URL="https://x.example # not comment" # type: url
DB_PASSWORD=
SESSION='abc' # type: secret
NAME=app
OPT=1 # type: int, optional
"""

GOOD = {
    "PORT": "80", "DEBUG": "true", "API_URL": "https://a.example",
    "DB_PASSWORD": "pw", "SESSION": "s", "NAME": "n",
}


class T(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["API_URL"].default, "https://x.example # not comment")
        self.assertTrue(s["DB_PASSWORD"].secret)
        self.assertTrue(s["SESSION"].secret)
        self.assertFalse(s["OPT"].required)

    def test_descriptive_comments(self):
        s = parse_env_example("A=1 # server port\nB=2 # type: int # the b, value\n")
        self.assertEqual(s["A"].type, "str")
        self.assertEqual(s["B"].type, "int")

    def test_valid(self):
        self.assertEqual(check_text(EXAMPLE, GOOD), [])
        self.assertEqual(render_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(GOOD, ZED="1")
        del env["NAME"]
        d = check_text(EXAMPLE, env)
        self.assertEqual([(x.kind, x.key) for x in d], [("extra", "ZED"), ("missing", "NAME")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        d = check_text(EXAMPLE, env)
        self.assertEqual([x.key for x in d], ["API_URL", "DEBUG", "PORT"])

    def test_secret_masked(self):
        env = dict(GOOD, SESSION="", DB_PASSWORD="hunter2")
        env["API_URL"] = "bad"
        text = "T_TOKEN=x # type: int\n"
        d = check_text(text, {"T_TOKEN": "raw-secret-val"})
        out = render_report(d)
        self.assertIn("***", out)
        self.assertNotIn("raw-secret-val", out)
        out2 = render_report(check_text(EXAMPLE, env))
        self.assertNotIn("hunter2", out2)

    def test_malformed(self):
        for bad in ("A=1 # type: float", "junk", "A='x", "A=1\nA=2", "1A=2"):
            with self.assertRaises(EnvContractError):
                parse_env_example(bad)


if __name__ == "__main__":
    unittest.main()
