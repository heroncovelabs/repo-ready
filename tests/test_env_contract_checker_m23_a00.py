import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    check_env,
    check_env_text,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
HOME_URL="https://x.example/a # b" # type: url
API_TOKEN=abc # type: secret
DB_PASSWORD='hunter2'
NAME=plain
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "HOME_URL": "https://h.example",
    "API_TOKEN": "tok",
    "DB_PASSWORD": "pw",
    "NAME": "n",
}


class TestEnvContract(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["HOME_URL"].default, "https://x.example/a # b")
        self.assertEqual(s["API_TOKEN"].default, MASK)
        self.assertEqual(s["DB_PASSWORD"].default, MASK)
        self.assertEqual(s["NAME"].type, "str")

    def test_valid(self):
        self.assertEqual(check_env_text(EXAMPLE, GOOD), [])

    def test_missing_extra(self):
        env = dict(GOOD, EXTRA="1")
        del env["PORT"]
        out = check_env_text(EXAMPLE, env)
        self.assertEqual(out, ["extra: EXTRA: key is not documented",
                               "missing: PORT: required key is not set"])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", HOME_URL="nope")
        d = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual([x.key for x in d], ["DEBUG", "HOME_URL", "PORT"])
        self.assertTrue(all(x.kind == "type_mismatch" for x in d))

    def test_secret_masking(self):
        env = dict(GOOD, API_TOKEN="", DB_PASSWORD=5)
        text = "\n".join(check_env_text(EXAMPLE + "AUTH_KEY=x\n", dict(env, AUTH_KEY="s3cr3t")))
        self.assertNotIn("s3cr3t", text)
        self.assertIn(MASK, text)
        out = check_env_text("MY_SECRET=1 # type: int\n", {"MY_SECRET": "leak-me"})
        self.assertNotIn("leak-me", out[0])
        self.assertIn(MASK, out[0])
        out = check_env_text("X=1 # type: secret\nY=1 # type: int\n",
                             {"X": "", "Y": "bad"})
        self.assertIn("'bad'", out[1])

    def test_bad_input(self):
        for bad in ("NOEQUALS", "A=1 # type: float", "A=1\nA=2", "A='x", "1A=2"):
            with self.assertRaises(ValueError):
                parse_env_example(bad)
        with self.assertRaises(TypeError):
            parse_env_example(None)


if __name__ == "__main__":
    unittest.main()
