import unittest

from repo_ready.env_contract_checker_m23_c00 import (
    MASK,
    EnvContractError,
    check_env,
    check_env_text,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="https://example.com/a # b" # type: url
DB_PASSWORD=
SESSION='x'  # type: secret
NAME=app
"""

GOOD = {
    "PORT": "80", "DEBUG": "true", "API_URL": "https://h.io",
    "DB_PASSWORD": "pw", "SESSION": "s", "NAME": "n",
}


class T(unittest.TestCase):
    def test_parse(self):
        specs = {s.name: s for s in parse_env_example(EXAMPLE)}
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["API_URL"].default, "https://example.com/a # b")
        self.assertEqual(specs["API_URL"].type, "url")
        self.assertIsNone(specs["NAME"].type)
        self.assertTrue(specs["DB_PASSWORD"].secret)
        self.assertTrue(specs["SESSION"].secret)

    def test_empty_value_with_annotation(self):
        specs = {s.name: s for s in parse_env_example(
            "TOKENX= # type: secret\nPORT=  # type: int\nAB=#type: url\n")}
        self.assertEqual(specs["TOKENX"].type, "secret")
        self.assertEqual(specs["TOKENX"].default, "")
        self.assertEqual(specs["PORT"].type, "int")
        self.assertEqual(specs["PORT"].default, "")
        self.assertEqual(specs["AB"].type, "url")

    def test_valid(self):
        self.assertEqual(check_env(parse_env_example(EXAMPLE), GOOD), [])
        self.assertEqual(check_env_text(EXAMPLE, GOOD), "env contract: OK")

    def test_missing_and_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["ZED"] = "1"
        env["ABC"] = "1"
        f = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual([(x.kind, x.name) for x in f],
                         [("missing", "PORT"), ("extra", "ABC"), ("extra", "ZED")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", API_URL="nope")
        f = check_env(parse_env_example(EXAMPLE), env)
        self.assertEqual([x.name for x in f], ["API_URL", "DEBUG", "PORT"])
        self.assertTrue(all(x.kind == "type_mismatch" for x in f))

    def test_secret_masking(self):
        env = dict(GOOD, SESSION="", DB_PASSWORD="hunter2")
        text = "SESSION='x'  # type: secret\nAPI_TOKEN=1 # type: int\n"
        out = check_env_text(text, {"SESSION": "", "API_TOKEN": "rawsecret99"})
        self.assertNotIn("rawsecret99", out)
        self.assertIn(MASK, out)
        out2 = check_env_text("MYVAL=1 # type: int\nSESSION=x # type: secret\n",
                              {"MYVAL": "rawA", "SESSION": ""})
        self.assertIn("'rawA'", out2)
        self.assertIn(MASK, out2)
        extra = check_env_text(EXAMPLE, dict(env, PORT="hunter2x"))
        self.assertNotIn("hunter2", extra.replace("hunter2x", ""))

    def test_secret_typed_mismatch_hidden(self):
        specs = parse_env_example("PASSWORD_PORT=1 # type: int\n")
        f = check_env(specs, {"PASSWORD_PORT": "topsecretvalue"})
        self.assertNotIn("topsecretvalue", f[0].message)
        self.assertIn(MASK, f[0].message)

    def test_malformed(self):
        for bad in ("NOEQUALS\n", "1BAD=x\n", "A=1 # type: float\n",
                    "A='unterminated\n", "A=1\nA=2\n", 'A="x" junk\n'):
            with self.assertRaises(EnvContractError):
                parse_env_example(bad)
        with self.assertRaises(EnvContractError):
            check_env([], {"A": 1})


if __name__ == "__main__":
    unittest.main()
