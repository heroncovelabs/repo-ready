import unittest

from repo_ready.env_contract_checker_d26o7c_166 import (
    check_env, format_report, parse_env_example, mask_value,
)

EX = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
API_URL="http://x.test/a # b" # type: url
DB_PASSWORD=
SECRET_THING=abc # type: secret
NAME='hello world'
OPT=1 # type: int, optional
"""

GOOD = {"PORT": "1", "DEBUG": "yes", "API_URL": "https://a.b", "DB_PASSWORD": "pw",
        "SECRET_THING": "s", "NAME": "n"}


class T(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EX)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["API_URL"].default, "http://x.test/a # b")
        self.assertEqual(s["NAME"].default, "hello world")
        self.assertFalse(s["OPT"].required)
        self.assertEqual(s["SECRET_THING"].default, "")

    def test_valid(self):
        self.assertEqual(check_env(parse_env_example(EX), GOOD), [])
        self.assertEqual(format_report([]), "env contract: ok")

    def test_missing_extra(self):
        env = dict(GOOD)
        del env["PORT"]
        env["ZED"] = "1"
        f = check_env(parse_env_example(EX), env)
        self.assertEqual([(x.kind, x.name) for x in f],
                         [("missing", "PORT"), ("extra", "ZED")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="x1", DEBUG="maybe", API_URL="nope")
        f = check_env(parse_env_example(EX), env)
        self.assertEqual([x.name for x in f], ["API_URL", "DEBUG", "PORT"])
        self.assertTrue(all(x.kind == "type_mismatch" for x in f))

    def test_secret_masking(self):
        env = dict(GOOD, SECRET_THING="", DB_PASSWORD="")
        env["EXTRA_TOKEN"] = "rawtok"
        s = parse_env_example("A_KEY=1 # type: int\nSECRET_THING=x # type: secret\n")
        f = check_env(s, {"A_KEY": "raw-secret-1", "SECRET_THING": "", "EXTRA_TOKEN": "rawtok"})
        report = format_report(f)
        self.assertNotIn("raw-secret-1", report)
        self.assertNotIn("rawtok", report)
        self.assertEqual(mask_value("DB_PASSWORD", "p"), "***")
        self.assertEqual(mask_value("PORT", "p"), "p")

    def test_secret_typed_mismatch_masked(self):
        s = parse_env_example("FOO=x # type: secret\nDB_PASSWORD=0 # type: int\n")
        f = check_env(s, {"FOO": "", "DB_PASSWORD": "hunter2"})
        self.assertNotIn("hunter2", format_report(f))
        self.assertIn("***", format_report(f))

    def test_fail_closed(self):
        for bad in ("junk\n", "A=1 # type: nope\n", "A='x\n", "A='x' y\n",
                    "A=1\nA=2\n", "1A=2\n"):
            with self.assertRaises(ValueError):
                parse_env_example(bad)
        with self.assertRaises(TypeError):
            parse_env_example(None)


if __name__ == "__main__":
    unittest.main()
