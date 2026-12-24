import unittest

from repo_ready.env_contract_checker_m23_a00 import (
    MASK,
    check_env_text,
    format_report,
    parse_env_example,
)

EXAMPLE = """# comment
PORT=8080  # type: int
DEBUG=false # type: bool
SITE_URL="https://example.com/a # b" # type: url
DB_PASSWORD=changeme
SIGNING='abc' # type: secret
NAME=app
"""

GOOD = {
    "PORT": "80",
    "DEBUG": "true",
    "SITE_URL": "https://x.io",
    "DB_PASSWORD": "pw",
    "SIGNING": "s",
    "NAME": "n",
}


class TestParse(unittest.TestCase):
    def test_parse(self):
        s = parse_env_example(EXAMPLE)
        self.assertEqual(s["PORT"].type, "int")
        self.assertEqual(s["SITE_URL"].value, "https://example.com/a # b")
        self.assertEqual(s["SIGNING"].type, "secret")
        self.assertEqual(s["NAME"].type, "str")

    def test_malformed(self):
        for bad in ("JUSTKEY", "A=1 # type: float", "A='x", "1A=2", "A=1\nA=2", "A='x' y"):
            with self.assertRaises(ValueError, msg=bad):
                parse_env_example(bad)


class TestCheck(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check_env_text(EXAMPLE, GOOD), [])
        self.assertEqual(format_report([]), "env contract: OK")

    def test_missing_extra(self):
        env = dict(GOOD)
        del env["NAME"]
        env["ZED"] = "1"
        env["AAA"] = "1"
        d = check_env_text(EXAMPLE, env)
        self.assertEqual([(x.kind, x.key) for x in d],
                         [("missing", "NAME"), ("extra", "AAA"), ("extra", "ZED")])

    def test_type_errors(self):
        env = dict(GOOD, PORT="abc", DEBUG="maybe", SITE_URL="nope", SIGNING="")
        d = check_env_text(EXAMPLE, env)
        self.assertEqual([x.key for x in d],
                         ["DEBUG", "PORT", "SIGNING", "SITE_URL"])
        self.assertTrue(all(x.kind == "type_mismatch" for x in d))
        self.assertIn("got abc", [x.message for x in d if x.key == "PORT"][0])

    def test_secret_masking(self):
        env = dict(GOOD, DB_PASSWORD="hunter2raw", SIGNING="", SITE_URL="user:pw@bad")
        env["API_TOKEN"] = "tok-raw-123"
        text = "SIGNING=x # type: secret\nDB_PASSWORD=x # type: int\nSITE_URL=x # type: url\n"
        d = check_env_text(text, {"SIGNING": "", "DB_PASSWORD": "hunter2raw",
                                  "SITE_URL": "user:pw@bad", "API_TOKEN": "tok-raw-123"})
        report = format_report(d)
        for raw in ("hunter2raw", "tok-raw-123", "user:pw@bad"):
            self.assertNotIn(raw, report)
        self.assertIn(MASK, report)

    def test_sensitive_name_without_annotation(self):
        d = check_env_text("MY_SECRET=1 # type: int", {"MY_SECRET": "rawvalue"})
        self.assertNotIn("rawvalue", format_report(d))


if __name__ == "__main__":
    unittest.main()
