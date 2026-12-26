import json
import unittest
from dataclasses import FrozenInstanceError

import pytest

from repo_ready.env_contract_checker_d26o7c_130 import (
    KINDS,
    MASK,
    TYPES,
    EnvContractReport,
    EnvExampleError,
    EnvKey,
    check_env_contract,
    is_sensitive_name,
    mask_value,
    parse_env_example,
)

EXAMPLE = """\
# Service settings

APP_NAME="demo app"
PORT=8080 # type: int
DEBUG=false # type: bool
BASE_URL=https://example.com # type: url
SIGNING=changeme # type: secret
REGION=eu # optional
"""

VALID = {
    "APP_NAME": "shop",
    "PORT": "9000",
    "DEBUG": "true",
    "BASE_URL": "https://shop.example.com:8443/api",
    "SIGNING": "raw-signing-value",
    "REGION": "us",
}


def summarize(report: EnvContractReport) -> list[tuple[str, str]]:
    return [(finding.kind, finding.variable) for finding in report.findings]


def parse_one(line: str) -> EnvKey:
    (key,) = parse_env_example(line)
    return key


def all_output(report: EnvContractReport) -> str:
    """Every textual form a report can take."""
    return "\n".join([report.render(), json.dumps(report.to_dict()), repr(report), str(report)])


class TestParseEnvExample(unittest.TestCase):
    def test_parses_keys_in_file_order(self) -> None:
        self.assertEqual(
            parse_env_example(EXAMPLE),
            (
                EnvKey("APP_NAME", 3, None, True, "demo app"),
                EnvKey("PORT", 4, "int", True, "8080"),
                EnvKey("DEBUG", 5, "bool", True, "false"),
                EnvKey("BASE_URL", 6, "url", True, "https://example.com"),
                EnvKey("SIGNING", 7, "secret", True, "changeme"),
                EnvKey("REGION", 8, None, False, "eu"),
            ),
        )

    def test_empty_and_comment_only_text_has_no_keys(self) -> None:
        for text in ("", "\n\n", "# note\n   # type: int\n"):
            with self.subTest(text=text):
                self.assertEqual(parse_env_example(text), ())

    def test_values(self) -> None:
        cases = {
            "K=": "",
            "K=plain": "plain",
            "K =  spaced out  ": "spaced out",
            "export K=v": "v",
            "K=a=b": "a=b",
            "K=a#b": "a#b",
            "K=#fff": "#fff",
            "K=v # note": "v",
            "K='a # b' # note": "a # b",
            'K="a # b"# note': "a # b",
            "K=''": "",
            r"K='raw\n'": r"raw\n",
            r'K="a\nb\t\"q\" \\ \$x \z"': 'a\nb\t"q" \\ $x \\z',
            "K=it's": "it's",
            "K=\"it's\"": "it's",
            "K=grüße-日本": "grüße-日本",
            "K=a\u2028b": "a\u2028b",
        }
        for line, expected in cases.items():
            with self.subTest(line=line):
                self.assertEqual(parse_one(line).example, expected)

    def test_every_type_annotation(self) -> None:
        for name in TYPES:
            for line in (f"K=v # type: {name}", f"K='v' #type:{name}", f"K= # Type: {name.upper()}", f"K=# type: {name}"):
                with self.subTest(line=line):
                    self.assertEqual(parse_one(line).type, name)

    def test_annotation_alongside_description(self) -> None:
        self.assertEqual(parse_one("K=1 # type: int the port").type, "int")
        self.assertEqual(parse_one("K=1 # the port # type: int").type, "int")
        self.assertIsNone(parse_one("K=1 # content type: json").type)

    def test_annotation_inside_quotes_is_part_of_the_value(self) -> None:
        key = parse_one("K='x # type: int'")
        self.assertIsNone(key.type)
        self.assertEqual(key.example, "x # type: int")

    def test_optional_marker(self) -> None:
        for comment in ("# optional", "# type: int, optional", "# Optional # type: int", "# type: int # optional"):
            with self.subTest(comment=comment):
                self.assertFalse(parse_one(f"K=1 {comment}").required)
        for comment in ("", "# type: int", "# not optional", "# optionally set"):
            with self.subTest(comment=comment):
                self.assertTrue(parse_one(f"K=1 {comment}").required)

    def test_bom_and_newline_styles(self) -> None:
        keys = parse_env_example("\ufeffA=1\r\nB=2\rC=3\n")
        self.assertEqual([(key.name, key.example, key.line) for key in keys], [("A", "1", 1), ("B", "2", 2), ("C", "3", 3)])

    def test_unusable_lines_raise_without_quoting_them(self) -> None:
        cases = {
            "hunter2": "not a KEY=VALUE assignment",
            "=hunter2": "not a KEY=VALUE assignment",
            "1K=hunter2": "not a KEY=VALUE assignment",
            "MY-KEY=hunter2": "not a KEY=VALUE assignment",
            "K='hunter2": "unterminated",
            'K="hunter2\\"': "unterminated",
            'K="hunter2" tail': "unexpected text",
            "K=hunter2 # type: float": "unknown type annotation",
            "K=x # type: hunter2": "unknown type annotation",
            "K=hunter2 # type:": "unknown type annotation",
            "K=hunter2 # type: int # type: bool": "more than one type annotation",
            "OK=hunter2": "OK is already defined on line 1",
        }
        for line, reason in cases.items():
            with self.subTest(line=line):
                with pytest.raises(EnvExampleError, match=reason) as caught:
                    parse_env_example(f"OK=1\n{line}\n")
                self.assertEqual(caught.value.line, 2)
                self.assertTrue(str(caught.value).startswith("line 2: "))
                self.assertNotIn("hunter2", str(caught.value))

    def test_non_string_text_raises(self) -> None:
        with pytest.raises(TypeError, match="env example must be a string, got bytes"):
            parse_env_example(b"A=1")  # type: ignore[arg-type]


class TestValidConfigs(unittest.TestCase):
    def test_valid_candidate(self) -> None:
        report = check_env_contract(EXAMPLE, VALID)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: ok")
        self.assertEqual(report.to_dict(), {"ok": True, "findings": []})

    def test_empty_contract_and_candidate(self) -> None:
        self.assertTrue(check_env_contract("", {}).ok)

    def test_optional_key_may_be_absent_or_empty(self) -> None:
        example = "PORT=1 # type: int, optional"
        self.assertTrue(check_env_contract(example, {}).ok)
        self.assertTrue(check_env_contract(example, {"PORT": ""}).ok)


class TestMissingAndExtraKeys(unittest.TestCase):
    def test_missing_required_key(self) -> None:
        candidate = {name: value for name, value in VALID.items() if name != "PORT"}
        (finding,) = check_env_contract(EXAMPLE, candidate).findings
        self.assertEqual((finding.kind, finding.variable, finding.line, finding.value), ("missing_key", "PORT", 4, ""))
        self.assertEqual(finding.message, "'PORT' is required (line 4) but not set")

    def test_empty_required_key_is_missing(self) -> None:
        (finding,) = check_env_contract(EXAMPLE, {**VALID, "PORT": ""}).findings
        self.assertEqual(finding.kind, "missing_key")
        self.assertEqual(finding.message, "'PORT' is required (line 4) but empty")

    def test_extra_key(self) -> None:
        (finding,) = check_env_contract(EXAMPLE, {**VALID, "LEGACY": "x"}).findings
        self.assertEqual((finding.kind, finding.variable, finding.line), ("extra_key", "LEGACY", 0))
        self.assertEqual(finding.message, "'LEGACY' is not documented in .env.example, got <1 character>")

    def test_names_are_case_sensitive(self) -> None:
        report = check_env_contract("PORT=1", {"port": "1"})
        self.assertEqual(summarize(report), [("missing_key", "PORT"), ("extra_key", "port")])

    def test_ignore_accepts_undocumented_names_only(self) -> None:
        candidate = {"PORT": "x", "PATH": "/bin", "LC_ALL": "C", "OTHER": "1"}
        report = check_env_contract("PORT=1 # type: int", candidate, ignore=("PATH", "LC_*", "PORT"))
        self.assertEqual(summarize(report), [("extra_key", "OTHER"), ("type_mismatch", "PORT")])

    def test_control_characters_in_names_are_escaped(self) -> None:
        report = check_env_contract("", {"A\nB": "x"})
        self.assertEqual(len(report.render().splitlines()), 2)


class TestTypeMismatches(unittest.TestCase):
    CASES = {
        "int": (
            ("0", "-5", "+7", "007", "9" * 5000),
            ("abc", "1.5", "1e3", "0x10", " 1", "1\n", "1_000", "٣", "-"),
        ),
        "bool": (
            ("true", "FALSE", "1", "0", "yes", "No", "on", "off"),
            ("maybe", "2", "t", " true"),
        ),
        "url": (
            ("http://localhost", "https://example.com:65535/a?b=c#d", "postgres://u:p@db/x", "http://[::1]:80/"),
            (
                "example.com",
                "/path",
                "http://",
                "http://:80",
                "//host/x",
                "http://h:99999",
                "http://h:0",
                "http://h:port",
                "http://[bad",
                "http://a b",
            ),
        ),
        "secret": (("anything at all", " ", "123"), ()),
    }

    def test_accepted_and_rejected_values(self) -> None:
        self.assertEqual(set(self.CASES), set(TYPES))
        for name, (accepted, rejected) in self.CASES.items():
            for value in accepted:
                with self.subTest(type=name, accepted=value[:40]):
                    self.assertTrue(check_env_contract(f"K= # type: {name}", {"K": value}).ok)
            for value in rejected:
                with self.subTest(type=name, rejected=value):
                    report = check_env_contract(f"K= # type: {name}", {"K": value})
                    self.assertEqual(summarize(report), [("type_mismatch", "K")])

    def test_mismatch_details(self) -> None:
        (finding,) = check_env_contract(EXAMPLE, {**VALID, "PORT": "eighty"}).findings
        self.assertEqual((finding.line, finding.value), (4, "<6 characters>"))
        self.assertEqual(finding.message, "'PORT' must be of type int (line 4), got <6 characters>")

    def test_unannotated_key_accepts_any_text(self) -> None:
        self.assertTrue(check_env_contract("K=1", {"K": "ünï cödé"}).ok)


class TestMasking(unittest.TestCase):
    RAW = "s3cr3t-Raw-Value"

    def test_sensitive_names(self) -> None:
        for name in (
            "DB_PASSWORD", "db_passwd", "GITHUB_TOKEN", "CLIENT_SECRET", "API_KEY", "APIKEY", "apiKey",
            "AWS_ACCESS_KEY_ID", "PRIVATE_KEY", "auth-header", "GOOGLE_CREDENTIALS", "SENTRY_DSN",
            "MYTOKENS", "passWord", "KEY",
        ):
            with self.subTest(name=name):
                self.assertTrue(is_sensitive_name(name))
        for name in ("PORT", "MONKEY", "AUTHOR", "COMPASS", "KEYBOARD", "PATH", ""):
            with self.subTest(name=name):
                self.assertFalse(is_sensitive_name(name))

    def test_key_sensitivity_comes_from_type_or_name(self) -> None:
        self.assertTrue(EnvKey("SIGNING", 1, "secret").sensitive)
        self.assertTrue(EnvKey("API_KEY", 1, "url").sensitive)
        self.assertFalse(EnvKey("PORT", 1, "int").sensitive)

    def test_mask_value(self) -> None:
        self.assertEqual(mask_value("a", sensitive=True), MASK)
        self.assertEqual(mask_value("a" * 500, sensitive=True), MASK)
        self.assertEqual(mask_value("", sensitive=False), "<0 characters>")
        self.assertEqual(mask_value("a", sensitive=False), "<1 character>")

    def test_sensitive_name_with_type_mismatch_is_masked(self) -> None:
        for name in TYPES[:3]:
            with self.subTest(type=name):
                report = check_env_contract(f"API_TOKEN= # type: {name}", {"API_TOKEN": self.RAW})
                self.assertEqual(report.findings[0].kind, "type_mismatch")
                self.assertEqual(report.findings[0].value, MASK)
                self.assertNotIn(self.RAW, all_output(report))

    def test_extra_sensitive_key_is_masked(self) -> None:
        report = check_env_contract("", {"OLD_PASSWORD": self.RAW})
        self.assertEqual(report.findings[0].message, f"'OLD_PASSWORD' is not documented in .env.example, got {MASK}")
        self.assertNotIn(self.RAW, all_output(report))

    def test_secret_annotated_values_never_appear(self) -> None:
        example = f"SIGNING={self.RAW} # type: secret\nPORT=1 # type: int\n"
        for candidate in ({"SIGNING": self.RAW}, {"SIGNING": self.RAW, "PORT": "x"}, {"SIGNING": ""}, {}):
            with self.subTest(names=sorted(candidate)):
                report = check_env_contract(example, candidate)
                self.assertFalse(report.ok)
                self.assertNotIn(self.RAW, all_output(report))

    def test_secret_pasted_into_a_plain_variable_never_appears(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PORT": self.RAW, "EXTRA": self.RAW})
        self.assertEqual(len(report.findings), 2)
        self.assertNotIn(self.RAW, all_output(report))

    def test_repr_of_parsed_key_hides_the_example_value(self) -> None:
        self.assertNotIn(self.RAW, repr(parse_env_example(f"SIGNING={self.RAW} # type: secret")))


class TestReport(unittest.TestCase):
    def test_order_is_independent_of_mapping_order(self) -> None:
        example = "B=\nA=\nN= # type: int\nM= # type: int\n"
        items = [("Z", "1"), ("N", "x"), ("Y", "1"), ("M", "x")]
        report = check_env_contract(example, dict(items))
        self.assertEqual(
            summarize(report),
            [
                ("missing_key", "A"),
                ("missing_key", "B"),
                ("extra_key", "Y"),
                ("extra_key", "Z"),
                ("type_mismatch", "M"),
                ("type_mismatch", "N"),
            ],
        )
        self.assertEqual(list(dict.fromkeys(finding.kind for finding in report.findings)), list(KINDS))
        reordered = check_env_contract(example, dict(reversed(items)))
        self.assertEqual(all_output(report), all_output(reordered))

    def test_render_and_to_dict(self) -> None:
        report = check_env_contract("PORT=1 # type: int", {"PORT": "x"})
        message = "'PORT' must be of type int (line 1), got <1 character>"
        self.assertEqual(report.render(), f"env contract: 1 violation(s)\n  [type_mismatch] {message}")
        self.assertEqual(
            report.to_dict(),
            {
                "ok": False,
                "findings": [
                    {"kind": "type_mismatch", "variable": "PORT", "line": 1, "value": "<1 character>", "message": message}
                ],
            },
        )

    def test_findings_are_frozen(self) -> None:
        (finding,) = check_env_contract("A=1", {}).findings
        with pytest.raises(FrozenInstanceError):
            finding.kind = "other"  # type: ignore[misc]


class TestInvalidArguments(unittest.TestCase):
    def test_wrong_types(self) -> None:
        cases = (
            ([("A", "1")], (), "candidate must be a mapping, got list"),
            (None, (), "candidate must be a mapping, got NoneType"),
            ({1: "1"}, (), "candidate names must be strings, got int"),
            ({"A": 987654}, (), "candidate value of 'A' must be a string, got int"),
            ({}, "PATH", "ignore must be an iterable of patterns, got str"),
            ({}, None, "ignore must be an iterable of patterns, got NoneType"),
            ({}, (1,), "ignore patterns must be strings, got int"),
        )
        for candidate, ignore, message in cases:
            with self.subTest(message=message):
                with pytest.raises(TypeError) as caught:
                    check_env_contract("", candidate, ignore=ignore)  # type: ignore[arg-type]
                self.assertEqual(str(caught.value), message)

    def test_unusable_names_are_not_echoed(self) -> None:
        for name in ("", "TOKEN=hunter2"):
            with self.subTest(name=name):
                with pytest.raises(ValueError, match="must be non-empty") as caught:
                    check_env_contract("", {name: "x"})
                self.assertNotIn("hunter2", str(caught.value))

    def test_malformed_example_propagates(self) -> None:
        with pytest.raises(EnvExampleError, match="line 1: not a KEY=VALUE assignment"):
            check_env_contract("nonsense", {})


if __name__ == "__main__":
    unittest.main()
