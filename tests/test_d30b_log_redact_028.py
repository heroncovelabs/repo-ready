import json
import unittest

from repo_ready.d30b_log_redact_028 import (
    MAX_DEPTH,
    REDACTED,
    RedactionFinding,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GH_TOKEN = "ghp_" + "a" * 36
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_TOKEN = "sk-" + "b" * 24


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        result = redact_text("Authorization: Bearer abc.DEF-123_x~y+/==")
        self.assertEqual(result.text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.findings, (RedactionFinding("", "bearer_token", 1),))

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123").text, f"bearer {REDACTED}")

    def test_basic_credentials_are_redacted(self) -> None:
        result = redact_text("Basic dXNlcjpwYXNzd29yZA==")
        self.assertEqual(result.text, f"Basic {REDACTED}")
        self.assertEqual(result.findings[0].rule, "basic_credentials")

    def test_aws_access_key_is_redacted(self) -> None:
        result = redact_text(f"key={AWS_KEY} end")
        self.assertNotIn(AWS_KEY, result.text)
        self.assertIn("provider_api_key", [f.rule for f in result.findings])

    def test_github_slack_and_sk_tokens_are_redacted(self) -> None:
        for token in (GH_TOKEN, SLACK_TOKEN, SK_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_text(f"tok {token} done")
                self.assertEqual(result.text, f"tok {REDACTED} done")

    def test_provider_key_inside_word_is_not_redacted(self) -> None:
        text = "xsk-" + "b" * 24
        self.assertEqual(redact_text(text).text, text)

    def test_key_value_secret_keeps_name_and_quotes(self) -> None:
        result = redact_text("password='hunter2' api_key=zzz111 token: abc")
        self.assertEqual(result.text, f"password='{REDACTED}' api_key={REDACTED} token: {REDACTED}")
        self.assertEqual(result.findings[0].count, 3)

    def test_key_value_secret_accepts_dash_and_camel_forms(self) -> None:
        self.assertEqual(redact_text("access-token=abc").text, f"access-token={REDACTED}")
        self.assertEqual(redact_text("passwd=abc").text, f"passwd={REDACTED}")

    def test_email_is_redacted(self) -> None:
        result = redact_text("user first.last+tag@mail.example.org logged in")
        self.assertEqual(result.text, f"user {REDACTED} logged in")
        self.assertEqual(result.findings, (RedactionFinding("", "email_address", 1),))

    def test_url_credentials_keep_scheme_and_host(self) -> None:
        result = redact_text("connect https://admin:s3cret@db.internal:5432/app")
        self.assertEqual(result.text, f"connect https://{REDACTED}@db.internal:5432/app")
        self.assertEqual(result.findings[0].rule, "url_credentials")

    def test_plain_text_is_unchanged_with_no_findings(self) -> None:
        result = redact_text("request finished in 12ms, status=200")
        self.assertEqual(result.text, "request finished in 12ms, status=200")
        self.assertEqual(result.findings, ())
        self.assertFalse(result.redacted)

    def test_empty_string_is_unchanged(self) -> None:
        result = redact_text("")
        self.assertEqual(result.text, "")
        self.assertEqual(result.findings, ())

    def test_already_redacted_text_is_not_counted_again(self) -> None:
        text = f"token={REDACTED} Bearer {REDACTED}"
        result = redact_text(text)
        self.assertEqual(result.text, text)
        self.assertEqual(result.findings, ())

    def test_redaction_is_deterministic(self) -> None:
        text = f"a@b.co {AWS_KEY} Bearer xyz password=1"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_result_is_redaction_result(self) -> None:
        result = redact_text("x")
        self.assertIsInstance(result, RedactionResult)
        self.assertIsNone(result.record)

    def test_text_rejects_non_str(self) -> None:
        for bad in (None, b"Bearer abc", 1, ["Bearer abc"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)


class TestRedactRecord(unittest.TestCase):
    def test_string_values_are_redacted_recursively(self) -> None:
        result = redact_record({"msg": "ok a@b.io", "nested": {"auth": "Bearer tok"}, "items": ["Bearer z"]})
        self.assertEqual(
            result.record,
            {"msg": f"ok {REDACTED}", "nested": {"auth": f"Bearer {REDACTED}"}, "items": [f"Bearer {REDACTED}"]},
        )
        self.assertEqual(
            result.findings,
            (
                RedactionFinding("items[0]", "bearer_token", 1),
                RedactionFinding("msg", "email_address", 1),
                RedactionFinding("nested.auth", "bearer_token", 1),
            ),
        )

    def test_secret_named_keys_are_redacted_whatever_the_value(self) -> None:
        record = {"apiKey": "abc", "Client_Secret": "s", "password": 12345, "x-access-token": 1.5, "user": "bob"}
        result = redact_record(record)
        self.assertEqual(result.record["apiKey"], REDACTED)
        self.assertEqual(result.record["Client_Secret"], REDACTED)
        self.assertEqual(result.record["password"], REDACTED)
        self.assertEqual(result.record["x-access-token"], REDACTED)
        self.assertEqual(result.record["user"], "bob")
        self.assertEqual(
            [f.path for f in result.findings],
            ["Client_Secret", "apiKey", "password", "x-access-token"],
        )

    def test_secret_key_with_none_or_bool_is_left_alone(self) -> None:
        result = redact_record({"token": None, "secret": True})
        self.assertIsNone(result.record["token"])
        self.assertIs(result.record["secret"], True)
        self.assertEqual(result.findings, ())

    def test_secret_key_already_redacted_is_not_counted(self) -> None:
        result = redact_record({"password": REDACTED})
        self.assertEqual(result.findings, ())

    def test_secret_key_with_nested_object_is_walked(self) -> None:
        result = redact_record({"credentials": {"user": "a@b.io"}})
        self.assertEqual(result.record, {"credentials": {"user": REDACTED}})
        self.assertEqual(result.findings, (RedactionFinding("credentials.user", "email_address", 1),))

    def test_output_keys_are_sorted_and_input_not_mutated(self) -> None:
        source = {"z": 1, "a": {"y": "x", "b": "c"}}
        result = redact_record(source)
        self.assertEqual(list(result.record), ["a", "z"])
        self.assertEqual(list(result.record["a"]), ["b", "y"])
        self.assertEqual(source, {"z": 1, "a": {"y": "x", "b": "c"}})

    def test_empty_record_and_empty_nesting(self) -> None:
        self.assertEqual(redact_record({}).record, {})
        self.assertEqual(redact_record({"a": [], "b": {}}).record, {"a": [], "b": {}})

    def test_scalars_pass_through_unchanged(self) -> None:
        big = 10**400
        record = {"n": 0, "f": -0.5, "b": False, "none": None, "big": big}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.findings, ())

    def test_tuples_are_accepted_as_lists(self) -> None:
        self.assertEqual(redact_record({"a": ("x", "b@c.io")}).record, {"a": ["x", REDACTED]})

    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)

    def test_non_str_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})

    def test_mixed_keys_are_rejected_before_sorting(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": 1, 2: "x"})

    def test_unsupported_value_types_are_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"bytes"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_record({"a": bad})

    def test_unsupported_value_under_secret_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"token": object()})

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_record({"a": [bad]})

    def test_depth_limit_is_enforced(self) -> None:
        deep: dict = {}
        node = deep
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(ValueError):
            redact_record(deep)

    def test_cycle_hits_depth_limit(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            redact_record(cyclic)

    def test_depth_at_limit_is_allowed(self) -> None:
        node: dict = {"leaf": "ok"}
        for _ in range(MAX_DEPTH - 1):
            node = {"n": node}
        self.assertEqual(redact_record(node).findings, ())


class TestRedactJsonLine(unittest.TestCase):
    def test_line_is_redacted_and_canonicalised(self) -> None:
        line = '{"zeta": 1, "msg": "Bearer abc", "auth": {"password": "p"}, "alpha": "u@x.io"}'
        result = redact_json_line(line)
        expected = {"alpha": REDACTED, "auth": {"password": REDACTED}, "msg": f"Bearer {REDACTED}", "zeta": 1}
        self.assertEqual(result.record, expected)
        self.assertEqual(result.text, json.dumps(expected, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        self.assertEqual(len(result.findings), 3)

    def test_output_is_valid_json_round_trip(self) -> None:
        result = redact_json_line('{"msg": "héllo a@b.io"}')
        self.assertEqual(json.loads(result.text), {"msg": f"héllo {REDACTED}"})
        self.assertIn("héllo", result.text)

    def test_unicode_escape_input_is_parsed(self) -> None:
        self.assertEqual(redact_json_line('{"m": "\\u00e9"}').record, {"m": "é"})

    def test_same_line_gives_same_output(self) -> None:
        line = '{"b": "Bearer x", "a": "c@d.io"}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_trailing_newline_is_accepted(self) -> None:
        self.assertEqual(redact_json_line('{"a": 1}\n').record, {"a": 1})

    def test_empty_or_blank_line_is_rejected(self) -> None:
        for bad in ("", "   ", "\n"):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_invalid_json_is_rejected(self) -> None:
        for bad in ('{"a": ', "not json", '{"a": 1} {"b": 2}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_finite_constants_are_rejected(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_str_line_is_rejected(self) -> None:
        for bad in (None, b'{"a": 1}', {"a": 1}, 1):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)


class TestRedactionFinding(unittest.TestCase):
    def test_valid_finding(self) -> None:
        finding = RedactionFinding("a.b", "email_address", 2)
        self.assertEqual((finding.path, finding.rule, finding.count), ("a.b", "email_address", 2))

    def test_invalid_types_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            RedactionFinding(1, "r", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionFinding("p", None, 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionFinding("p", "r", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionFinding("p", "r", 1.0)  # type: ignore[arg-type]

    def test_count_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            RedactionFinding("p", "r", 0)
        with self.assertRaises(ValueError):
            RedactionFinding("p", "r", -1)


if __name__ == "__main__":
    unittest.main()
