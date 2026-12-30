import json
import math
import unittest

from repo_ready.d30a_log_redact_058 import (
    EMAIL_REDACTED,
    MAX_DEPTH,
    REDACTED,
    JsonRedaction,
    RecordRedaction,
    TextRedaction,
    redact_json_record,
    redact_record,
    redact_text,
)

# Token-shaped samples are assembled at run time so no literal credential appears in source.
GH_TOKEN = "gh" + "p_" + "A" * 36
AWS_KEY = "AK" + "IA" + "0" * 16
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_TOKEN = "sk" + "-" + "b" * 30


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        result = redact_text("Authorization: Bearer abc.def-ghi_jkl==")
        self.assertEqual(result.text, "Authorization: Bearer " + REDACTED)
        self.assertEqual(result.rules, ("bearer-token",))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz123").text, "Bearer " + REDACTED)

    def test_bearer_without_token_is_untouched(self) -> None:
        result = redact_text("Bearer")
        self.assertEqual(result, TextRedaction("Bearer", ()))

    def test_bearer_requires_word_boundary(self) -> None:
        self.assertEqual(redact_text("Nobearer tokenx").rules, ())


class TestRedactTextTokenShapes(unittest.TestCase):
    def test_github_token(self) -> None:
        result = redact_text("token " + GH_TOKEN + " end")
        self.assertNotIn(GH_TOKEN, result.text)
        self.assertIn("token-shape", result.rules)

    def test_aws_access_key_id(self) -> None:
        self.assertEqual(redact_text("id=" + AWS_KEY).text, "id=" + REDACTED)

    def test_slack_token(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN).text, REDACTED)

    def test_sk_style_key(self) -> None:
        self.assertEqual(redact_text("key " + SK_TOKEN).text, "key " + REDACTED)

    def test_short_sk_word_is_kept(self) -> None:
        self.assertEqual(redact_text("sk-short").rules, ())


class TestRedactTextCredentials(unittest.TestCase):
    def test_password_assignment(self) -> None:
        result = redact_text("password=hunter2 user=bob")
        self.assertEqual(result.text, "password=" + REDACTED + " user=bob")
        self.assertEqual(result.rules, ("credential-assignment",))

    def test_quoted_api_key_json_style(self) -> None:
        result = redact_text('{"api_key": "abc123"}')
        self.assertEqual(result.text, '{"api_key": "' + REDACTED + '"}')

    def test_x_api_key_header(self) -> None:
        self.assertEqual(redact_text("X-API-Key: zzz999").text, "X-API-Key: " + REDACTED)

    def test_secret_and_token_names(self) -> None:
        self.assertEqual(redact_text("client_secret=s3cr3t").text, "client_secret=" + REDACTED)
        self.assertEqual(redact_text("access_token: tok").text, "access_token: " + REDACTED)

    def test_plain_word_without_assignment_is_kept(self) -> None:
        self.assertEqual(redact_text("the password reset page").rules, ())


class TestRedactTextUrlAndEmail(unittest.TestCase):
    def test_url_userinfo_is_removed(self) -> None:
        result = redact_text("connect https://admin:pw123@db.example.org/x")
        self.assertEqual(result.text, "connect https://" + REDACTED + "@db.example.org/x")
        self.assertEqual(result.rules, ("url-credentials",))

    def test_email_address(self) -> None:
        result = redact_text("user jane.doe+ops@mail.example.com logged in")
        self.assertEqual(result.text, "user " + EMAIL_REDACTED + " logged in")
        self.assertEqual(result.rules, ("email-address",))

    def test_email_inside_url_userinfo_not_double_counted(self) -> None:
        result = redact_text("https://u:p@host.example.com")
        self.assertEqual(result.text, "https://" + REDACTED + "@host.example.com")

    def test_no_secrets_returns_input_unchanged(self) -> None:
        text = "GET /index.html 200 in 12ms"
        self.assertEqual(redact_text(text), TextRedaction(text, ()))

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction("", ()))

    def test_rules_are_sorted_and_unique(self) -> None:
        result = redact_text("a@b.example.com a@b.example.com password=x Bearer tok")
        self.assertEqual(result.rules, ("bearer-token", "credential-assignment", "email-address"))

    def test_redaction_is_deterministic(self) -> None:
        text = "password=x mail=a@b.example.com"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"bytes", 5, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]

    def test_rejects_str_subclass(self) -> None:
        class Sub(str):
            pass

        with self.assertRaises(TypeError):
            redact_text(Sub("x"))  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_secret_keys_are_replaced_regardless_of_type(self) -> None:
        result = redact_record({"password": "x", "api_key": 12345, "nested": {"Auth-Token": ["a"]}})
        self.assertEqual(result.record["password"], REDACTED)
        self.assertEqual(result.record["api_key"], REDACTED)
        self.assertEqual(result.record["nested"]["Auth-Token"], REDACTED)
        self.assertEqual(result.rules, ("secret-key",))

    def test_none_secret_value_stays_none(self) -> None:
        self.assertIsNone(redact_record({"token": None}).record["token"])

    def test_string_values_are_scanned(self) -> None:
        result = redact_record({"msg": "hi bob@example.com", "n": 1, "ok": True, "f": 1.5})
        self.assertEqual(result.record, {"f": 1.5, "msg": "hi " + EMAIL_REDACTED, "n": 1, "ok": True})
        self.assertEqual(result.rules, ("email-address",))

    def test_keys_are_sorted_in_result(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": {"y": 1, "b": 2}})
        self.assertEqual(list(result.record), ["a", "m", "z"])
        self.assertEqual(list(result.record["m"]), ["b", "y"])

    def test_lists_and_tuples_are_walked(self) -> None:
        result = redact_record({"items": ["x@y.example.com", ("Bearer abc",)]})
        self.assertEqual(result.record["items"], [EMAIL_REDACTED, ["Bearer " + REDACTED]])

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RecordRedaction({}, ()))

    def test_input_is_not_modified(self) -> None:
        original = {"password": "x", "list": ["a"]}
        redact_record(original)
        self.assertEqual(original, {"password": "x", "list": ["a"]})

    def test_non_secret_key_name_substrings_are_kept(self) -> None:
        self.assertEqual(redact_record({"status": "ok", "latency": 3}).rules, ())

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "x", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_key(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_rejects_unsupported_value_type(self) -> None:
        for bad in (object(), {1, 2}, b"raw"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_rejects_non_finite_float(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"v": bad})

    def test_large_int_is_accepted_without_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).record["v"], big)

    def test_depth_limit(self) -> None:
        nested: dict = {"leaf": 1}
        for _ in range(MAX_DEPTH + 5):
            nested = {"n": nested}
        with self.assertRaises(ValueError):
            redact_record(nested)

    def test_cycle_is_rejected(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            redact_record(cyclic)

    def test_depth_at_limit_is_accepted(self) -> None:
        nested: dict = {"leaf": 1}
        for _ in range(MAX_DEPTH - 2):
            nested = {"n": nested}
        redact_record(nested)


class TestRedactJsonRecord(unittest.TestCase):
    def test_canonical_output(self) -> None:
        result = redact_json_record('{"b": 1, "a": {"token": "t", "msg": "Bearer xyz"}}')
        self.assertEqual(
            result.json,
            '{"a":{"msg":"Bearer ' + REDACTED + '","token":"' + REDACTED + '"},"b":1}',
        )
        self.assertEqual(result.rules, ("bearer-token", "secret-key"))

    def test_output_is_valid_json_and_stable(self) -> None:
        line = '{"x": "héllo", "email": "a@b.example.com"}'
        first = redact_json_record(line)
        self.assertIsInstance(first, JsonRedaction)
        self.assertEqual(json.loads(first.json)["x"], "héllo")
        self.assertEqual(first, redact_json_record(line))

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_record("{}"), JsonRedaction("{}", ()))

    def test_malformed_json_raises_value_error(self) -> None:
        for bad in ("{", "", "not json", '{"a": 1,}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_record(bad)

    def test_non_object_documents_rejected(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_record(bad)

    def test_non_finite_constants_rejected(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}', '{"v": 1e400}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_record(bad)

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_record(bad)  # type: ignore[arg-type]

    def test_deeply_nested_json_is_rejected_cleanly(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(ValueError):
            redact_json_record('{"v": ' + line + "}")


if __name__ == "__main__":
    unittest.main()
