import json
import math
import unittest

from repo_ready.d29a_log_redact_128 import (
    MAX_DEPTH,
    MAX_TEXT_LENGTH,
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    RedactionResult,
    RedactionRule,
    redact_json_line,
    redact_record,
    redact_text,
)

# Token-shaped fixtures are assembled at run time so no literal credential is stored.
AWS_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
GH_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_TOKEN = "sk" + "-" + "b" * 24


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer abc.def-123"), f"Bearer {REDACTED}")

    def test_bearer_keyword_case_is_kept(self) -> None:
        self.assertEqual(redact_text("auth bearer xyz"), f"auth bearer {REDACTED}")

    def test_bearer_with_padding_is_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer abcd=="), f"Bearer {REDACTED}")

    def test_bearer_word_without_token_is_untouched(self) -> None:
        self.assertEqual(redact_text("the bearer"), "the bearer")

    def test_bearer_inside_word_is_untouched(self) -> None:
        self.assertEqual(redact_text("xbearer abc"), "xbearer abc")


class TestRedactTextKeyedSecrets(unittest.TestCase):
    def test_api_key_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=XYZ123"), f"api_key={REDACTED}")

    def test_api_key_with_dash_and_quotes_is_redacted(self) -> None:
        self.assertEqual(redact_text('x-api-key: "k9"'), f'x-api-key: "{REDACTED}"')

    def test_password_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2 rest"), f"password={REDACTED} rest")

    def test_client_secret_is_redacted(self) -> None:
        self.assertEqual(redact_text("client_secret: s3cr3t"), f"client_secret: {REDACTED}")

    def test_token_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("token=abc&x=1"), f"token={REDACTED}&x=1")

    def test_key_without_value_is_untouched(self) -> None:
        self.assertEqual(redact_text("password is required"), "password is required")

    def test_placeholder_is_not_redacted_twice(self) -> None:
        text = f"password={REDACTED}"
        self.assertEqual(redact_text(text), text)


class TestRedactTextProviderTokens(unittest.TestCase):
    def test_aws_access_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key {AWS_KEY} end"), f"key {REDACTED} end")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(GH_TOKEN), REDACTED)

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SK_TOKEN), REDACTED)

    def test_short_sk_prefix_is_untouched(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")


class TestRedactTextUrlAndEmail(unittest.TestCase):
    def test_url_credentials_are_redacted(self) -> None:
        self.assertEqual(
            redact_text("postgres://user:pw@db.local/app"),
            f"postgres://{REDACTED}@db.local/app",
        )

    def test_url_without_password_is_untouched(self) -> None:
        self.assertEqual(redact_text("https://example.com/a"), "https://example.com/a")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail a.b+c@ex-ample.co.uk now"), f"mail {REDACTED_EMAIL} now")

    def test_text_without_email_is_untouched(self) -> None:
        self.assertEqual(redact_text("user@localhost"), "user@localhost")

    def test_multiple_secrets_in_one_text(self) -> None:
        text = "Bearer tok1 a@b.io password=pw"
        self.assertEqual(
            redact_text(text), f"Bearer {REDACTED} {REDACTED_EMAIL} password={REDACTED}"
        )


class TestRedactTextBoundaries(unittest.TestCase):
    def test_empty_string_returns_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), "service started on port 8080")

    def test_max_length_text_is_accepted(self) -> None:
        text = "a" * MAX_TEXT_LENGTH
        self.assertEqual(redact_text(text), text)

    def test_text_over_max_length_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("a" * (MAX_TEXT_LENGTH + 1))

    def test_redaction_is_idempotent(self) -> None:
        text = f"Bearer t0k password=pw a@b.io {AWS_KEY}"
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = "Bearer t0k a@b.io"
        self.assertEqual(redact_text(text), redact_text(text))


class TestRedactTextInvalidInput(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"Bearer x")  # type: ignore[arg-type]

    def test_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(["Bearer x"])  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_result_with_redacted_record(self) -> None:
        result = redact_record({"msg": "login a@b.io", "n": 1})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": f"login {REDACTED_EMAIL}", "n": 1})

    def test_input_record_is_not_modified(self) -> None:
        source = {"msg": "a@b.io", "nested": {"password": "pw"}}
        redact_record(source)
        self.assertEqual(source, {"msg": "a@b.io", "nested": {"password": "pw"}})

    def test_sensitive_key_value_is_replaced_entirely(self) -> None:
        result = redact_record({"password": "pw", "api-key": 12345})
        self.assertEqual(result.record, {"password": REDACTED, "api-key": REDACTED})

    def test_sensitive_key_match_is_case_insensitive(self) -> None:
        result = redact_record({"Authorization": "Basic zz", "X_Token": "t"})
        self.assertEqual(result.record, {"Authorization": REDACTED, "X_Token": REDACTED})

    def test_sensitive_container_is_replaced_entirely(self) -> None:
        result = redact_record({"credentials": {"user": "u", "x": [1, 2]}})
        self.assertEqual(result.record, {"credentials": REDACTED})

    def test_sensitive_key_with_none_stays_none(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_nested_and_sequence_values_are_redacted(self) -> None:
        record = {"items": [{"msg": "Bearer abc"}, "x a@b.io", ("password=pw",)]}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "items": [
                    {"msg": f"Bearer {REDACTED}"},
                    f"x {REDACTED_EMAIL}",
                    [f"password={REDACTED}"],
                ]
            },
        )

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"a": None, "b": True, "c": False, "d": 0, "e": -7, "f": 2.5, "g": ""}
        self.assertEqual(redact_record(record).record, record)

    def test_huge_integer_is_passed_through(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"n": big}).record, {"n": big})

    def test_empty_record_is_accepted(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, redaction_count=0, redacted_paths=()))

    def test_empty_nested_containers_are_accepted(self) -> None:
        self.assertEqual(redact_record({"a": {}, "b": []}).record, {"a": {}, "b": []})

    def test_redaction_count_counts_each_secret(self) -> None:
        result = redact_record({"msg": "Bearer t a@b.io", "password": "pw"})
        self.assertEqual(result.redaction_count, 3)

    def test_clean_record_has_no_redactions(self) -> None:
        result = redact_record({"msg": "ok"})
        self.assertEqual(result.redaction_count, 0)
        self.assertEqual(result.redacted_paths, ())

    def test_redacted_paths_are_sorted_and_dotted(self) -> None:
        record = {"z": "a@b.io", "a": {"password": "pw", "m": ["Bearer t"]}}
        result = redact_record(record)
        self.assertEqual(result.redacted_paths, ("a.m[0]", "a.password", "z"))

    def test_sensitive_key_is_one_redaction_regardless_of_subtree(self) -> None:
        result = redact_record({"secret": {"a": "x@y.io", "b": "Bearer t"}})
        self.assertEqual(result.redaction_count, 1)
        self.assertEqual(result.redacted_paths, ("secret",))

    def test_max_depth_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        redact_record(record)

    def test_over_max_depth_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"deep": value})

    def test_self_referencing_record_is_rejected(self) -> None:
        cycle: list = []
        cycle.append(cycle)
        with self.assertRaises(LogRedactError):
            redact_record({"loop": cycle})

    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "text", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_string_nested_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_non_string_key_under_sensitive_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"token": {1: "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_type_is_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"bytes"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_value_under_sensitive_key_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"password": {1, 2}})  # type: ignore[dict-item]

    def test_non_finite_float_is_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_non_finite_float_under_sensitive_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"secret": math.nan})

    def test_oversized_string_in_record_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"v": "a" * (MAX_TEXT_LENGTH + 1)})


class TestRedactJsonLine(unittest.TestCase):
    def test_output_has_sorted_keys_and_compact_separators(self) -> None:
        line = '{ "z": 1, "a": "Bearer tok" }'
        self.assertEqual(redact_json_line(line), f'{{"a":"Bearer {REDACTED}","z":1}}')

    def test_output_is_valid_json_object(self) -> None:
        out = redact_json_line('{"msg": "mail a@b.io", "password": "pw"}')
        self.assertEqual(json.loads(out), {"msg": "mail " + REDACTED_EMAIL, "password": REDACTED})

    def test_same_record_gives_same_line(self) -> None:
        a = redact_json_line('{"b": 2, "a": {"d": 1, "c": 2}}')
        b = redact_json_line('{"a": {"c": 2, "d": 1}, "b": 2}')
        self.assertEqual(a, b)

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_unicode_is_kept(self) -> None:
        self.assertEqual(json.loads(redact_json_line('{"m": "héllo"}')), {"m": "héllo"})

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("", "{", '{"a": }', "not json"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_is_rejected(self) -> None:
        for bad in ("[]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_is_rejected(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_overflowing_float_literal_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": 1e999}')

    def test_deeply_nested_json_is_rejected(self) -> None:
        line = '{"a":' + "[" * 40 + "]" * 40 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_oversized_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("{" + " " * MAX_TEXT_LENGTH + "}")

    def test_non_string_line_is_rejected(self) -> None:
        for bad in (None, b"{}", {}, 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_redacted_line_is_stable_under_reprocessing(self) -> None:
        once = redact_json_line(f'{{"auth": "Bearer t0k", "m": "{AWS_KEY}"}}')
        self.assertEqual(redact_json_line(once), once)


class TestRedactionRule(unittest.TestCase):
    def test_rules_have_names_and_compiled_patterns(self) -> None:
        from repo_ready.d29a_log_redact_128 import RULES

        names = [rule.name for rule in RULES]
        self.assertEqual(len(names), len(set(names)))
        for rule in RULES:
            self.assertIsInstance(rule, RedactionRule)
            self.assertTrue(hasattr(rule.pattern, "subn"))


if __name__ == "__main__":
    unittest.main()
