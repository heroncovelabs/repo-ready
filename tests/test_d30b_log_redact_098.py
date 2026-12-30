import dataclasses
import json
import unittest

from repo_ready.d30b_log_redact_098 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_log_line,
    redact_record,
    redact_text,
)

# Credential-shaped fixtures are assembled at run time so no literal secret appears in source.
AWS_KEY = "AKIA" + "A" * 16
GH_TOKEN = "ghp_" + "b" * 36
SLACK_TOKEN = "xoxb-" + "1" * 12
SK_TOKEN = "sk-" + "c" * 20
BEARER_VALUE = "eyJ" + "x" * 20 + "."


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_replaced(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER_VALUE), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc123"), f"bearer {REDACTED}")

    def test_bearer_keeps_base64_padding(self) -> None:
        self.assertEqual(redact_text("Bearer abcdef=="), f"Bearer {REDACTED}")

    def test_bearer_without_token_is_untouched(self) -> None:
        self.assertEqual(redact_text("Bearer"), "Bearer")
        self.assertEqual(redact_text("Bearer [REDACTED]"), "Bearer [REDACTED]")

    def test_word_containing_bearer_is_untouched(self) -> None:
        self.assertEqual(redact_text("Bearers abc"), "Bearers abc")


class TestRedactTextApiKeys(unittest.TestCase):
    def test_aws_access_key(self) -> None:
        self.assertEqual(redact_text(f"id={AWS_KEY} ok"), f"id={REDACTED} ok")

    def test_github_token(self) -> None:
        self.assertEqual(redact_text(f"token {GH_TOKEN}"), f"token {REDACTED}")

    def test_slack_token(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_token(self) -> None:
        self.assertEqual(redact_text(f"key {SK_TOKEN}!"), f"key {REDACTED}!")

    def test_short_sk_prefix_is_untouched(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_key_shape_inside_longer_word_is_untouched(self) -> None:
        self.assertEqual(redact_text("x" + AWS_KEY), "x" + AWS_KEY)


class TestRedactTextKeyValue(unittest.TestCase):
    def test_api_key_assignment(self) -> None:
        self.assertEqual(redact_text("api_key=hunter2&x=1"), f"api_key={REDACTED}&x=1")

    def test_json_style_password(self) -> None:
        self.assertEqual(redact_text('"password": "s3cret"'), f'"password": "{REDACTED}"')

    def test_colon_separator_with_secret(self) -> None:
        self.assertEqual(redact_text("client_secret: abc123 next"), f"client_secret: {REDACTED} next")

    def test_access_token_and_passwd(self) -> None:
        self.assertEqual(redact_text("access-token=zz passwd=yy"), f"access-token={REDACTED} passwd={REDACTED}")

    def test_already_redacted_value_is_stable(self) -> None:
        text = f"password={REDACTED}"
        self.assertEqual(redact_text(text), text)

    def test_non_secret_key_is_untouched(self) -> None:
        self.assertEqual(redact_text("user=alice retries=3"), "user=alice retries=3")

    def test_key_name_must_be_whole_word(self) -> None:
        self.assertEqual(redact_text("mytoken=abc"), "mytoken=abc")


class TestRedactTextUrlAndEmail(unittest.TestCase):
    def test_url_credentials(self) -> None:
        self.assertEqual(
            redact_text("https://bob:pw123@example.com/x"),
            f"https://{REDACTED}@example.com/x",
        )

    def test_url_without_password_is_untouched(self) -> None:
        self.assertEqual(redact_text("https://example.com/x"), "https://example.com/x")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@mail.example.org now"), f"mail {REDACTED} now")

    def test_email_needs_tld(self) -> None:
        self.assertEqual(redact_text("a@localhost"), "a@localhost")

    def test_plain_text_passes_through(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), "service started on port 8080")

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_redaction_is_deterministic(self) -> None:
        text = f"Bearer {BEARER_VALUE} {GH_TOKEN} a@b.io password=p"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_str_subclass_is_accepted(self) -> None:
        class Sub(str):
            pass

        self.assertEqual(redact_text(Sub("ok")), "ok")


class TestRedactTextErrors(unittest.TestCase):
    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(b"Bearer abc")  # type: ignore[arg-type]

    def test_none_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(None)  # type: ignore[arg-type]

    def test_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_text(["x"])  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_frozen_result(self) -> None:
        result = redact_record({})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result, RedactionResult(record={}, redacted_paths=()))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.record = {}  # type: ignore[misc]

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}).record, {})

    def test_top_level_strings_redacted(self) -> None:
        result = redact_record({"msg": f"hi {GH_TOKEN}", "level": "info"})
        self.assertEqual(result.record, {"msg": f"hi {REDACTED}", "level": "info"})
        self.assertEqual(result.redacted_paths, ("/msg",))

    def test_input_is_not_mutated(self) -> None:
        source = {"msg": "a@b.io", "nested": {"x": [f"Bearer {BEARER_VALUE}"]}}
        before = json.dumps(source, sort_keys=True)
        redact_record(source)
        self.assertEqual(json.dumps(source, sort_keys=True), before)

    def test_nested_paths_use_json_pointer(self) -> None:
        result = redact_record({"a": {"b": ["ok", "mail x@y.com"]}, "c/d": "x@y.com", "e~f": "x@y.com"})
        self.assertEqual(result.redacted_paths, ("/a/b/1", "/c~1d", "/e~0f"))

    def test_paths_sorted_and_unique(self) -> None:
        result = redact_record({"z": "x@y.com", "a": "x@y.com", "m": ["x@y.com", "x@y.com"]})
        self.assertEqual(result.redacted_paths, ("/a", "/m/0", "/m/1", "/z"))

    def test_sensitive_key_scalar_replaced(self) -> None:
        result = redact_record({"password": "p", "api_key": 12345, "accessToken": "t", "ok": 1})
        self.assertEqual(
            result.record,
            {"password": REDACTED, "api_key": REDACTED, "accessToken": REDACTED, "ok": 1},
        )
        self.assertEqual(result.redacted_paths, ("/accessToken", "/api_key", "/password"))

    def test_sensitive_key_bool_replaced(self) -> None:
        self.assertEqual(redact_record({"secret": True}).record, {"secret": REDACTED})

    def test_sensitive_key_null_is_kept(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.redacted_paths, ())

    def test_sensitive_key_already_redacted_not_reported(self) -> None:
        result = redact_record({"token": REDACTED})
        self.assertEqual(result.redacted_paths, ())

    def test_sensitive_key_container_is_walked(self) -> None:
        result = redact_record({"authorization": {"scheme": "Bearer " + BEARER_VALUE}})
        self.assertEqual(result.record, {"authorization": {"scheme": f"Bearer {REDACTED}"}})
        self.assertEqual(result.redacted_paths, ("/authorization/scheme",))

    def test_non_sensitive_similar_keys_untouched(self) -> None:
        result = redact_record({"token_count": 5, "tokens": 2, "monkey": "x"})
        self.assertEqual(result.record, {"token_count": 5, "tokens": 2, "monkey": "x"})
        self.assertEqual(result.redacted_paths, ())

    def test_numbers_bools_none_pass_through(self) -> None:
        record = {"i": 10**30, "f": 1.5, "t": True, "n": None, "neg": -0.0}
        self.assertEqual(redact_record(record).record, record)

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"a": (1, "x")}).record, {"a": [1, "x"]})

    def test_key_order_preserved(self) -> None:
        self.assertEqual(list(redact_record({"b": 1, "a": 2}).record), ["b", "a"])

    def test_depth_at_limit_is_allowed(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        self.assertEqual(redact_record(record).record, record)

    def test_depth_over_limit_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_self_referencing_list_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(LogRedactError):
            redact_record({"a": cyclic})

    def test_nan_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("nan")})

    def test_infinity_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": [float("inf")]})

    def test_non_finite_under_sensitive_key_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": float("-inf")})

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_str_nested_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {None: "x"}})  # type: ignore[dict-item]

    def test_set_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {1, 2}})

    def test_object_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": object()})

    def test_sensitive_key_with_unsupported_value_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"password": {1, 2}})

    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [], "text", 3, ()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]


class TestRedactLogLine(unittest.TestCase):
    def test_canonical_output_sorted_keys(self) -> None:
        line = '{"b": 1, "a": {"y": 2, "x": "ok"}}'
        self.assertEqual(redact_log_line(line), '{"a":{"x":"ok","y":2},"b":1}')

    def test_redacts_and_is_deterministic(self) -> None:
        line = json.dumps({"msg": f"auth {GH_TOKEN}", "user": "a@b.io", "password": "p"})
        first = redact_log_line(line)
        self.assertEqual(first, redact_log_line(first))
        self.assertEqual(
            json.loads(first),
            {"msg": f"auth {REDACTED}", "user": REDACTED, "password": REDACTED},
        )

    def test_empty_object(self) -> None:
        self.assertEqual(redact_log_line("{}"), "{}")

    def test_unicode_escapes_are_stable(self) -> None:
        self.assertEqual(redact_log_line('{"m": "caf\\u00e9"}'), '{"m":"caf\\u00e9"}')

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_log_line(bad)

    def test_non_object_top_level_rejected(self) -> None:
        for bad in ("[]", '"x"', "1", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_log_line(bad)

    def test_nan_literal_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_log_line('{"x": NaN}')

    def test_overflowing_number_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_log_line('{"x": 1e400}')

    def test_huge_integer_accepted(self) -> None:
        big = str(10**400)
        self.assertEqual(redact_log_line('{"x": ' + big + "}"), '{"x":' + big + "}")

    def test_deep_nesting_rejected(self) -> None:
        line = "{" + '"a":[' * 5000 + "]" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_log_line(line)

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"{}", {}, 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_line(bad)  # type: ignore[arg-type]

    def test_log_redact_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


if __name__ == "__main__":
    unittest.main()
