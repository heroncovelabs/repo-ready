import json
import math
import unittest

from repo_ready.d29a_log_redact_018 import (
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    RedactionHit,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no source line holds a literal token.
GH_TOKEN = "gh" + "p_" + "A" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_TOKEN = "sk" + "-" + "a" * 24
AWS_KEY = "AK" + "IA" + "Z" * 16
BEARER_VALUE = "abc.DEF-123_xyz"


class TestRedactTextBearer(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER_VALUE), "Authorization: Bearer " + REDACTED)

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + BEARER_VALUE), "bearer " + REDACTED)

    def test_short_bearer_value_is_left_alone(self) -> None:
        self.assertEqual(redact_text("Bearer abc"), "Bearer abc")

    def test_bearer_word_without_token_is_left_alone(self) -> None:
        self.assertEqual(redact_text("bearer of bad news"), "bearer of bad news")

    def test_bearer_redaction_is_idempotent(self) -> None:
        once = redact_text("Bearer " + BEARER_VALUE)
        self.assertEqual(redact_text(once), once)


class TestRedactTextAssignments(unittest.TestCase):
    def test_api_key_assignment(self) -> None:
        self.assertEqual(redact_text("api_key=s3cr3tvalue"), "api_key=" + REDACTED)

    def test_json_style_assignment_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('{"password": "hunter2"}'), '{"password": "' + REDACTED + '"}')

    def test_x_api_key_header(self) -> None:
        self.assertEqual(redact_text("X-API-Key: abc123456"), "X-API-Key: " + REDACTED)

    def test_access_token_and_client_secret(self) -> None:
        self.assertEqual(redact_text("access_token=tok123 client_secret:sec456"), "access_token=" + REDACTED + " client_secret:" + REDACTED)

    def test_assignment_inside_longer_name_is_not_matched(self) -> None:
        self.assertEqual(redact_text("mypassword=abc"), "mypassword=abc")

    def test_assignment_value_stops_at_separator(self) -> None:
        self.assertEqual(redact_text("secret=abc&user=bob"), "secret=" + REDACTED + "&user=bob")

    def test_empty_assignment_value_is_left_alone(self) -> None:
        self.assertEqual(redact_text("password="), "password=")


class TestRedactTextTokensAndUrls(unittest.TestCase):
    def test_github_token(self) -> None:
        self.assertEqual(redact_text("token " + GH_TOKEN + " end"), "token " + REDACTED + " end")

    def test_slack_token(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_openai_style_key(self) -> None:
        self.assertEqual(redact_text("key " + SK_TOKEN), "key " + REDACTED)

    def test_aws_access_key_id(self) -> None:
        self.assertEqual(redact_text(AWS_KEY), REDACTED)

    def test_short_look_alike_is_kept(self) -> None:
        self.assertEqual(redact_text("sk" + "-short"), "sk" + "-short")

    def test_url_credentials_keep_scheme_and_host(self) -> None:
        self.assertEqual(
            redact_text("https://alice:pw123@example.org/path"),
            "https://" + REDACTED + "@example.org/path",
        )

    def test_url_without_password_is_kept(self) -> None:
        self.assertEqual(redact_text("https://example.org/a:b"), "https://example.org/a:b")


class TestRedactTextEmail(unittest.TestCase):
    def test_email_address(self) -> None:
        self.assertEqual(redact_text("user jane.doe+x@mail.example.com logged in"), "user " + REDACTED_EMAIL + " logged in")

    def test_plain_at_sign_is_kept(self) -> None:
        self.assertEqual(redact_text("meet @ noon"), "meet @ noon")

    def test_email_without_tld_is_kept(self) -> None:
        self.assertEqual(redact_text("a@localhost"), "a@localhost")


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_clean_text_unchanged(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), "service started on port 8080")

    def test_multiple_secrets_in_one_string(self) -> None:
        text = "Bearer " + BEARER_VALUE + " and " + GH_TOKEN + " for bob@example.com"
        self.assertEqual(redact_text(text), "Bearer " + REDACTED + " and " + REDACTED + " for " + REDACTED_EMAIL)

    def test_text_redaction_is_idempotent(self) -> None:
        text = "password=abc bob@example.com " + GH_TOKEN
        once = redact_text(text)
        self.assertEqual(redact_text(once), once)

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"Bearer xxxxxxxxxx", 5, ["Bearer x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, hits=()))

    def test_nested_record_redacted_with_hits(self) -> None:
        record = {
            "msg": "auth Bearer " + BEARER_VALUE,
            "user": {"email": "bob@example.com", "id": 7},
            "items": ["ok", "api_key=zzz999"],
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "msg": "auth Bearer " + REDACTED,
                "user": {"email": REDACTED_EMAIL, "id": 7},
                "items": ["ok", "api_key=" + REDACTED],
            },
        )
        self.assertEqual(
            result.hits,
            (
                RedactionHit("$.items[1]", "credential-assignment", 1),
                RedactionHit("$.msg", "bearer-token", 1),
                RedactionHit("$.user.email", "email-address", 1),
            ),
        )

    def test_sensitive_key_value_replaced_wholesale(self) -> None:
        result = redact_record({"password": "hunter2", "apiKey": "k", "Authorization": "Basic Zm9vYmFy"})
        self.assertEqual(result.record, {"password": REDACTED, "apiKey": REDACTED, "Authorization": REDACTED})
        self.assertEqual(
            result.hits,
            (
                RedactionHit("$.Authorization", "sensitive-key", 1),
                RedactionHit("$.apiKey", "sensitive-key", 1),
                RedactionHit("$.password", "sensitive-key", 1),
            ),
        )

    def test_sensitive_key_with_empty_or_non_string_value_kept(self) -> None:
        result = redact_record({"password": "", "secret_ttl": 3600, "tokenCount": None})
        self.assertEqual(result.record, {"password": "", "secret_ttl": 3600, "tokenCount": None})
        self.assertEqual(result.hits, ())

    def test_sensitive_key_with_nested_container_is_walked(self) -> None:
        result = redact_record({"credentials": {"user": "bob", "note": "mail bob@example.com"}})
        self.assertEqual(result.record, {"credentials": {"user": "bob", "note": "mail " + REDACTED_EMAIL}})

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"t": (1, "a@b.co")}).record, {"t": [1, REDACTED_EMAIL]})

    def test_scalars_pass_through(self) -> None:
        record = {"n": None, "b": True, "i": -3, "f": 1.5, "big": 10**30}
        self.assertEqual(redact_record(record).record, record)

    def test_key_with_email_is_redacted_in_output(self) -> None:
        self.assertEqual(redact_record({"bob@example.com": 1}).record, {REDACTED_EMAIL: 1})

    def test_input_not_mutated(self) -> None:
        record = {"a": ["Bearer " + BEARER_VALUE], "b": {"password": "x"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_hits_are_sorted_and_deterministic(self) -> None:
        record = {"z": "bob@example.com", "a": "bob@example.com", "m": {"k": "bob@example.com"}}
        first = redact_record(record).hits
        self.assertEqual(first, redact_record(record).hits)
        self.assertEqual([h.path for h in first], ["$.a", "$.m.k", "$.z"])

    def test_same_path_and_rule_counts_aggregate(self) -> None:
        result = redact_record({"msg": "a@x.io b@y.io"})
        self.assertEqual(result.hits, (RedactionHit("$.msg", "email-address", 2),))

    def test_max_depth_boundary_allowed(self) -> None:
        record: dict[str, object] = {"a": {"b": {"c": "ok"}}}
        self.assertEqual(redact_record(record, max_depth=3).record, record)

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(AttributeError):
            result.record = {}  # type: ignore[misc]


class TestRedactRecordErrors(unittest.TestCase):
    def test_record_must_be_mapping(self) -> None:
        for bad in (None, [], "text", 3, ()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"bytes", complex(1, 2)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_unsupported_object_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [object()]})  # type: ignore[list-item]

    def test_non_finite_float_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_huge_int_is_accepted_without_conversion(self) -> None:
        self.assertEqual(redact_record({"v": 10**400}).record, {"v": 10**400})

    def test_circular_reference_rejected(self) -> None:
        loop: list[object] = []
        loop.append(loop)
        with self.assertRaises(LogRedactError):
            redact_record({"v": loop})
        cyc: dict[str, object] = {}
        cyc["self"] = cyc
        with self.assertRaises(LogRedactError):
            redact_record(cyc)

    def test_shared_non_cyclic_reference_is_fine(self) -> None:
        shared = ["a@b.co"]
        self.assertEqual(redact_record({"x": shared, "y": shared}).record, {"x": [REDACTED_EMAIL], "y": [REDACTED_EMAIL]})

    def test_depth_limit_enforced(self) -> None:
        record: dict[str, object] = {"a": {"b": {"c": {"d": 1}}}}
        with self.assertRaises(LogRedactError):
            redact_record(record, max_depth=3)

    def test_max_depth_validation(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({}, max_depth=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            redact_record({}, max_depth=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            redact_record({}, max_depth=0)

    def test_key_collision_after_redaction_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a@b.co": 1, REDACTED_EMAIL: 2})


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_compacts(self) -> None:
        line = '{ "msg": "Bearer ' + BEARER_VALUE + '", "level": "info" }'
        self.assertEqual(redact_json_line(line), '{"msg":"Bearer ' + REDACTED + '","level":"info"}')

    def test_key_order_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"z":1,"a":2}'), '{"z":1,"a":2}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_invalid_json_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a":1,}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_top_level_must_be_object(self) -> None:
        for bad in ("[]", '"text"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_duplicate_keys_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":1,"a":2}')

    def test_nan_and_infinity_rejected(self) -> None:
        for bad in ('{"v":NaN}', '{"v":Infinity}', '{"v":-Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_overflowing_float_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v":1e400}')

    def test_deep_nesting_rejected(self) -> None:
        line = '{"a":' + "[" * 2000 + "]" * 2000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_line(b"{}")  # type: ignore[arg-type]

    def test_max_depth_passed_through(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a":{"b":{"c":1}}}', max_depth=2)


if __name__ == "__main__":
    unittest.main()
