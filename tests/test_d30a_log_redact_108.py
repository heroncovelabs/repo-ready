import json
import unittest

from repo_ready.d30a_log_redact_108 import (
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped fixtures are assembled at run time so no literal token appears in source.
AKIA_KEY = "AKIA" + "IOSFODNN7EXAMPLE"
GH_TOKEN = "ghp_" + "a" * 36
SK_KEY = "sk-" + "b" * 24
SLACK = "xoxb-" + "1" * 12
BEARER = "Bearer " + "c" * 20


class TestRedactTextRules(unittest.TestCase):
    def test_bearer_token_keeps_scheme(self) -> None:
        result = redact_text("auth: " + BEARER + " ok")
        self.assertEqual(result.value, "auth: Bearer " + REDACTED + " ok")
        self.assertEqual(result.counts, (("bearer-token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + "d" * 8).value, "bearer " + REDACTED)

    def test_short_bearer_value_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer abc").value, "Bearer abc")

    def test_secret_assignment_keeps_key(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob").value, "password=" + REDACTED + " user=bob")
        self.assertEqual(redact_text('api_key: "xyz123"').value, 'api_key: "' + REDACTED + '"')
        self.assertEqual(redact_text("X-API-Key=abc").value, "X-API-Key=" + REDACTED)

    def test_secret_assignment_rule_name(self) -> None:
        self.assertEqual(redact_text("token=abc").counts, (("secret-assignment", 1),))

    def test_access_token_assignment(self) -> None:
        self.assertEqual(redact_text("access_token=abc&x=1").value, "access_token=" + REDACTED + "&x=1")

    def test_api_key_shapes(self) -> None:
        for raw in (AKIA_KEY, GH_TOKEN, SK_KEY, SLACK):
            with self.subTest(raw=raw):
                result = redact_text("key " + raw + " end")
                self.assertEqual(result.value, "key " + REDACTED + " end")
                self.assertEqual(result.counts, (("api-key-shape", 1),))

    def test_api_key_shape_needs_full_length(self) -> None:
        self.assertEqual(redact_text("sk-short").value, "sk-short")

    def test_email_redacted(self) -> None:
        result = redact_text("mail alice.b+x@example.co.uk.")
        self.assertEqual(result.value, "mail " + REDACTED + ".")
        self.assertEqual(result.counts, (("email", 1),))

    def test_email_without_domain_dot_is_kept(self) -> None:
        self.assertEqual(redact_text("user@localhost").value, "user@localhost")

    def test_url_credentials_keep_user_and_scheme(self) -> None:
        result = redact_text("connect https://svc:s3cret@db.internal/x")
        self.assertEqual(result.value, "connect https://svc:" + REDACTED + "@db.internal/x")
        self.assertEqual(result.counts, (("url-credentials", 1),))

    def test_multiple_rules_sorted_counts(self) -> None:
        text = "a@b.com " + BEARER + " " + SK_KEY + " password=x"
        result = redact_text(text)
        self.assertEqual(
            result.counts,
            (("api-key-shape", 1), ("bearer-token", 1), ("email", 1), ("secret-assignment", 1)),
        )
        self.assertEqual(result.total, 4)

    def test_redaction_is_idempotent(self) -> None:
        text = "password=x " + BEARER + " " + AKIA_KEY + " a@b.com https://u:p@h.io"
        once = redact_text(text).value
        twice = redact_text(once)
        self.assertEqual(twice.value, once)
        self.assertEqual(twice.counts, ())

    def test_plain_text_unchanged(self) -> None:
        result = redact_text("nothing to see here")
        self.assertEqual(result, RedactionResult(value="nothing to see here", counts=()))
        self.assertEqual(result.total, 0)

    def test_empty_string(self) -> None:
        self.assertEqual(redact_text(""), RedactionResult(value="", counts=()))

    def test_text_rejects_non_str(self) -> None:
        for bad in (None, b"password=x", 3, ["password=x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_nested_record_redacted_with_sorted_keys(self) -> None:
        record = {
            "zeta": "ok",
            "alpha": {"msg": "user a@b.com", "n": 3},
            "items": ["Bearer " + "e" * 10, 1, None, True, 2.5],
        }
        result = redact_record(record)
        self.assertEqual(list(result.value), ["alpha", "items", "zeta"])
        self.assertEqual(result.value["alpha"], {"msg": "user " + REDACTED, "n": 3})
        self.assertEqual(result.value["items"], ["Bearer " + REDACTED, 1, None, True, 2.5])
        self.assertEqual(result.counts, (("bearer-token", 1), ("email", 1)))

    def test_sensitive_keys_replace_value(self) -> None:
        record = {"password": "p", "api_key": 12345, "clientSecret": "s", "Token": "t", "tokens_used": 4}
        result = redact_record(record)
        self.assertEqual(result.value["password"], REDACTED)
        self.assertEqual(result.value["api_key"], REDACTED)
        self.assertEqual(result.value["clientSecret"], REDACTED)
        self.assertEqual(result.value["Token"], REDACTED)
        self.assertEqual(result.value["tokens_used"], 4)
        self.assertEqual(result.counts, (("sensitive-key", 4),))

    def test_sensitive_key_with_null_or_bool_kept(self) -> None:
        result = redact_record({"password": None, "secret": False})
        self.assertEqual(result.value, {"password": None, "secret": False})
        self.assertEqual(result.counts, ())

    def test_sensitive_key_with_container_is_walked(self) -> None:
        result = redact_record({"credentials": {"password": "p", "user": "a@b.com"}})
        self.assertEqual(result.value, {"credentials": {"password": REDACTED, "user": REDACTED}})

    def test_keys_are_redacted_too(self) -> None:
        result = redact_record({"owner a@b.com": 1})
        self.assertEqual(result.value, {"owner " + REDACTED: 1})

    def test_key_collision_after_redaction_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a@b.com": 1, "c@d.com": 2})

    def test_empty_record(self) -> None:
        self.assertEqual(redact_record({}), RedactionResult(value={}, counts=()))

    def test_tuple_values_are_accepted(self) -> None:
        self.assertEqual(redact_record({"v": ("a@b.com",)}).value, {"v": [REDACTED]})

    def test_input_not_mutated(self) -> None:
        record = {"msg": "a@b.com", "nested": {"k": ["password=x"]}}
        redact_record(record)
        self.assertEqual(record, {"msg": "a@b.com", "nested": {"k": ["password=x"]}})

    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [], "x", 1, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (b"bytes", {1, 2}, object(), frozenset()):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})  # type: ignore[dict-item]

    def test_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"v": bad})

    def test_large_int_is_accepted(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"v": big}).value, {"v": big})

    def test_nesting_limit(self) -> None:
        deep: list = []
        node = deep
        for _ in range(MAX_DEPTH + 5):
            inner: list = []
            node.append(inner)
            node = inner
        with self.assertRaises(LogRedactError):
            redact_record({"v": deep})

    def test_nesting_at_limit_is_accepted(self) -> None:
        node: dict = {}
        top = node
        for _ in range(MAX_DEPTH - 1):
            nxt: dict = {}
            node["n"] = nxt
            node = nxt
        self.assertIsInstance(redact_record(top).value, dict)

    def test_cycle_rejected_by_depth_limit(self) -> None:
        cyc: list = []
        cyc.append(cyc)
        with self.assertRaises(LogRedactError):
            redact_record({"v": cyc})

    def test_record_rejects_non_str_and_mapping_keys_before_sorting(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"ok": 1, (1, 2): "x"})  # type: ignore[dict-item]


class TestRedactJsonLine(unittest.TestCase):
    def test_canonical_output(self) -> None:
        line = '{"b": "password=x", "a": {"mail": "a@b.com"}}'
        result = redact_json_line(line)
        self.assertEqual(result.value, '{"a":{"mail":"[REDACTED]"},"b":"password=[REDACTED]"}')
        self.assertEqual(result.counts, (("email", 1), ("secret-assignment", 1)))
        self.assertEqual(json.loads(result.value)["a"]["mail"], REDACTED)

    def test_output_is_deterministic(self) -> None:
        line = '{"z": 1, "a": 2}'
        self.assertEqual(redact_json_line(line).value, redact_json_line(line).value)
        self.assertEqual(redact_json_line(line).value, '{"a":2,"z":1}')

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "héllo"}').value, '{"m":"héllo"}')

    def test_empty_and_blank_lines_rejected(self) -> None:
        for bad in ("", "   "):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_invalid_json_rejected(self) -> None:
        for bad in ("{", "not json", '{"a": }'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[1]", '"x"', "3", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_nan_constant_rejected(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_line(bad)

    def test_huge_number_literal_is_handled(self) -> None:
        line = '{"v": ' + "9" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_large_int_within_limit(self) -> None:
        self.assertEqual(redact_json_line('{"v": ' + "9" * 100 + "}").value, '{"v":' + "9" * 100 + "}")

    def test_secret_key_in_line(self) -> None:
        self.assertEqual(redact_json_line('{"api_key": "abc"}').value, '{"api_key":"[REDACTED]"}')

    def test_non_str_line_rejected(self) -> None:
        for bad in (None, b"{}", 1, {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]

    def test_key_collision_in_line_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a@b.com": 1, "c@d.com": 2}')


class TestRedactionResult(unittest.TestCase):
    def test_is_frozen(self) -> None:
        result = redact_text("x")
        with self.assertRaises(Exception):
            result.value = "y"  # type: ignore[misc]

    def test_total_sums_counts(self) -> None:
        self.assertEqual(RedactionResult(value=None, counts=(("a", 2), ("b", 3))).total, 5)


if __name__ == "__main__":
    unittest.main()
