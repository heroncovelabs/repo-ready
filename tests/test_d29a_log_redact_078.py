import dataclasses
import json
import math
import unittest

from repo_ready.d29a_log_redact_078 import (
    MAX_DEPTH,
    REDACTED,
    RedactionFinding,
    RedactionResult,
    redact_record,
    redact_text,
)

# Secret-shaped values are assembled at run time so no literal credential appears in source.
AWS_KEY = "AK" + "IA" + "A" * 16
GITHUB_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xo" + "xb-" + "1" * 12
SK_KEY = "s" + "k-" + "b" * 20


def rules_of(result: RedactionResult) -> list[str]:
    return [f.rule for f in result.findings]


class TestRedactTextHappy(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-123"), "Authorization: Bearer [REDACTED]")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz"), "bearer [REDACTED]")

    def test_aws_access_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={AWS_KEY}"), f"key={REDACTED}")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"t {GITHUB_TOKEN} x"), f"t {REDACTED} x")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"use {SK_KEY}"), f"use {REDACTED}")

    def test_private_key_block_is_redacted_through_end_marker(self) -> None:
        block = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIBOG\n-----END RSA " + "PRIVATE KEY-----"
        self.assertEqual(redact_text(f"before {block} after"), f"before {REDACTED} after")

    def test_unterminated_private_key_block_is_redacted_to_end(self) -> None:
        text = "-----BEGIN " + "PRIVATE KEY-----\nMIIB"
        self.assertEqual(redact_text(text), REDACTED)

    def test_url_credentials_keep_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("https://bob:hunter2@example.org/x"),
            f"https://bob:{REDACTED}@example.org/x",
        )

    def test_assignment_keeps_key_name(self) -> None:
        self.assertEqual(redact_text("api_key=zzz999 next"), f"api_key={REDACTED} next")

    def test_assignment_with_colon_and_quotes(self) -> None:
        self.assertEqual(redact_text('{"token": "abc123"}'), f'{{"token": "{REDACTED}"}}')

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("user alice.b+x@mail.example.com logged in"), f"user {REDACTED} logged in")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("GET /health 200 in 3ms"), "GET /health 200 in 3ms")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc and {AWS_KEY} and a@b.io and token=xyz")
        self.assertEqual(redact_text(once), once)


class TestRedactTextEdges(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_bare_word_bearer_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("Bearer"), "Bearer")

    def test_short_sk_prefix_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("s" + "k-short"), "s" + "k-short")

    def test_token_word_without_value_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("token count is 4"), "token count is 4")

    def test_at_sign_without_domain_is_not_an_email(self) -> None:
        self.assertEqual(redact_text("ping @channel now"), "ping @channel now")

    def test_unicode_text_passes_through(self) -> None:
        self.assertEqual(redact_text("héllo wörld ✓"), "héllo wörld ✓")

    def test_multiple_secrets_in_one_string(self) -> None:
        out = redact_text(f"Bearer t1 {AWS_KEY} c@d.org")
        self.assertEqual(out, f"Bearer {REDACTED} {REDACTED} {REDACTED}")


class TestRedactTextErrors(unittest.TestCase):
    def test_non_str_raises_type_error(self) -> None:
        for bad in (None, 1, b"bytes", ["x"], {"a": 1}, True):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecordHappy(unittest.TestCase):
    def test_returns_result_with_redacted_copy(self) -> None:
        source = {"msg": "Bearer tok1", "level": "info"}
        result = redact_record(source)
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": f"Bearer {REDACTED}", "level": "info"})
        self.assertEqual(source, {"msg": "Bearer tok1", "level": "info"})

    def test_secret_key_redacts_string_value(self) -> None:
        result = redact_record({"password": "hunter2", "user": "bob"})
        self.assertEqual(result.record, {"password": REDACTED, "user": "bob"})
        self.assertEqual(result.findings, (RedactionFinding("$.password", "secret-key"),))

    def test_secret_key_matches_compacted_names(self) -> None:
        for key in ("API-KEY", "apiKey", "Access_Key", "clientSecret", "Authorization", "x_token"):
            with self.subTest(key=key):
                self.assertEqual(redact_record({key: "v"}).record, {key: REDACTED})

    def test_nested_mapping_and_list_are_walked(self) -> None:
        result = redact_record({"req": {"headers": ["Bearer abc", {"password": "x"}]}})
        self.assertEqual(
            result.record,
            {"req": {"headers": [f"Bearer {REDACTED}", {"password": REDACTED}]}},
        )
        self.assertEqual(
            result.findings,
            (
                RedactionFinding("$.req.headers[0]", "bearer-token"),
                RedactionFinding("$.req.headers[1].password", "secret-key"),
            ),
        )

    def test_tuples_come_back_as_lists(self) -> None:
        self.assertEqual(redact_record({"a": ("x", 1)}).record, {"a": ["x", 1]})

    def test_non_string_scalars_pass_through(self) -> None:
        record = {"n": 3, "f": 1.5, "b": False, "z": None, "big": 10**400}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.findings, ())

    def test_secret_key_with_non_string_value_is_kept(self) -> None:
        result = redact_record({"token_ttl": 3600, "password": None, "secret": ""})
        self.assertEqual(result.record, {"token_ttl": 3600, "password": None, "secret": ""})
        self.assertEqual(result.findings, ())

    def test_nested_secret_key_mapping_is_walked_not_replaced(self) -> None:
        result = redact_record({"secrets": {"inner": "plain"}})
        self.assertEqual(result.record, {"secrets": {"inner": "plain"}})

    def test_findings_are_sorted_and_deterministic(self) -> None:
        record = {"z": "a@b.io", "a": f"{AWS_KEY} Bearer q", "m": {"k": "Bearer r"}}
        first = redact_record(record)
        second = redact_record(record)
        self.assertEqual(first, second)
        keys = [(f.path, f.rule) for f in first.findings]
        self.assertEqual(keys, sorted(keys))

    def test_one_finding_per_rule_per_value(self) -> None:
        result = redact_record({"msg": "Bearer a and Bearer b"})
        self.assertEqual(rules_of(result), ["bearer-token"])

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))

    def test_empty_containers_are_kept(self) -> None:
        self.assertEqual(redact_record({"a": [], "b": {}}).record, {"a": [], "b": {}})

    def test_boundary_depth_is_accepted(self) -> None:
        value: object = "plain"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        result = redact_record({"x": value})
        self.assertEqual(result.findings, ())

    def test_json_round_trip_of_result(self) -> None:
        result = redact_record({"msg": "a@b.io", "password": "p"})
        self.assertEqual(json.loads(json.dumps(result.record)), result.record)


class TestRedactRecordErrors(unittest.TestCase):
    def test_non_mapping_record_raises(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises(self) -> None:
        for bad_key in (1, None, b"k", ("t",), True):
            with self.subTest(key=bad_key), self.assertRaises(TypeError):
                redact_record({bad_key: "v"})  # type: ignore[dict-item]

    def test_non_str_key_in_nested_mapping_raises(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"outer": {1: "v"}})

    def test_unsupported_value_type_raises(self) -> None:
        for bad in (object(), {1, 2}, b"bytes", bytearray(b"x")):
            with self.subTest(bad=type(bad).__name__), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_nested_unsupported_value_raises(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [1, {"w": object()}]})

    def test_nan_float_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"v": math.nan})

    def test_infinite_float_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_record({"v": [math.inf]})

    def test_cycle_raises_value_error(self) -> None:
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            redact_record(cyclic)

    def test_cycle_through_list_raises_value_error(self) -> None:
        items: list[object] = []
        items.append(items)
        with self.assertRaises(ValueError):
            redact_record({"items": items})

    def test_too_deep_record_raises_value_error(self) -> None:
        value: object = "plain"
        for _ in range(MAX_DEPTH + 1):
            value = [value]
        with self.assertRaises(ValueError):
            redact_record({"x": value})


class TestFindingAndResultValidation(unittest.TestCase):
    def test_finding_is_frozen(self) -> None:
        finding = RedactionFinding("$.a", "email")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.rule = "x"  # type: ignore[misc]

    def test_finding_rejects_non_str_fields(self) -> None:
        with self.assertRaises(TypeError):
            RedactionFinding(1, "email")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            RedactionFinding("$", None)  # type: ignore[arg-type]

    def test_finding_rejects_empty_fields(self) -> None:
        with self.assertRaises(ValueError):
            RedactionFinding("", "email")
        with self.assertRaises(ValueError):
            RedactionFinding("$", "")

    def test_result_rejects_non_dict_record(self) -> None:
        with self.assertRaises(TypeError):
            RedactionResult([], ())  # type: ignore[arg-type]

    def test_result_rejects_non_tuple_findings(self) -> None:
        with self.assertRaises(TypeError):
            RedactionResult({}, [])  # type: ignore[arg-type]

    def test_result_rejects_foreign_finding_objects(self) -> None:
        with self.assertRaises(TypeError):
            RedactionResult({}, ("email",))  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
