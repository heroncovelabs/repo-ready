import dataclasses
import json
import unittest

from repo_ready.d28f_log_redact_218 import (
    MAX_DEPTH,
    MAX_JSON_CHARS,
    REDACTED,
    REDACTED_EMAIL,
    RULE_API_KEY,
    RULE_BEARER_TOKEN,
    RULE_CREDENTIAL_ASSIGNMENT,
    RULE_EMAIL,
    RULE_IDS,
    RULE_SENSITIVE_KEY,
    RULE_URL_CREDENTIALS,
    RedactionReport,
    RedactionResult,
    RuleCount,
    redact_json_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token is in source.
SK_KEY = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
PK_KEY = "pk" + "-" + "Zz9Yy8Xx7Ww6Vv5Uu4"
AWS_KEY = "AKIA" + "ABCD2345" * 2
GH_TOKEN = "gh" + "p_" + "aB3dEf6hIj9kLm2nOp5q" + "Rs8tUv"
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdefgh"
BEARER_TOKEN_VALUE = "eyJhbGciOi" + "JIUzI1NiJ9.abc123"


class RedactTextTests(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        result = redact_text("")
        self.assertEqual(result.value, "")
        self.assertEqual(result.report, RedactionReport())
        self.assertEqual(result.report.total, 0)

    def test_plain_text_is_unchanged(self) -> None:
        text = "request completed in 12ms with status 200"
        result = redact_text(text)
        self.assertEqual(result.value, text)
        self.assertEqual(result.report.counts, ())

    def test_bearer_token_is_redacted_case_insensitively(self) -> None:
        for prefix in ("Bearer", "bearer", "BEARER"):
            with self.subTest(prefix=prefix):
                result = redact_text(f"auth {prefix} {BEARER_TOKEN_VALUE} ok")
                self.assertEqual(result.value, f"auth Bearer {REDACTED} ok")
                self.assertEqual(result.report.count_for(RULE_BEARER_TOKEN), 1)

    def test_short_bearer_word_is_not_a_token(self) -> None:
        result = redact_text("Bearer expired")
        self.assertEqual(result.value, "Bearer expired")
        self.assertEqual(result.report.total, 0)

    def test_bearer_minimum_length_boundary(self) -> None:
        seven = "Bearer " + "a" * 7
        eight = "Bearer " + "a" * 8
        self.assertEqual(redact_text(seven).value, seven)
        self.assertEqual(redact_text(eight).value, "Bearer " + REDACTED)

    def test_credential_assignments_are_redacted_keeping_key(self) -> None:
        cases = {
            "password=hunter2 next": f"password={REDACTED} next",
            "api_key: abc123xyz": f"api_key: {REDACTED}",
            "API-KEY=zzz": f"API-KEY={REDACTED}",
            "client_secret=s3cr3t&x=1": f"client_secret={REDACTED}&x=1",
            "access_token = tok": f"access_token = {REDACTED}",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = redact_text(text)
                self.assertEqual(result.value, expected)
                self.assertEqual(result.report.count_for(RULE_CREDENTIAL_ASSIGNMENT), 1)

    def test_quoted_assignment_with_spaces_is_fully_redacted(self) -> None:
        result = redact_text('password="correct horse battery" user=bob')
        self.assertEqual(result.value, f'password="{REDACTED}" user=bob')
        self.assertNotIn("horse", result.value)

    def test_known_api_key_shapes_are_redacted(self) -> None:
        for token in (SK_KEY, PK_KEY, AWS_KEY, GH_TOKEN, SLACK_TOKEN):
            with self.subTest(token=token[:4]):
                result = redact_text(f"key={token}")
                self.assertNotIn(token, result.value)
                self.assertGreaterEqual(result.report.count_for(RULE_API_KEY), 1)

    def test_api_key_shape_boundaries(self) -> None:
        short_sk = "sk-" + "a" * 15
        exact_sk = "sk-" + "a" * 16
        self.assertEqual(redact_text(short_sk).value, short_sk)
        self.assertEqual(redact_text(exact_sk).value, REDACTED)
        almost_aws = "AKIA" + "ABCD2345" * 2 + "x"
        self.assertEqual(redact_text(almost_aws).value, almost_aws)

    def test_api_key_inside_word_is_not_matched(self) -> None:
        text = "task-" + "a" * 20
        self.assertEqual(redact_text(text).value, text)

    def test_email_is_redacted(self) -> None:
        result = redact_text("contact alice.smith+ops@example.co.uk now")
        self.assertEqual(result.value, f"contact {REDACTED_EMAIL} now")
        self.assertEqual(result.report.count_for(RULE_EMAIL), 1)

    def test_email_without_tld_is_not_matched(self) -> None:
        text = "user@localhost"
        self.assertEqual(redact_text(text).value, text)

    def test_url_credentials_are_redacted(self) -> None:
        result = redact_text("connect https://admin:s3cret@db.internal:5432/app")
        self.assertEqual(result.value, f"connect https://{REDACTED}@db.internal:5432/app")
        self.assertEqual(result.report.count_for(RULE_URL_CREDENTIALS), 1)
        self.assertEqual(result.report.count_for(RULE_EMAIL), 0)

    def test_url_userinfo_email_counts_as_url_credentials_only(self) -> None:
        result = redact_text("git://bob@host/repo")
        self.assertEqual(result.value, f"git://{REDACTED}@host/repo")
        self.assertEqual(result.report.count_for(RULE_EMAIL), 0)

    def test_multiple_rules_reported_in_stable_order(self) -> None:
        text = f"mail a@b.io token={SK_KEY} Bearer {BEARER_TOKEN_VALUE}"
        result = redact_text(text)
        self.assertEqual(
            [c.rule_id for c in result.report.counts],
            [RULE_BEARER_TOKEN, RULE_API_KEY, RULE_EMAIL],
        )
        self.assertEqual(result.report.total, 3)

    def test_redaction_is_deterministic(self) -> None:
        text = f"password=x email=a@b.co {SK_KEY}"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_quoted_redaction_is_idempotent(self) -> None:
        once = redact_text('password="a b c" x').value
        self.assertEqual(redact_text(once).value, once)
        self.assertEqual(redact_text(once).report.total, 0)

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"password=x Bearer {BEARER_TOKEN_VALUE} a@b.co").value
        twice = redact_text(once)
        self.assertEqual(twice.value, once)
        self.assertEqual(twice.report.total, 0)

    def test_non_string_text_raises_type_error(self) -> None:
        for bad in (None, b"password=x", 42, ["password=x"], {"a": "b"}):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class RedactRecordTests(unittest.TestCase):
    def test_empty_record_is_valid(self) -> None:
        result = redact_record({})
        self.assertEqual(result.value, {})
        self.assertEqual(result.report, RedactionReport())

    def test_keys_are_sorted_in_output(self) -> None:
        result = redact_record({"zeta": 1, "alpha": 2, "mid": {"b": 1, "a": 2}})
        self.assertEqual(list(result.value), ["alpha", "mid", "zeta"])
        self.assertEqual(list(result.value["mid"]), ["a", "b"])

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"n": 0, "big": 10**30, "f": 1.5, "t": True, "f0": False, "none": None}
        result = redact_record(record)
        self.assertEqual(result.value, record)
        self.assertIs(result.value["t"], True)
        self.assertIs(result.value["f0"], False)
        self.assertEqual(result.report.total, 0)

    def test_string_values_are_redacted_recursively(self) -> None:
        record = {
            "msg": "login a@b.co password=x",
            "nested": {"list": [f"Bearer {BEARER_TOKEN_VALUE}", {"deep": "k=" + SK_KEY}]},
        }
        result = redact_record(record)
        self.assertEqual(result.value["msg"], f"login {REDACTED_EMAIL} password={REDACTED}")
        self.assertEqual(result.value["nested"]["list"][0], f"Bearer {REDACTED}")
        self.assertNotIn(SK_KEY, json.dumps(result.value))
        self.assertEqual(result.report.count_for(RULE_EMAIL), 1)
        self.assertEqual(result.report.count_for(RULE_BEARER_TOKEN), 1)

    def test_sensitive_keys_redact_string_values(self) -> None:
        record = {
            "Authorization": "anything at all",
            "db_password": "pw",
            "api_key": "k",
            "user_token": "t",
            "message": "ok",
        }
        result = redact_record(record)
        self.assertEqual(result.value["Authorization"], REDACTED)
        self.assertEqual(result.value["db_password"], REDACTED)
        self.assertEqual(result.value["api_key"], REDACTED)
        self.assertEqual(result.value["user_token"], REDACTED)
        self.assertEqual(result.value["message"], "ok")
        self.assertEqual(result.report.count_for(RULE_SENSITIVE_KEY), 4)

    def test_sensitive_key_with_non_string_value_is_not_replaced(self) -> None:
        result = redact_record({"token_count": 5, "password": None})
        self.assertEqual(result.value, {"password": None, "token_count": 5})
        self.assertEqual(result.report.total, 0)

    def test_sequences_and_tuples_become_lists(self) -> None:
        result = redact_record({"items": ("a@b.co", ["x"], ())})
        self.assertEqual(result.value, {"items": [REDACTED_EMAIL, ["x"], []]})

    def test_input_is_not_mutated(self) -> None:
        inner = {"msg": "a@b.co"}
        record = {"z": [inner], "a": 1}
        before = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), before)
        self.assertEqual(inner, {"msg": "a@b.co"})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "a=1", 3, ((("a", 1),))):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            redact_record({"ok": {("tuple",): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_types_raise_type_error(self) -> None:
        for bad in (object(), {1, 2}, b"bytes", bytearray(b"x"), 1 + 2j):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})  # type: ignore[dict-item]

    def test_non_finite_float_raises_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_record({"v": [bad]})

    def test_huge_int_is_accepted_without_float_conversion(self) -> None:
        huge = 10**400
        result = redact_record({"v": huge})
        self.assertEqual(result.value["v"], huge)

    def test_depth_boundary(self) -> None:
        ok: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            ok = {"n": ok}
        redact_record({"root": ok})
        too_deep: object = "leaf"
        for _ in range(MAX_DEPTH + 1):
            too_deep = [too_deep]
        with self.assertRaises(ValueError):
            redact_record({"root": too_deep})

    def test_cycle_raises_value_error(self) -> None:
        cyclic: list[object] = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            redact_record({"v": cyclic})
        loop: dict[str, object] = {}
        loop["self"] = loop
        with self.assertRaises(ValueError):
            redact_record(loop)

    def test_shared_non_cyclic_reference_is_allowed(self) -> None:
        shared = {"msg": "a@b.co"}
        result = redact_record({"a": shared, "b": shared})
        self.assertEqual(result.value["a"], {"msg": REDACTED_EMAIL})
        self.assertEqual(result.value["b"], {"msg": REDACTED_EMAIL})
        self.assertEqual(result.report.count_for(RULE_EMAIL), 2)


class RedactJsonLineTests(unittest.TestCase):
    def test_output_is_canonical_sorted_compact_json(self) -> None:
        result = redact_json_line('{"b": 1, "a": {"y": "x", "x": "y"}}')
        self.assertEqual(result.value, '{"a":{"x":"y","y":"x"},"b":1}')

    def test_same_record_different_key_order_serializes_identically(self) -> None:
        one = redact_json_line('{"a": 1, "b": "c@d.io"}')
        two = redact_json_line('{"b": "c@d.io", "a": 1}')
        self.assertEqual(one, two)

    def test_redacts_and_reports(self) -> None:
        line = json.dumps({"msg": "password=x", "mail": "a@b.co"})
        result = redact_json_line(line)
        self.assertEqual(
            json.loads(result.value),
            {"msg": f"password={REDACTED}", "mail": REDACTED_EMAIL},
        )
        self.assertEqual(result.report.count_for(RULE_CREDENTIAL_ASSIGNMENT), 1)
        self.assertEqual(result.report.count_for(RULE_EMAIL), 1)

    def test_non_ascii_is_kept_unescaped(self) -> None:
        result = redact_json_line('{"msg": "héllo"}')
        self.assertEqual(result.value, '{"msg":"héllo"}')

    def test_empty_and_blank_lines_raise_value_error(self) -> None:
        for bad in ("", "   ", "\n\t"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_malformed_json_raises_value_error(self) -> None:
        for bad in ('{"a": 1', "{a: 1}", "not json", '{"a": 1} trailing'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_object_json_raises_value_error(self) -> None:
        for bad in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_finite_json_numbers_raise_value_error(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_length_boundary(self) -> None:
        pad = "x" * (MAX_JSON_CHARS - len('{"v":""}'))
        redact_json_line('{"v":"' + pad + '"}')
        with self.assertRaises(ValueError):
            redact_json_line('{"v":"' + pad + 'x"}')

    def test_non_string_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", {"a": 1}, ["{}"]):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]


class ResultTypeTests(unittest.TestCase):
    def test_report_count_for_absent_rule_is_zero(self) -> None:
        self.assertEqual(RedactionReport().count_for(RULE_EMAIL), 0)

    def test_report_total_sums_counts(self) -> None:
        report = RedactionReport((RuleCount(RULE_EMAIL, 2), RuleCount(RULE_API_KEY, 3)))
        self.assertEqual(report.total, 5)
        self.assertEqual(report.count_for(RULE_API_KEY), 3)

    def test_results_are_frozen(self) -> None:
        result = redact_text("a")
        self.assertIsInstance(result, RedactionResult)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.value = "b"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.report.counts = ()  # type: ignore[misc]

    def test_rule_ids_are_unique_and_cover_all_rules(self) -> None:
        self.assertEqual(len(RULE_IDS), len(set(RULE_IDS)))
        self.assertEqual(
            set(RULE_IDS),
            {
                RULE_URL_CREDENTIALS,
                RULE_BEARER_TOKEN,
                RULE_CREDENTIAL_ASSIGNMENT,
                RULE_API_KEY,
                RULE_EMAIL,
                RULE_SENSITIVE_KEY,
            },
        )


if __name__ == "__main__":
    unittest.main()
