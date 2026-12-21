import dataclasses
import itertools
import json
import re
import unittest
from typing import Any

from repo_ready.api_error_code_catalog_check import (
    CLIENT_ERROR_RANGE,
    IDENTIFIER_PATTERN,
    RULES,
    SERVER_ERROR_RANGE,
    SEVERITIES,
    CatalogFinding,
    CatalogReport,
    ErrorCode,
    RaisedErrorCode,
    check_error_code_catalog,
    http_status_code,
    normalize_identifier,
    render_report,
)

# A small catalog for a public repo: three documented codes and one raise site
# per code.  The same shape works unchanged for a private repo.
CATALOG: list[ErrorCode] = [
    ErrorCode("order_not_found", 404, "ORDER_NOT_FOUND"),
    ErrorCode("invalid_amount", 422, "INVALID_AMOUNT"),
    ErrorCode("internal_error", 500, "INTERNAL_ERROR"),
]
RAISES: list[RaisedErrorCode] = [
    RaisedErrorCode("src/api/orders.py", "ORDER_NOT_FOUND"),
    RaisedErrorCode("src/api/orders.py", "order_not_found"),
    RaisedErrorCode("src/api/payments.py", "INVALID_AMOUNT"),
    RaisedErrorCode("src/api/server.py", "INTERNAL_ERROR"),
]


def check(catalog: Any = None, raises: Any = None, **kwargs: Any) -> CatalogReport:
    """Run the checker with ``CATALOG`` and ``RAISES`` as defaults."""
    return check_error_code_catalog(
        CATALOG if catalog is None else catalog,
        RAISES if raises is None else raises,
        **kwargs,
    )


def rule_names(report: CatalogReport) -> list[str]:
    return [finding.rule for finding in report.findings]


def without_unused(report: CatalogReport) -> list[str]:
    return [rule for rule in rule_names(report) if rule != "unused_catalog_code"]


class TestCleanCatalog(unittest.TestCase):
    def test_clean_catalog_passes(self) -> None:
        report = check()
        self.assertTrue(report.clean)
        self.assertTrue(report.ok)
        self.assertEqual(report.total_findings, 0)
        self.assertEqual(report.findings, ())
        self.assertEqual(
            report.documented_codes,
            ("internal_error", "invalid_amount", "order_not_found"),
        )
        self.assertEqual(
            report.raised_codes,
            ("INTERNAL_ERROR", "INVALID_AMOUNT", "ORDER_NOT_FOUND"),
        )

    def test_clean_catalog_for_a_public_repo_and_a_private_repo(self) -> None:
        for label in ("public repo", "private repo"):
            with self.subTest(label=label):
                report = check(
                    [{"code": "not_allowed", "http_status": 403, "identifier": "NOT_ALLOWED"}],
                    [{"path": "src/guard.py", "code": "NOT_ALLOWED"}],
                )
                self.assertTrue(report.clean, label)
                self.assertEqual(report.findings, ())

    def test_catalog_as_mapping_is_accepted(self) -> None:
        catalog = {
            "order_not_found": {"http_status": 404, "identifier": "ORDER_NOT_FOUND"},
            "invalid_amount": {"http_status": "422", "identifier": "INVALID_AMOUNT"},
        }
        report = check(
            catalog,
            [
                {"path": "src/api/orders.py", "code": "order not found"},
                {"path": "src/api/payments.py", "code": "INVALID-AMOUNT"},
            ],
        )
        self.assertTrue(report.clean)

    def test_empty_inputs_are_clean(self) -> None:
        report = check_error_code_catalog({}, [])
        self.assertTrue(report.clean)
        self.assertEqual(report.documented_codes, ())
        self.assertEqual(report.raised_codes, ())

    def test_none_inputs_are_clean(self) -> None:
        report = check_error_code_catalog(None, None)
        self.assertTrue(report.clean)
        self.assertEqual(report.total_findings, 0)

    def test_catalog_as_generator_is_accepted(self) -> None:
        catalog = (
            ErrorCode(code, status, code.upper())
            for code, status in (("a_error", 400), ("b_error", 500))
        )
        report = check(
            catalog,
            [RaisedErrorCode("src/a.py", "a_error"), RaisedErrorCode("src/b.py", "B_ERROR")],
        )
        self.assertTrue(report.clean)

    def test_raises_as_generator_is_accepted(self) -> None:
        raises = (
            RaisedErrorCode("src/a.py", code)
            for code in ("ORDER_NOT_FOUND", "INVALID_AMOUNT", "INTERNAL_ERROR")
        )
        report = check(raises=raises)
        self.assertTrue(report.clean)

    def test_status_range_edges_are_documented_error_statuses(self) -> None:
        catalog = [
            ErrorCode("client_edge", CLIENT_ERROR_RANGE[0], "CLIENT_EDGE"),
            ErrorCode("server_edge", SERVER_ERROR_RANGE[1], "SERVER_EDGE"),
        ]
        report = check(
            catalog,
            [
                RaisedErrorCode("src/a.py", "CLIENT_EDGE"),
                RaisedErrorCode("src/b.py", "SERVER_EDGE"),
            ],
        )
        self.assertTrue(report.clean)


class TestNormalizeIdentifier(unittest.TestCase):
    def test_spellings_of_one_identifier_agree(self) -> None:
        spellings = [
            "order_not_found",
            "ORDER_NOT_FOUND",
            "order not found",
            "order.not.found",
            "Order-Not-Found",
            "  order_not_found  ",
            '"order_not_found"',
            "'ORDER_NOT_FOUND'",
        ]
        for spelling in spellings:
            with self.subTest(spelling=spelling):
                self.assertEqual(normalize_identifier(spelling), "ORDER_NOT_FOUND")

    def test_invalid_spellings_return_none(self) -> None:
        invalid = [
            "",
            "   ",
            None,
            3,
            ["order_not_found"],
            "order__not",
            "order_-not",
            "order -not",
            "order--not",
            "order..not",
            "-order",
            "order-",
            ".order",
            "order.",
            "1ORDER",
            "_ORDER",
            "order ! found",
            'order"not',
            "order`not",
            "order/not",
            "a" * 65,
        ]
        for value in invalid:
            with self.subTest(value=value):
                self.assertIsNone(normalize_identifier(value))

    def test_result_matches_the_identifier_pattern(self) -> None:
        for spelling in ("order_not_found", "a", "HTTP_404", "v2_error_code"):
            result = normalize_identifier(spelling)
            with self.subTest(spelling=spelling):
                self.assertIsNotNone(result)
                assert result is not None
                self.assertRegex(result, IDENTIFIER_PATTERN)

    def test_identifier_length_boundary(self) -> None:
        longest = "A" * 64
        self.assertEqual(normalize_identifier(longest), longest)
        self.assertIsNone(normalize_identifier(longest + "A"))

    def test_lower_case_and_mixed_separators_normalize(self) -> None:
        self.assertEqual(normalize_identifier("rate limit.exceeded"), "RATE_LIMIT_EXCEEDED")
        self.assertEqual(normalize_identifier("rate-limit.exceeded"), "RATE_LIMIT_EXCEEDED")

    def test_pattern_compiles(self) -> None:
        self.assertIsNotNone(re.compile(IDENTIFIER_PATTERN).match("A"))
        self.assertIsNone(re.compile(IDENTIFIER_PATTERN).match("1A"))


class TestHttpStatusCode(unittest.TestCase):
    def test_integers_from_100_to_599(self) -> None:
        for status in (100, 200, 404, 418, 499, 500, 599):
            with self.subTest(status=status):
                self.assertEqual(http_status_code(status), status)

    def test_three_digit_strings_are_parsed(self) -> None:
        self.assertEqual(http_status_code("404"), 404)
        self.assertEqual(http_status_code(" 500 "), 500)

    def test_values_outside_the_range_are_none(self) -> None:
        bad_values = [
            0,
            99,
            600,
            1000,
            -404,
            "099",
            "1000",
            "40",
            "abc",
            "",
            None,
            True,
            False,
            404.0,
            ["404"],
        ]
        for value in bad_values:
            with self.subTest(value=value):
                self.assertIsNone(http_status_code(value))


class TestRaisedCodeFindings(unittest.TestCase):
    def test_undocumented_code_reports_both_rules(self) -> None:
        report = check(raises=RAISES + [RaisedErrorCode("src/api/orders.py", "not_documented")])
        self.assertFalse(report.ok)
        self.assertEqual(
            [(f.rule, f.code, f.identifier, f.path) for f in report.findings],
            [
                ("undocumented_code", "not_documented", "NOT_DOCUMENTED", "src/api/orders.py"),
                ("invalid_http_status", "not_documented", "NOT_DOCUMENTED", "src/api/orders.py"),
            ],
        )

    def test_missing_catalog_entry_is_undocumented(self) -> None:
        report = check(catalog=[], raises=[RaisedErrorCode("src/a.py", "order_not_found")])
        self.assertEqual(rule_names(report), ["undocumented_code", "invalid_http_status"])

    def test_invalid_raised_spelling_is_rejected_before_lookup(self) -> None:
        for bad in ("order__not_found", "-order", "1ST_ERROR", "order!", "order / not"):
            with self.subTest(bad=bad):
                report = check(catalog=[], raises=[RaisedErrorCode("src/a.py", bad)])
                self.assertEqual(rule_names(report), ["invalid_error_code"])
                finding = report.findings[0]
                self.assertEqual(finding.severity, "error")
                self.assertEqual(finding.path, "src/a.py")
                self.assertEqual(finding.code, bad)
                self.assertIsNone(finding.identifier)

    def test_raise_with_no_code_is_invalid(self) -> None:
        report = check(catalog=[], raises=[RaisedErrorCode("src/a.py")])
        self.assertEqual(rule_names(report), ["invalid_error_code"])
        self.assertIsNone(report.findings[0].code)

    def test_bare_path_raise_is_invalid(self) -> None:
        report = check(catalog=[], raises=["src/a.py"])
        self.assertEqual(rule_names(report), ["invalid_error_code"])
        self.assertEqual(report.findings[0].path, "src/a.py")

    def test_every_raise_site_is_reported(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 400, "KNOWN")],
            raises=[
                RaisedErrorCode("src/a.py", "KNOWN"),
                RaisedErrorCode("src/b.py", "MISSING"),
                RaisedErrorCode("src/c.py", "MISSING"),
            ],
        )
        undocumented = report.for_rule("undocumented_code")
        self.assertEqual([f.path for f in undocumented], ["src/b.py", "src/c.py"])

    def test_raised_codes_include_undocumented_identifiers(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 400, "KNOWN")],
            raises=[
                RaisedErrorCode("src/a.py", "KNOWN"),
                RaisedErrorCode("src/b.py", "not known"),
                RaisedErrorCode("src/c.py", "broken--code"),
            ],
        )
        self.assertEqual(report.raised_codes, ("KNOWN", "NOT_KNOWN"))

    def test_undocumented_finding_keeps_the_raised_spelling(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 400, "KNOWN")],
            raises=[RaisedErrorCode("src/b.py", "not known")],
        )
        finding = report.for_rule("undocumented_code")[0]
        self.assertEqual(finding.code, "not known")
        self.assertEqual(finding.identifier, "NOT_KNOWN")


class TestCatalogValidation(unittest.TestCase):
    def test_malformed_entries_are_reported_as_warnings(self) -> None:
        cases = [
            {"http_status": 404, "identifier": "NO_CODE_HERE"},
            {"code": "", "http_status": 404, "identifier": "EMPTY_CODE"},
            {"code": "   ", "http_status": 404, "identifier": "BLANK_CODE"},
            {"code": "missing_status", "identifier": "MISSING_STATUS"},
            {"code": "missing_identifier", "http_status": 404},
            {"code": "bad_identifier", "http_status": 404, "identifier": "bad--identifier"},
            {"code": "leading_digit", "http_status": 404, "identifier": "1BAD"},
            {"code": "bad_status", "http_status": 999, "identifier": "BAD_STATUS"},
            {"code": "float_status", "http_status": 404.0, "identifier": "FLOAT_STATUS"},
            {"code": "bool_status", "http_status": True, "identifier": "BOOL_STATUS"},
        ]
        for entry in cases:
            with self.subTest(entry=entry):
                report = check(catalog=[entry], raises=[])
                self.assertEqual(without_unused(report), ["malformed_catalog_entry"])
                self.assertEqual(report.findings[0].severity, "warning")
                self.assertFalse(report.ok)

    def test_malformed_entry_mentions_the_problem(self) -> None:
        report = check(
            catalog=[{"code": "bad_identifier", "http_status": 404, "identifier": "bad--id"}],
            raises=[],
        )
        message = report.findings[0].message
        self.assertIn("bad_identifier", message)
        self.assertIn("identifier", message)

    def test_documented_status_outside_error_ranges_is_invalid(self) -> None:
        for status in (200, 204, 302, 399):
            with self.subTest(status=status):
                report = check(catalog=[ErrorCode("client_info", status, "client_info")], raises=[])
                self.assertEqual(rule_names(report), ["invalid_http_status"])
                finding = report.findings[0]
                self.assertEqual(finding.severity, "error")
                self.assertEqual(finding.code, "client_info")
                self.assertEqual(finding.identifier, "CLIENT_INFO")

    def test_raise_matching_an_out_of_range_status_is_not_clean(self) -> None:
        report = check(
            catalog=[ErrorCode("redirect", 302, "redirect")],
            raises=[RaisedErrorCode("src/a.py", "REDIRECT")],
        )
        self.assertEqual(rule_names(report), ["invalid_http_status", "invalid_http_status"])

    def test_duplicate_identifier_reports_the_later_code(self) -> None:
        catalog = [
            ErrorCode("first", 404, "SHARED"),
            ErrorCode("second", 409, "shared"),
        ]
        report = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", "SHARED")])
        duplicates = report.for_rule("duplicate_identifier")
        self.assertEqual(len(duplicates), 1)
        self.assertEqual(duplicates[0].code, "second")
        self.assertEqual(duplicates[0].identifier, "SHARED")
        self.assertEqual(duplicates[0].severity, "error")

    def test_duplicate_identifier_is_independent_of_catalog_order(self) -> None:
        catalog = [
            ErrorCode("first", 404, "shared"),
            ErrorCode("second", 409, "shared"),
        ]
        for order in (catalog, list(reversed(catalog))):
            report = check(catalog=order, raises=[RaisedErrorCode("src/a.py", "SHARED")])
            self.assertEqual([f.code for f in report.for_rule("duplicate_identifier")], ["second"])

    def test_duplicate_identifier_matches_spellings(self) -> None:
        catalog = [
            ErrorCode("first", 404, "order_not_found"),
            ErrorCode("second", 409, "Order Not Found"),
        ]
        report = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", "ORDER_NOT_FOUND")])
        self.assertEqual(
            [f.code for f in report.for_rule("duplicate_identifier")],
            ["second"],
        )

    def test_duplicate_code_in_an_iterable_is_reported(self) -> None:
        catalog = [
            ErrorCode("same", 404, "SAME"),
            ErrorCode("same", 409, "SAME_AGAIN"),
        ]
        report = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", "SAME")])
        self.assertIn("malformed_catalog_entry", rule_names(report))

    def test_duplicate_code_documents_nothing_until_fixed(self) -> None:
        catalog = [
            ErrorCode("same", 404, "SAME"),
            ErrorCode("same", 409, "SAME_AGAIN"),
        ]
        report = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", "SAME")])
        self.assertEqual(
            rule_names(report),
            ["invalid_http_status", "malformed_catalog_entry"],
        )
        self.assertEqual(report.for_rule("undocumented_code"), ())

    def test_duplicate_code_result_is_order_independent(self) -> None:
        catalog = [
            ErrorCode("same", 404, "SAME"),
            ErrorCode("same", 409, "SAME_AGAIN"),
        ]
        raises = [RaisedErrorCode("src/a.py", "SAME")]
        forward = check(catalog=catalog, raises=raises)
        backward = check(catalog=list(reversed(catalog)), raises=raises)
        self.assertEqual(forward, backward)

    def test_documented_codes_list_every_declared_code(self) -> None:
        report = check(
            catalog=[
                ErrorCode("b_code", 404, "B_CODE"),
                {"code": "a_code", "http_status": 422, "identifier": "A_CODE"},
                {"code": "bad_status", "http_status": 999, "identifier": "BAD_STATUS"},
            ],
            raises=[],
        )
        self.assertEqual(report.documented_codes, ("a_code", "b_code", "bad_status"))

    def test_catalog_identifiers_accept_documented_spellings(self) -> None:
        catalog = [
            ErrorCode("order_not_found", 404, "ORDER_NOT_FOUND"),
            ErrorCode("rate_limited", 429, "rate_limited"),
            ErrorCode("invalid_amount", 422, "Invalid Amount"),
        ]
        report = check(
            catalog=catalog,
            raises=[
                RaisedErrorCode("src/a.py", "order not found"),
                RaisedErrorCode("src/b.py", "RATE_LIMITED"),
                RaisedErrorCode("src/c.py", "INVALID_AMOUNT"),
            ],
        )
        self.assertTrue(report.clean)


class TestUnusedCatalogCodes(unittest.TestCase):
    def test_unused_code_is_an_info_by_default(self) -> None:
        catalog = CATALOG + [ErrorCode("unused_code", 409, "UNUSED_CODE")]
        report = check(catalog=catalog, raises=RAISES)
        self.assertEqual(rule_names(report), ["unused_catalog_code"])
        finding = report.findings[0]
        self.assertEqual(finding.severity, "info")
        self.assertEqual(finding.identifier, "UNUSED_CODE")
        self.assertEqual(finding.path, None)
        self.assertTrue(report.ok)
        self.assertFalse(report.clean)

    def test_unused_code_can_be_a_warning(self) -> None:
        report = check(
            catalog=CATALOG + [ErrorCode("unused_code", 409, "UNUSED_CODE")],
            raises=RAISES,
            unused_is_warning=True,
        )
        finding = report.for_rule("unused_catalog_code")[0]
        self.assertEqual(finding.severity, "warning")
        self.assertFalse(report.ok)

    def test_raising_any_spelling_marks_the_code_used(self) -> None:
        catalog = [ErrorCode("order_not_found", 404, "ORDER_NOT_FOUND")]
        spellings = ("order_not_found", "ORDER_NOT_FOUND", "order-not-found", "order not found")
        for spelling in spellings:
            with self.subTest(spelling=spelling):
                report = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", spelling)])
                self.assertEqual(report.for_rule("unused_catalog_code"), ())

    def test_unused_not_reported_for_malformed_entries(self) -> None:
        report = check(
            catalog=[{"code": "broken", "http_status": 999, "identifier": "BROKEN"}],
            raises=[],
        )
        self.assertEqual(report.for_rule("unused_catalog_code"), ())

    def test_unused_warning_must_be_a_boolean(self) -> None:
        for bad in (1, "yes", None):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    check(unused_is_warning=bad)


class TestOrderingAndDeterminism(unittest.TestCase):
    def test_findings_follow_rule_order_then_path(self) -> None:
        catalog = [
            {"code": "bad_status", "http_status": 200, "identifier": "bad_status"},
            {"code": "no_status", "identifier": "no_status"},
            ErrorCode("ok", 404, "ok"),
            ErrorCode("unused", 409, "unused"),
            ErrorCode("dup_a", 404, "dup"),
            ErrorCode("dup_b", 409, "dup"),
        ]
        raises = [
            {"path": "src/z.py", "code": "missing"},
            {"path": "src/a.py", "code": "missing"},
            {"path": "src/a.py", "code": "not valid!"},
            {"path": "src/a.py", "code": "OK"},
        ]
        report = check(catalog=catalog, raises=raises)
        expected = [
            "invalid_error_code",
            "undocumented_code",
            "undocumented_code",
            "invalid_http_status",
            "invalid_http_status",
            "invalid_http_status",
            "malformed_catalog_entry",
            "duplicate_identifier",
            "unused_catalog_code",
            "unused_catalog_code",
        ]
        self.assertEqual(rule_names(report), expected)
        order = [RULES.index(rule) for rule in rule_names(report)]
        self.assertEqual(order, sorted(order))

    def test_same_rule_findings_sort_by_path_then_code(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[
                RaisedErrorCode("src/b.py", "MISSING"),
                RaisedErrorCode("src/a.py", "OTHER"),
                RaisedErrorCode("src/a.py", "MISSING"),
                RaisedErrorCode("src/a.py", "KNOWN"),
            ],
        )
        self.assertEqual(
            [(f.path, f.code) for f in report.for_rule("undocumented_code")],
            [("src/a.py", "MISSING"), ("src/a.py", "OTHER"), ("src/b.py", "MISSING")],
        )

    def test_findings_sort_by_path_for_invalid_codes(self) -> None:
        report = check(
            catalog=[],
            raises=[
                RaisedErrorCode("src/z.py", "bad one!"),
                RaisedErrorCode("src/a.py", "bad two!"),
            ],
        )
        self.assertEqual(
            [f.path for f in report.for_rule("invalid_error_code")],
            ["src/a.py", "src/z.py"],
        )

    def test_result_is_independent_of_input_order(self) -> None:
        catalog = [
            ErrorCode("order_not_found", 404, "ORDER_NOT_FOUND"),
            ErrorCode("invalid_amount", 422, "INVALID_AMOUNT"),
            ErrorCode("unused", 409, "UNUSED"),
        ]
        raises = [
            RaisedErrorCode("src/a.py", "ORDER_NOT_FOUND"),
            RaisedErrorCode("src/b.py", "MISSING"),
            RaisedErrorCode("src/a.py", "broken!"),
            RaisedErrorCode("src/c.py", "invalid_amount"),
        ]
        expected = check(catalog=catalog, raises=raises)
        for catalog_order in itertools.permutations(catalog):
            for raises_order in itertools.permutations(raises):
                report = check(catalog=list(catalog_order), raises=list(raises_order))
                self.assertEqual(report, expected)

    def test_repeated_checks_are_equal(self) -> None:
        self.assertEqual(check(), check())

    def test_rule_totals_match_findings(self) -> None:
        report = check(
            catalog=CATALOG + [ErrorCode("unused", 409, "UNUSED")],
            raises=RAISES + [RaisedErrorCode("src/a.py", "missing")],
        )
        names = rule_names(report)
        self.assertEqual(report.rule_totals, {rule: names.count(rule) for rule in RULES})
        self.assertEqual(sum(report.severity_totals.values()), report.total_findings)
        self.assertEqual(report.total_findings, len(report.findings))

    def test_for_rule_returns_findings_in_report_order(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[
                RaisedErrorCode("src/b.py", "missing"),
                RaisedErrorCode("src/a.py", "missing"),
            ],
        )
        self.assertEqual(
            report.for_rule("undocumented_code"),
            tuple(f for f in report.findings if f.rule == "undocumented_code"),
        )

    def test_for_rule_rejects_unknown_rule(self) -> None:
        with self.assertRaises(ValueError):
            check().for_rule("not-a-rule")

    def test_findings_and_reports_are_frozen(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings[0].rule = "other"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.findings = ()  # type: ignore[misc]
        self.assertIsInstance(report.findings[0], CatalogFinding)

    def test_raised_codes_hold_only_valid_identifiers(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[
                RaisedErrorCode("src/a.py", "KNOWN"),
                RaisedErrorCode("src/b.py", "broken!"),
                RaisedErrorCode("src/c.py"),
            ],
        )
        self.assertEqual(report.raised_codes, ("KNOWN",))

    def test_finding_to_dict_has_every_field(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        payload = report.findings[0].to_dict()
        self.assertEqual(
            set(payload),
            {"rule", "severity", "code", "identifier", "path", "message"},
        )
        self.assertEqual(payload["rule"], "undocumented_code")


class TestReportSerialisation(unittest.TestCase):
    REPORT_KEYS = {
        "documented_codes",
        "raised_codes",
        "total_findings",
        "rule_totals",
        "severity_totals",
        "clean",
        "ok",
        "findings",
    }

    def test_to_dict_round_trips_through_json(self) -> None:
        report = check(
            catalog=CATALOG + [ErrorCode("unused", 409, "unused")],
            raises=RAISES + [RaisedErrorCode("src/a.py", "missing")],
        )
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(set(payload), self.REPORT_KEYS)
        self.assertEqual(payload["documented_codes"], list(report.documented_codes))
        self.assertEqual(payload["raised_codes"], list(report.raised_codes))
        self.assertEqual(payload["total_findings"], report.total_findings)
        self.assertEqual(payload["rule_totals"], report.rule_totals)
        self.assertEqual(payload["severity_totals"], report.severity_totals)
        self.assertEqual(payload["clean"], report.clean)
        self.assertEqual(payload["ok"], report.ok)
        for item, finding in zip(payload["findings"], report.findings):
            self.assertEqual(item, finding.to_dict())
        self.assertEqual(json.loads(json.dumps(payload)), payload)

    def test_to_dict_of_clean_report(self) -> None:
        payload = check().to_dict()
        self.assertEqual(set(payload), self.REPORT_KEYS)
        self.assertEqual(payload["findings"], [])
        self.assertTrue(payload["clean"])
        self.assertTrue(payload["ok"])

    def test_totals_use_declared_order(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        self.assertEqual(list(report.rule_totals), list(RULES))
        self.assertEqual(list(report.severity_totals), list(SEVERITIES))

    def test_ok_is_false_with_an_error_or_warning(self) -> None:
        error_report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        warning_report = check(
            catalog=[{"code": "no_status", "identifier": "NO_STATUS"}],
            raises=[],
        )
        info_report = check(catalog=[ErrorCode("unused", 404, "unused")], raises=[])
        self.assertFalse(error_report.ok)
        self.assertFalse(warning_report.ok)
        self.assertTrue(info_report.ok)


class TestRenderReport(unittest.TestCase):
    def test_clean_report_says_clean(self) -> None:
        text = render_report(check())
        self.assertIn("status: PASS", text)
        self.assertIn("clean:", text)
        self.assertNotIn("findings:", text)
        self.assertTrue(text.endswith("\n"))

    def test_failing_report_lists_findings(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        text = render_report(report)
        self.assertIn("status: FAIL", text)
        self.assertIn("findings:", text)
        self.assertIn("[undocumented_code]", text)
        self.assertIn("[invalid_http_status]", text)
        for finding in report.findings:
            self.assertIn(finding.message, text)

    def test_finding_lines_show_the_path(self) -> None:
        report = check(
            catalog=[ErrorCode("known", 404, "known")],
            raises=[RaisedErrorCode("src/a.py", "MISSING")],
        )
        self.assertIn("(src/a.py)", render_report(report))

    def test_report_with_only_info_still_passes(self) -> None:
        report = check(
            catalog=CATALOG + [ErrorCode("unused", 409, "unused")],
            raises=RAISES,
        )
        self.assertIn("status: PASS", render_report(report))

    def test_render_is_deterministic(self) -> None:
        report = check(raises=RAISES + [RaisedErrorCode("src/a.py", "missing")])
        self.assertEqual(render_report(report), render_report(report))

    def test_render_rejects_other_values(self) -> None:
        with self.assertRaises(TypeError):
            render_report("not a report")  # type: ignore[arg-type]


class TestInputValidation(unittest.TestCase):
    def test_string_catalog_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_error_code_catalog("order_not_found", [])

    def test_non_iterable_catalog_is_rejected(self) -> None:
        for bad in (5, object()):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    check_error_code_catalog(bad, [])

    def test_bad_catalog_entries_are_rejected(self) -> None:
        for bad in ([None], [42], ["order_not_found"], [("code", 404)]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    check_error_code_catalog(bad, [])

    def test_bad_catalog_values_in_a_mapping_are_rejected(self) -> None:
        for bad in (None, 404, "order_not_found", ["404"]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    check_error_code_catalog({"order_not_found": bad}, [])

    def test_raised_error_code_is_not_a_catalog_entry(self) -> None:
        with self.assertRaises(TypeError):
            check_error_code_catalog(RAISES, RAISES)

    def test_string_raises_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_error_code_catalog(CATALOG, "ORDER_NOT_FOUND")

    def test_non_iterable_raises_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_error_code_catalog(CATALOG, 5)

    def test_bad_raise_entries_are_rejected(self) -> None:
        for bad in ([None], [42], [ErrorCode("a", 404, "A")]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    check_error_code_catalog(CATALOG, bad)

    def test_bytes_inputs_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            check_error_code_catalog(b"order_not_found", [])
        with self.assertRaises(TypeError):
            check_error_code_catalog(CATALOG, b"ORDER_NOT_FOUND")

    def test_error_mentions_the_offending_value(self) -> None:
        with self.assertRaises(TypeError) as caught:
            check_error_code_catalog({"order_not_found": 404}, [])
        self.assertIn("order_not_found", str(caught.exception))


class TestPathNormalization(unittest.TestCase):
    def test_backslashes_and_double_slashes_are_normalized(self) -> None:
        report = check(catalog=[], raises=[RaisedErrorCode(" src\\api\\orders.py ", "missing")])
        self.assertEqual(report.findings[0].path, "src/api/orders.py")

    def test_repeated_raises_are_each_reported(self) -> None:
        report = check(
            catalog=[],
            raises=[
                RaisedErrorCode("src\\api//orders.py", "missing"),
                RaisedErrorCode("./src/api/orders.py", "missing"),
            ],
        )
        self.assertEqual(
            [f.path for f in report.for_rule("undocumented_code")],
            ["./src/api/orders.py", "src/api/orders.py"],
        )

    def test_trailing_slash_is_kept_as_written(self) -> None:
        report = check(catalog=[], raises=[RaisedErrorCode("src/api/", "missing")])
        self.assertEqual(report.findings[0].path, "src/api/")

    def test_blank_and_non_string_paths_are_none(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad):
                report = check(catalog=[], raises=[{"path": bad, "code": "missing"}])
                self.assertIsNone(report.findings[0].path)

    def test_mapping_path_forms_normalize_the_same_way(self) -> None:
        as_object = check(catalog=[], raises=[RaisedErrorCode("src\\a\\b.py", "missing")])
        as_mapping = check(catalog=[], raises=[{"path": "src\\a\\b.py", "code": "missing"}])
        self.assertEqual(as_object, as_mapping)


class TestMappingAndObjectForms(unittest.TestCase):
    def test_raise_mapping_matches_raised_error_code_object(self) -> None:
        catalog = [ErrorCode("known", 404, "known")]
        as_object = check(catalog=catalog, raises=[RaisedErrorCode("src/a.py", "KNOWN")])
        as_mapping = check(catalog=catalog, raises=[{"path": "src/a.py", "code": "KNOWN"}])
        self.assertEqual(as_object, as_mapping)

    def test_mapping_raise_without_code_is_invalid(self) -> None:
        report = check(catalog=[], raises=[{"path": "src/a.py"}])
        self.assertEqual(rule_names(report), ["invalid_error_code"])

    def test_catalog_mapping_key_is_the_code(self) -> None:
        report = check(
            catalog={"order_not_found": {"http_status": 404, "identifier": "ORDER_NOT_FOUND"}},
            raises=[{"path": "src/a.py", "code": "order not found"}],
        )
        self.assertTrue(report.clean)
        self.assertEqual(report.documented_codes, ("order_not_found",))

    def test_catalog_mapping_key_wins_over_entry_code(self) -> None:
        report = check(
            catalog={"key_code": {"code": "other", "http_status": 404, "identifier": "KEY_CODE"}},
            raises=[{"path": "src/a.py", "code": "KEY_CODE"}],
        )
        self.assertTrue(report.clean)
        self.assertEqual(report.documented_codes, ("key_code",))

    def test_catalog_mapping_without_key_uses_entry_code(self) -> None:
        report = check(
            catalog=[{"code": "entry_code", "http_status": 404, "identifier": "ENTRY_CODE"}],
            raises=[{"path": "src/a.py", "code": "ENTRY_CODE"}],
        )
        self.assertTrue(report.clean)
        self.assertEqual(report.documented_codes, ("entry_code",))

    def test_status_can_be_a_three_digit_string(self) -> None:
        report = check(
            catalog={"order_not_found": {"http_status": "404", "identifier": "ORDER_NOT_FOUND"}},
            raises=[{"path": "src/a.py", "code": "ORDER_NOT_FOUND"}],
        )
        self.assertTrue(report.clean)

    def test_status_boundaries_as_strings(self) -> None:
        for raw, status in (("100", 100), ("599", 599)):
            with self.subTest(raw=raw):
                self.assertEqual(http_status_code(raw), status)

    def test_error_code_object_without_code_attribute_is_malformed(self) -> None:
        report = check(catalog=[{"identifier": "NO_CODE", "http_status": 404}], raises=[])
        self.assertEqual(without_unused(report), ["malformed_catalog_entry"])

    def test_extra_mapping_fields_are_ignored(self) -> None:
        report = check(
            catalog={
                "order_not_found": {
                    "http_status": 404,
                    "identifier": "ORDER_NOT_FOUND",
                    "message": "Missing order",
                }
            },
            raises=[{"path": "src/a.py", "code": "ORDER_NOT_FOUND", "line": 12}],
        )
        self.assertTrue(report.clean)


if __name__ == "__main__":
    unittest.main()
