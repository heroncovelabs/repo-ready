import unittest

from repo_ready.http_cache_validator_d25o5_199 import (
    AGE_LIMIT,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

NOW = 1_000_000.0


def decide(resp, req=None, *, shared=True, **kw):
    kw.setdefault("now", NOW)
    return decide_cache_action(resp, req, shared=shared, **kw)


class TestParsing(unittest.TestCase):
    def test_parses_max_age_case_insensitively(self) -> None:
        cc = parse_cache_control("Max-Age=60")
        self.assertEqual(cc.max_age, 60)

    def test_parses_all_named_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "S-MAXAGE=30, No-Cache, NO-STORE, Stale-While-Revalidate=5, "
            "IMMUTABLE, Private, Must-Revalidate"
        )
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.stale_while_revalidate, 5)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, frozenset())

    def test_public_directive_is_parsed(self) -> None:
        cc = parse_cache_control("PUBLIC")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_quoted_delta_seconds_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_quoted_string_with_comma_does_not_split(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Foo", max-age=7')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 7)

    def test_empty_and_none_headers_yield_defaults(self) -> None:
        for header in (None, "", "   ", " , , "):
            cc = parse_cache_control(header)
            self.assertIsNone(cc.max_age)
            self.assertFalse(cc.no_store)
            self.assertEqual(cc.malformed, frozenset())

    def test_request_side_headers_parse_the_same_way(self) -> None:
        cc = parse_cache_control("No-Cache, Max-Age=0")
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 0)


class TestDeltaSeconds(unittest.TestCase):
    def test_digits_parse(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)

    def test_value_above_limit_is_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31)), AGE_LIMIT)
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), AGE_LIMIT)
        self.assertEqual(parse_delta_seconds("99999999999999999999"), AGE_LIMIT)

    def test_value_at_limit_is_kept(self) -> None:
        self.assertEqual(parse_delta_seconds(str(2**31 - 1)), 2**31 - 1)

    def test_clamped_max_age_drives_lifetime(self) -> None:
        cc = parse_cache_control("max-age=3000000000")
        self.assertEqual(freshness_lifetime(cc, shared=False), AGE_LIMIT)

    def test_negative_is_rejected(self) -> None:
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds('"-1"'))

    def test_non_digit_values_are_rejected(self) -> None:
        for value in ("", "  ", "1.5", "1e3", "0x10", "+5", "12abc", '"', '""',
                      '" 5"', "\u00b2", "\u0661"):
            self.assertIsNone(parse_delta_seconds(value), value)

    def test_missing_value_is_rejected(self) -> None:
        self.assertIsNone(parse_delta_seconds(None))

    def test_missing_max_age_value_is_recorded_as_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_conflicting_duplicate_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_identical_duplicate_age_is_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)

    def test_s_maxage_ignored_in_private_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_s_maxage_alone_is_ignored_in_private_cache(self) -> None:
        cc = parse_cache_control("s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        cc = parse_cache_control('max-age=600, s-maxage="-5"')
        self.assertIn("s-maxage", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_is_ignored_in_private_cache(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_missing_s_maxage_in_shared_cache_uses_max_age(self) -> None:
        cc = parse_cache_control("max-age=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_malformed_max_age_yields_zero(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_age_header_counts_toward_age(self) -> None:
        self.assertEqual(current_age(30, NOW), 30)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(current_age(None, NOW, date=NOW - 50), 50)

    def test_larger_age_header_wins_over_date(self) -> None:
        self.assertEqual(current_age(90, NOW, date=NOW - 50), 90)

    def test_resident_time_is_added(self) -> None:
        self.assertEqual(
            current_age(10, NOW + 5, response_time=NOW), 15
        )

    def test_request_delay_counts_toward_age(self) -> None:
        self.assertEqual(
            current_age(10, NOW, request_time=NOW - 4, response_time=NOW), 14
        )


class TestDecisions(unittest.TestCase):
    def test_fresh_shared_response_is_stored_fresh(self) -> None:
        d = decide("max-age=60", age="10", shared=True)
        self.assertEqual(d.action, "store_fresh")
        self.assertEqual(d.freshness_lifetime, 60)
        self.assertEqual(d.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        d = decide("max-age=60", age="60")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "stale")

    def test_s_maxage_changes_shared_decision_only(self) -> None:
        resp = "max-age=600, s-maxage=30"
        self.assertEqual(decide(resp, age="100", shared=True).action, "revalidate")
        self.assertEqual(decide(resp, age="100", shared=False).action, "store_fresh")

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        d = decide('max-age=600, s-maxage="x"', age="1", shared=True)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_does_not_block_private_cache(self) -> None:
        d = decide("max-age=600, s-maxage=x", age="1", shared=False)
        self.assertEqual(d.action, "store_fresh")

    def test_private_response_bypasses_shared_cache(self) -> None:
        d = decide("private, max-age=600", age="0", shared=True)
        self.assertEqual(d.action, "bypass")

    def test_private_response_is_stored_by_private_cache(self) -> None:
        d = decide("private, max-age=600", age="0", shared=False)
        self.assertEqual(d.action, "store_fresh")

    def test_no_store_response_bypasses_even_when_fresh(self) -> None:
        d = decide("no-store, max-age=600", age="0")
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "response no-store")

    def test_no_store_takes_precedence_over_stale_while_revalidate(self) -> None:
        d = decide("no-store, max-age=1, stale-while-revalidate=600", age="5")
        self.assertEqual(d.action, "bypass")

    def test_no_store_takes_precedence_over_no_cache(self) -> None:
        d = decide("no-store, no-cache, max-age=60", age="0")
        self.assertEqual(d.action, "bypass")

    def test_request_no_store_bypasses_even_when_response_is_fresh(self) -> None:
        d = decide("max-age=600", "no-store", age="0")
        self.assertEqual(d.action, "bypass")
        self.assertEqual(d.reason, "request no-store")

    def test_request_no_store_takes_precedence_over_request_no_cache(self) -> None:
        d = decide("max-age=600", "no-store, no-cache", age="0")
        self.assertEqual(d.action, "bypass")

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        d = decide("max-age=60, stale-while-revalidate=30", age="75")
        self.assertEqual(d.action, "serve_stale")
        self.assertEqual(d.current_age, 75)

    def test_stale_while_revalidate_window_boundary_is_inclusive(self) -> None:
        d = decide("max-age=60, stale-while-revalidate=30", age="90")
        self.assertEqual(d.action, "serve_stale")

    def test_stale_while_revalidate_expires_after_window(self) -> None:
        d = decide("max-age=60, stale-while-revalidate=30", age="91")
        self.assertEqual(d.action, "revalidate")

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        d = decide("max-age=60, stale-while-revalidate=30, must-revalidate",
                   age="75")
        self.assertEqual(d.action, "revalidate")

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        d = decide("max-age=60, stale-while-revalidate=-3", age="61")
        self.assertEqual(d.action, "revalidate")

    def test_response_no_cache_forces_revalidation_when_fresh(self) -> None:
        d = decide("no-cache, max-age=600", age="0")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "response no-cache")

    def test_request_no_cache_forces_revalidation_when_fresh(self) -> None:
        d = decide("max-age=600", "no-cache", age="0")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request no-cache")

    def test_request_max_age_exceeded_revalidates(self) -> None:
        d = decide("max-age=600", "max-age=5", age="10")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "request max-age exceeded")

    def test_request_max_age_satisfied_stores_fresh(self) -> None:
        d = decide("max-age=600", "max-age=20", age="10")
        self.assertEqual(d.action, "store_fresh")

    def test_malformed_request_max_age_revalidates(self) -> None:
        d = decide("max-age=600", "max-age=abc", age="0")
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.reason, "malformed request max-age")

    def test_malformed_age_header_revalidates(self) -> None:
        for bad in ("-1", "abc", "1.5", ""):
            d = decide("max-age=600", age=bad)
            self.assertEqual(d.action, "revalidate", bad)
            self.assertEqual(d.reason, "malformed Age", bad)

    def test_missing_age_header_is_not_malformed(self) -> None:
        d = decide("max-age=600")
        self.assertEqual(d.action, "store_fresh")

    def test_age_is_computed_from_date(self) -> None:
        d = decide("max-age=60", date=NOW - 61)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.current_age, 61)

    def test_no_directives_is_never_fresh(self) -> None:
        d = decide(None)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.freshness_lifetime, 0)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", None)
        first = decide(*args, age="75")
        for _ in range(3):
            self.assertEqual(decide(*args, age="75"), first)


if __name__ == "__main__":
    unittest.main()
