import unittest

from repo_ready.http_cache_validator_d27o10c_109 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


def fresh_age(response: CacheControl, *, shared: bool, request: CacheControl | None = None) -> CacheAction:
    return decide(request or CacheControl(), response, shared=shared, age=0).action


class TestParseDirectives(unittest.TestCase):
    def test_max_age_parsed(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.malformed, frozenset())

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=60, S-MAXAGE=30, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=31536000, IMMUTABLE").immutable)

    def test_private_and_public_parsed(self) -> None:
        self.assertTrue(parse_cache_control("PRIVATE").private)
        self.assertFalse(parse_cache_control("PRIVATE").public)
        self.assertTrue(parse_cache_control("public").public)

    def test_private_field_names_parsed(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Authorization"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, frozenset({"set-cookie", "authorization"}))

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_multiple_header_values_combined(self) -> None:
        cc = parse_cache_control(["max-age=5", "no-store"])
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_store)

    def test_none_is_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())

    def test_unknown_directive_recorded_and_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertIn("x-custom", cc.unknown)

    def test_value_above_2_31_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for raw in ("1.5", "1e3", "+5", "0x10", "ten", " 5 x"):
            with self.subTest(raw=raw):
                self.assertIn("max-age", parse_cache_control(f"max-age={raw}").malformed)

    def test_missing_value_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age").malformed)
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_non_ascii_digits_are_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=\u0661\u0662").malformed)

    def test_malformed_s_maxage_recorded(self) -> None:
        cc = parse_cache_control("s-maxage=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIn("s-maxage", cc.malformed)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_fine(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertNotIn("max-age", cc.malformed)

    def test_malformed_never_raises(self) -> None:
        for raw in ("", ",,,", "=", "max-age=\"", '"', "private=\"", "\x00\xff"):
            with self.subTest(raw=raw):
                parse_cache_control(raw)

    def test_malformed_age_header_counts_as_maximally_old(self) -> None:
        age = current_age(request_time=0, response_time=0, now=1, age_header="-3")
        self.assertEqual(age, MAX_DELTA_SECONDS + 1)

    def test_malformed_age_header_makes_response_stale(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_header="abc")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), response, shared=False, age=age).action, CacheAction.REVALIDATE)


class TestFreshnessAndAge(unittest.TestCase):
    def test_private_uses_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=60"), shared=False), 60)

    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_zero_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_does_not_fall_back_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_s_maxage_stale_in_shared_cache_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        decision = decide(CacheControl(), cc, shared=True, age=1)
        self.assertEqual(decision.action, CacheAction.REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=-2"), shared=False), 0)

    def test_no_directives_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_without_age_header_and_date(self) -> None:
        self.assertEqual(current_age(request_time=10, response_time=10, now=15), 5)

    def test_current_age_uses_age_header(self) -> None:
        age = current_age(request_time=0, response_time=0, now=5, age_header="20")
        self.assertEqual(age, 25)

    def test_current_age_uses_apparent_age_from_date(self) -> None:
        # Dated 100s before arrival, Age 0 and 1s delay: apparent age (100) dominates.
        age = current_age(request_time=99, response_time=100, now=100, date=0, age_header="0")
        self.assertEqual(age, 100)

    def test_current_age_adds_response_delay_to_age_header(self) -> None:
        # Age 10 plus 100s delay (110) exceeds apparent age (100).
        age = current_age(request_time=0, response_time=100, now=100, date=0, age_header="10")
        self.assertEqual(age, 110)

    def test_current_age_clamps_age_header_above_limit(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_header="99999999999999")
        self.assertEqual(age, MAX_DELTA_SECONDS)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=10).action, CacheAction.STORE_FRESH)

    def test_stale_response_revalidates(self) -> None:
        resp = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=60).action, CacheAction.REVALIDATE)

    def test_s_maxage_override_drives_shared_decision(self) -> None:
        resp = parse_cache_control("max-age=5, s-maxage=600")
        self.assertEqual(decide(CacheControl(), resp, shared=True, age=100).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=100).action, CacheAction.REVALIDATE)

    def test_no_store_on_response_bypasses_even_when_fresh(self) -> None:
        resp = parse_cache_control("max-age=600, no-store")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=0).action, CacheAction.BYPASS)

    def test_no_store_on_request_bypasses_even_when_fresh(self) -> None:
        resp = parse_cache_control("max-age=600")
        req = parse_cache_control("no-store")
        self.assertEqual(decide(req, resp, shared=False, age=0).action, CacheAction.BYPASS)

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        resp = parse_cache_control("max-age=1, stale-while-revalidate=600, no-store")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=5).action, CacheAction.BYPASS)

    def test_private_response_bypasses_shared_cache(self) -> None:
        resp = parse_cache_control("max-age=600, private")
        self.assertEqual(decide(CacheControl(), resp, shared=True, age=0).action, CacheAction.BYPASS)
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=0).action, CacheAction.STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        resp = parse_cache_control("max-age=600, no-cache")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_request_no_cache_forces_revalidation(self) -> None:
        resp = parse_cache_control("max-age=600")
        req = parse_cache_control("no-cache")
        self.assertEqual(decide(req, resp, shared=False, age=0).action, CacheAction.REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        resp = parse_cache_control("max-age=600")
        req = parse_cache_control("max-age=5")
        self.assertEqual(decide(req, resp, shared=False, age=10).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        decision = decide(CacheControl(), resp, shared=False, age=35)
        self.assertEqual(decision.action, CacheAction.SERVE_STALE)
        self.assertEqual(decision.freshness_lifetime, 10)

    def test_stale_while_revalidate_window_expires(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=40).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_blocked_by_no_cache(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30, no-cache")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=12).action, CacheAction.REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=12).action, CacheAction.REVALIDATE)

    def test_malformed_stale_while_revalidate_is_no_window(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=x")
        self.assertEqual(decide(CacheControl(), resp, shared=False, age=12).action, CacheAction.REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        resp = parse_cache_control("max-age=10, stale-while-revalidate=30")
        first = decide(CacheControl(), resp, shared=True, age=12)
        second = decide(CacheControl(), resp, shared=True, age=12)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
