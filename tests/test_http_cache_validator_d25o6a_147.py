import unittest

from repo_ready.http_cache_validator_d25o6a_147 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseDirectives(unittest.TestCase):
    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-Maxage=20, No-Cache, NO-STORE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)

    def test_max_age_is_parsed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=60").max_age, 60)

    def test_s_maxage_is_parsed(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=60").s_maxage, 60)

    def test_no_cache_is_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-cache").no_cache)

    def test_no_store_is_parsed(self) -> None:
        self.assertTrue(parse_cache_control("no-store").no_store)

    def test_stale_while_revalidate_is_parsed(self) -> None:
        cc = parse_cache_control("max-age=5, stale-while-revalidate=30")
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_immutable_is_parsed(self) -> None:
        self.assertTrue(parse_cache_control("max-age=5, immutable").immutable)

    def test_private_is_parsed(self) -> None:
        cc = parse_cache_control("private")
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)

    def test_public_is_parsed(self) -> None:
        cc = parse_cache_control("PUBLIC")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_quoted_private_field_list_is_a_private_flag(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age=5')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_delta_value_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, frozenset())

    def test_none_and_empty_header_give_empty_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), parse_cache_control(""))
        self.assertIsNone(parse_cache_control(None).max_age)

    def test_values_above_2_31_are_clamped(self) -> None:
        cc = parse_cache_control(f"max-age={2**31 + 1}")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds(str(2**40)), MAX_DELTA_SECONDS)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_cache_uses_max_age_and_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_shared_cache_falls_back_to_max_age_without_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=100", shared=True), 100)

    def test_no_lifetime_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_response_is_stored_fresh(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60", shared=False, age=10), STORE_FRESH
        )

    def test_response_at_lifetime_boundary_is_not_fresh(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60", shared=False, age=60), REVALIDATE
        )

    def test_stale_response_requires_revalidation(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60", shared=False, age=600), REVALIDATE
        )

    def test_request_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide("no-cache", "max-age=60", shared=False, age=1), REVALIDATE
        )

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60, no-cache", shared=False, age=1), REVALIDATE
        )

    def test_decision_is_deterministic(self) -> None:
        results = {
            decide(None, "max-age=60", shared=True, age=30) for _ in range(5)
        }
        self.assertEqual(results, {STORE_FRESH})

    def test_current_age_adds_age_header_and_resident_time(self) -> None:
        self.assertEqual(current_age("15", response_time=100, now=110), 25)

    def test_current_age_missing_header_counts_resident_time(self) -> None:
        self.assertEqual(current_age(None, response_time=100, now=107), 7)

    def test_current_age_is_never_negative_resident(self) -> None:
        self.assertEqual(current_age(None, response_time=100, now=90), 0)

    def test_shared_cache_bypasses_private_response(self) -> None:
        self.assertEqual(
            decide(None, "private, max-age=60", shared=True, age=1), BYPASS
        )

    def test_private_cache_stores_private_response(self) -> None:
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=1), STORE_FRESH
        )


class TestSMaxageOverride(unittest.TestCase):
    def test_shared_cache_s_maxage_expires_before_max_age(self) -> None:
        resp = "max-age=600, s-maxage=30"
        self.assertEqual(decide(None, resp, shared=True, age=60), REVALIDATE)

    def test_private_cache_ignores_s_maxage(self) -> None:
        resp = "max-age=600, s-maxage=30"
        self.assertEqual(decide(None, resp, shared=False, age=60), STORE_FRESH)

    def test_shared_cache_s_maxage_zero_is_stale_immediately(self) -> None:
        self.assertEqual(
            decide(None, "max-age=600, s-maxage=0", shared=True, age=0), REVALIDATE
        )

    def test_shared_cache_s_maxage_longer_than_max_age_is_used(self) -> None:
        resp = "max-age=10, s-maxage=600"
        self.assertEqual(decide(None, resp, shared=True, age=100), STORE_FRESH)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_with_max_age(self) -> None:
        self.assertEqual(
            decide(None, "no-store, max-age=3600", shared=False, age=0), BYPASS
        )

    def test_response_no_store_bypasses_in_shared_cache(self) -> None:
        self.assertEqual(
            decide(None, "no-store, s-maxage=3600", shared=True, age=0), BYPASS
        )

    def test_request_no_store_bypasses_fresh_response(self) -> None:
        self.assertEqual(
            decide("no-store", "max-age=3600", shared=False, age=0), BYPASS
        )

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        resp = "no-store, max-age=1, stale-while-revalidate=60"
        self.assertEqual(decide(None, resp, shared=False, age=5), BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        self.assertEqual(
            decide(None, "no-store, no-cache", shared=False, age=0), BYPASS
        )


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_inside_window_is_served_stale(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, resp, shared=False, age=70), SERVE_STALE)

    def test_stale_at_window_end_requires_revalidation(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, resp, shared=False, age=90), REVALIDATE)

    def test_fresh_response_is_not_served_stale(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, resp, shared=False, age=10), STORE_FRESH)

    def test_must_revalidate_disables_stale_while_revalidate(self) -> None:
        resp = "max-age=60, must-revalidate, stale-while-revalidate=30"
        self.assertEqual(decide(None, resp, shared=False, age=70), REVALIDATE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", resp, shared=False, age=70), REVALIDATE)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        resp = "max-age=60, stale-while-revalidate=-5"
        self.assertEqual(decide(None, resp, shared=False, age=70), REVALIDATE)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_negative_max_age_response_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=-1", shared=False, age=0), REVALIDATE)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for raw in ("1.5", "+5", "1e3", "abc", "0x10", " ", '""', "5s"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIn("max-age", cc.malformed)
                self.assertIsNone(cc.max_age)

    def test_missing_max_age_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_empty_max_age_value_is_malformed(self) -> None:
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)

    def test_malformed_s_maxage_in_shared_cache_does_not_fall_back_to_max_age(
        self,
    ) -> None:
        resp = "max-age=600, s-maxage=-1"
        self.assertEqual(freshness_lifetime(resp, shared=True), 0)
        self.assertEqual(decide(None, resp, shared=True, age=0), REVALIDATE)

    def test_malformed_quoted_s_maxage_in_shared_cache_is_stale(self) -> None:
        resp = 'max-age=600, s-maxage="ten"'
        self.assertEqual(decide(None, resp, shared=True, age=0), REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self) -> None:
        resp = "max-age=600, s-maxage=-1"
        self.assertEqual(freshness_lifetime(resp, shared=False), 600)
        self.assertEqual(decide(None, resp, shared=False, age=0), STORE_FRESH)

    def test_malformed_s_maxage_with_stale_while_revalidate_can_serve_stale(
        self,
    ) -> None:
        resp = "max-age=600, s-maxage=x, stale-while-revalidate=30"
        self.assertEqual(decide(None, resp, shared=True, age=10), SERVE_STALE)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_identical_duplicate_max_age_is_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_age_header_is_not_trusted(self) -> None:
        self.assertEqual(
            current_age("-3", response_time=0, now=0), MAX_DELTA_SECONDS
        )
        self.assertEqual(
            decide(None, "max-age=60", shared=False,
                   age=current_age("junk", 0, 0)),
            REVALIDATE,
        )

    def test_non_string_header_does_not_crash(self) -> None:
        cc = parse_cache_control(12345)  # type: ignore[arg-type]
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, frozenset())

    def test_parse_never_raises_on_odd_input(self) -> None:
        for raw in (",,,", "=", "max-age=", '"', 'private="unterminated', "\x00"):
            with self.subTest(raw=raw):
                parse_cache_control(raw)

    def test_negative_age_argument_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(None, "max-age=60", shared=False, age=-1)


if __name__ == "__main__":
    unittest.main()
