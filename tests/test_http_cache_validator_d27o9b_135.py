import unittest

from repo_ready.http_cache_validator_d27o9b_135 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_missing_or_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, frozenset())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(
            parse_cache_control("x-custom=1, community=UCI"), CacheControl()
        )

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=10").max_age, 5)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, frozenset({"max-age", "s-maxage"}))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide("max-age=ten", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        self.assertEqual(parse_delta_seconds("9" * 20), MAX_DELTA_SECONDS)
        for bad in ("-3", "+3", "1e3", "", " ", "٣", -1, 2.0, True, None):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(
            freshness_lifetime(CacheControl(), shared=False, expires_delta=90), 90
        )
        self.assertEqual(
            freshness_lifetime(CacheControl(), shared=False, expires_delta=-9), 0
        )
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            now=1100,
            date_value=995,
            age_value="10",
        )
        # corrected_initial_age = max(7, 10 + 2) = 12; resident_time = 98.
        self.assertEqual(age, 110)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1005, age_value="-4"
        )
        self.assertEqual(age, 5)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, s-maxage=600, immutable, no-store, no-cache"
        self.assertEqual(decide(header, age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide("max-age=600", "no-store", age=0, shared=False).action, BYPASS
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(
            decide("private, max-age=60", age=0, shared=True).action, BYPASS
        )
        self.assertEqual(
            decide("private, max-age=60", age=0, shared=False).action,
            STORE_FRESH,
        )

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(
            decide("no-cache, max-age=60", age=0, shared=False).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, REVALIDATE)
        self.assertEqual(
            decide(header, "no-cache", age=70, shared=False).action, REVALIDATE
        )

    def test_request_directives_force_revalidation(self) -> None:
        self.assertEqual(
            decide("max-age=60", "no-cache", age=5, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60", "max-age=0", age=5, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60", "max-age=10", age=5, shared=False).action,
            STORE_FRESH,
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(
            decide(header, "no-cache", age=5, shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide(header, "max-age=0", age=70, shared=False).action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        first = decide("s-maxage=30, stale-while-revalidate=5", age=32, shared=True)
        second = decide("s-maxage=30, stale-while-revalidate=5", age=32, shared=True)
        self.assertEqual(first, second)
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
