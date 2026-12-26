import unittest

from repo_ready.http_cache_validator_d26o7c_059 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

T0 = 1_000_000.0


def _decide(response_header, *, shared=False, elapsed=0, **kwargs):
    return decide(
        response_header,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + elapsed,
        **kwargs,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, Vary", private')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=99, x-custom=1")
        self.assertEqual(cc.max_age, 10)

    def test_large_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_fractional_and_non_numeric_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=soon"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 600), 0
        )
        decision = _decide("max-age=abc")
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        decision = _decide("max-age=10, stale-while-revalidate=-3", elapsed=11)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_age_header_is_ignored(self) -> None:
        self.assertEqual(parse_age("-7"), 0)
        self.assertEqual(parse_age("2.5"), 0)
        self.assertEqual(parse_age(None), 0)
        self.assertEqual(parse_age("40, 50"), 40)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_s_maxage_only_affects_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_no_information(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 120), 120
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=True, date=T0, expires=T0 - 5), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_combines_age_header_delay_and_resident_time(self) -> None:
        age = current_age(
            request_time=T0,
            response_time=T0 + 2,
            now=T0 + 12,
            date=T0 + 1,
            age_header="30",
        )
        self.assertEqual(age, 30 + 2 + 10)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(
            request_time=T0, response_time=T0, now=T0 + 5, date=T0 - 20
        )
        self.assertEqual(age, 25)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = _decide("max-age=60", elapsed=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(_decide(header, shared=True, elapsed=50).action, STORE_FRESH)
        self.assertEqual(_decide(header, shared=False, elapsed=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, stale-while-revalidate=600, immutable, no-store"
        self.assertEqual(_decide(header).action, BYPASS)
        self.assertEqual(_decide(header, shared=True).action, BYPASS)
        self.assertEqual(_decide("max-age=600, NO-CACHE, No-Store").action, BYPASS)
        self.assertEqual(
            _decide("max-age=600", request_header="no-store").action, BYPASS
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(_decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(_decide("private, max-age=60").action, STORE_FRESH)

    def test_response_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(_decide("no-cache, max-age=600").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(_decide(header, elapsed=25).action, SERVE_STALE)
        self.assertEqual(_decide(header, elapsed=40).action, SERVE_STALE)
        self.assertEqual(_decide(header, elapsed=41).action, REVALIDATE)

    def test_stale_while_revalidate_disabled_by_s_maxage_in_shared_cache(self) -> None:
        header = "s-maxage=10, stale-while-revalidate=30"
        self.assertEqual(_decide(header, shared=True, elapsed=20).action, REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        self.assertEqual(
            _decide("max-age=60", request_header="no-cache").action, REVALIDATE
        )
        self.assertEqual(
            _decide("max-age=60, immutable", request_header="no-cache").action,
            STORE_FRESH,
        )
        self.assertEqual(
            _decide(
                "max-age=10, immutable, stale-while-revalidate=60",
                request_header="no-cache",
                elapsed=20,
            ).action,
            REVALIDATE,
        )

    def test_request_max_age_limits_reuse(self) -> None:
        decision = _decide("max-age=600", request_header="max-age=5", elapsed=10)
        self.assertEqual(decision.action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        header = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(_decide(header, elapsed=20), _decide(header, elapsed=20))


if __name__ == "__main__":
    unittest.main()
