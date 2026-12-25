import unittest

from repo_ready.http_cache_validator_d25o2_086 import (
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
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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

    def test_empty_and_none_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_accepts_quoted_values_and_quoted_commas(self) -> None:
        cc = parse_cache_control('max-age="60", no-cache="Set-Cookie, Vary", public')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_ignores_unknown_directives(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, must-understand"), CacheControl())

    def test_clamps_large_values(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)

    def test_rejects_non_string_header(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_age_directives_are_recorded_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.public)

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age, max-age=").invalid, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        for value in ("-1", "1e3", " ", "", "+5", "١٢", None, True, -3, 2.0):
            self.assertIsNone(parse_delta_seconds(value), value)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds(7), 7)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=-1", current_age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_makes_shared_cache_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=x", shared=True), 0)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=x", shared=False), 60)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=-30", current_age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=60", request="max-age=oops", current_age=5, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(current_age(now=110, request_time=100, response_time=100, age="-7"), 10)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=300", shared=False), 60)
        self.assertEqual(freshness_lifetime("s-maxage=300", shared=False), 0)

    def test_falls_back_to_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True, expires=1600, date=1000), 600)
        self.assertEqual(freshness_lifetime("public", shared=True, expires=900, date=1000), 0)

    def test_no_explicit_freshness_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_combines_age_header_delay_and_resident_time(self) -> None:
        age = current_age(now=1100, request_time=998, response_time=1000, date=1000, age="30")
        self.assertEqual(age, 30 + 2 + 100)

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        self.assertEqual(current_age(now=1000, request_time=1000, response_time=1000, date=900), 100)

    def test_rejects_response_before_request(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=10, request_time=5, response_time=4)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", current_age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide("max-age=60", current_age=60, shared=False).action, REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(header, current_age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, current_age=120, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for header in ("no-store, max-age=600, immutable", "max-age=600, stale-while-revalidate=60, NO-STORE, no-cache"):
            self.assertEqual(decide(header, current_age=0, shared=False).action, BYPASS)
        decision = decide("max-age=600", request="no-store, no-cache", current_age=0, shared=True)
        self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", current_age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", current_age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", current_age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, current_age=70, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, current_age=89, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(header, current_age=90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        header = "max-age=0, stale-while-revalidate=30, no-cache"
        self.assertEqual(decide(header, current_age=5, shared=False).action, REVALIDATE)

    def test_request_directives(self) -> None:
        self.assertEqual(decide("max-age=60", request="no-cache", current_age=1, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", request="max-age=5", current_age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", request="max-age=5", current_age=5, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        header = "max-age=600, immutable"
        decision = decide(header, request="no-cache, max-age=0", current_age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decide(header, current_age=600, shared=False).action, REVALIDATE)

    def test_accepts_parsed_cache_control(self) -> None:
        self.assertEqual(decide(CacheControl(max_age=5), current_age=1, shared=True).action, STORE_FRESH)

    def test_rejects_invalid_current_age(self) -> None:
        for bad in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                decide("max-age=60", current_age=bad, shared=False)  # type: ignore[arg-type]

    def test_is_deterministic(self) -> None:
        args = {"current_age": 70, "shared": True, "request": "max-age=100"}
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, **args), decide(header, **args))


if __name__ == "__main__":
    unittest.main()
