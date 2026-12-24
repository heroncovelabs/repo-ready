import unittest

from repo_ready.http_cache_validator_d24a6_253 import (
    BYPASS,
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
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar")
        self.assertEqual(cc, CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_or_empty_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ['"', "=,=", 'max-age="', "max-age=١٢", "\x00;;"]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        self.assertEqual(decide(cc, 0, shared=False).action, REVALIDATE)

    def test_invalid_s_maxage_makes_response_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=-5, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_request_max_age_forces_revalidation(self) -> None:
        decision = decide(
            parse_cache_control("max-age=60"),
            1,
            shared=False,
            request=parse_cache_control("max-age=-1"),
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for value in [None, "", "-1", "+1", "1.0", "1e3", "abc"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(cc, 300, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, 300, shared=False).action, REVALIDATE)

    def test_falls_back_to_expires_minus_date(self) -> None:
        self.assertEqual(
            freshness_lifetime(CacheControl(), shared=False, date=100, expires=400), 300
        )
        self.assertEqual(
            freshness_lifetime(CacheControl(), shared=False, date=400, expires=100), 0
        )

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1030, date=995, age_value=10
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident = 28.
        self.assertEqual(age, 40)

    def test_date_defaults_to_response_time(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=5), 5)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        self.assertEqual(
            current_age(request_time=10, response_time=10, now=10, date=50), 0
        )


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), 10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response(self) -> None:
        self.assertEqual(
            decide(parse_cache_control("max-age=60"), 60, shared=False).action,
            REVALIDATE,
        )

    def test_response_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "public, max-age=600, s-maxage=600, immutable, "
            "stale-while-revalidate=60, no-store"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, 0, shared=shared).action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600, immutable"),
            0,
            shared=False,
            request=parse_cache_control("No-Store"),
        )
        self.assertEqual(decision.action, BYPASS)

    def test_no_store_beats_no_cache(self) -> None:
        cc = parse_cache_control("no-cache, no-store")
        self.assertEqual(decide(cc, 0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, 0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, 0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, 0, shared=False).action, REVALIDATE)

    def test_request_no_cache_requires_revalidation(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600, immutable"),
            0,
            shared=False,
            request=parse_cache_control("no-cache"),
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        too_old = decide(response, 31, shared=False, request=request)
        acceptable = decide(response, 30, shared=False, request=request)
        self.assertEqual(too_old.action, REVALIDATE)
        self.assertEqual(acceptable.action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_max_age(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600, immutable"),
            100,
            shared=False,
            request=parse_cache_control("max-age=0"),
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, 60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, 89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, 90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        cc = parse_cache_control("no-cache, max-age=0, stale-while-revalidate=300")
        self.assertEqual(decide(cc, 10, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, 70, shared=True), decide(cc, 70, shared=True))


if __name__ == "__main__":
    unittest.main()
