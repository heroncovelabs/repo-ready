import unittest

from repo_ready.http_cache_validator_d24e1_141 import (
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

NO_REQUEST = CacheControl()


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

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, Vary", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.public)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=1")
        self.assertEqual(cc, CacheControl(max_age=1))

    def test_huge_values_are_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_store)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="abc', "=,=,", 'max-age=" 10"', "max-age=1e3"):
            with self.subTest(header=header):
                self.assertIsNone(parse_cache_control(header).max_age)

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=-5")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-3", "2.5", "soon"):
            with self.subTest(header=header):
                age = current_age(
                    request_time=100, response_time=100, now=110, age_header=header
                )
                self.assertEqual(age, 10)

    def test_malformed_swr_does_not_serve_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=-1")
        decision = decide(NO_REQUEST, response, age=15, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(response, shared=True), 100)
        self.assertEqual(
            decide(NO_REQUEST, response, age=50, shared=True).action, STORE_FRESH
        )

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(response, shared=False), 10)
        self.assertEqual(
            decide(NO_REQUEST, response, age=50, shared=False).action, REVALIDATE
        )

    def test_no_lifetime_directives_means_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_uses_corrected_age(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=150, date=90, age_header="5"
        )
        # apparent_age = 12, corrected_age_value = 5 + 2 = 7, resident = 48.
        self.assertEqual(age, 60)

    def test_current_age_without_date_or_age(self) -> None:
        age = current_age(request_time=100, response_time=101, now=111)
        self.assertEqual(age, 11)


class DecideTest(unittest.TestCase):
    def test_response_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                decision = decide(NO_REQUEST, response, age=0, shared=shared)
                self.assertEqual(decision.action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        request = parse_cache_control("no-store")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(
            decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH
        )

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(
            decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE
        )

    def test_request_no_cache_and_max_age_force_revalidation(self) -> None:
        response = parse_cache_control("max-age=60")
        for header in ("no-cache", "max-age=5"):
            with self.subTest(header=header):
                request = parse_cache_control(header)
                decision = decide(request, response, age=10, shared=False)
                self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=60, immutable")
        self.assertEqual(
            decide(request, response, age=10, shared=False).action, STORE_FRESH
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        cases = {59: STORE_FRESH, 60: SERVE_STALE, 90: SERVE_STALE, 91: REVALIDATE}
        for age, action in cases.items():
            with self.subTest(age=age):
                decision = decide(NO_REQUEST, response, age=age, shared=True)
                self.assertEqual(decision.action, action)

    def test_decision_reports_lifetime_and_age(self) -> None:
        response = parse_cache_control("s-maxage=30, max-age=10")
        decision = decide(NO_REQUEST, response, age=20, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 30)
        self.assertEqual(decision.current_age, 20)
        self.assertEqual(decision.reason, "response is fresh")


if __name__ == "__main__":
    unittest.main()
