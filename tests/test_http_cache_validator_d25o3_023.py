import unittest

from repo_ready.http_cache_validator_d25o3_023 import (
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
)


class TestParseCacheControl(unittest.TestCase):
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

    def test_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-ext=1, foo"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_rejects_missing_value(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, ("max-age", "s-maxage"))

    def test_garbage_does_not_crash(self) -> None:
        for header in ['"', "=,=", 'max-age="', "\x00;;", "max-age=1e3"]:
            parse_cache_control(header)

    def test_invalid_max_age_is_treated_as_stale(self) -> None:
        decision = decide(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_invalid_s_maxage_is_stale_only_for_shared(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_invalid_age_header_is_ignored(self) -> None:
        age = current_age(
            age_header="-5",
            date_value=100,
            request_time=100,
            response_time=100,
            now=110,
        )
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_no_explicit_freshness(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, header, age=50, shared=False).action, REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_uses_corrected_age_and_resident_time(self) -> None:
        age = current_age(
            age_header="30",
            date_value=1000,
            request_time=995,
            response_time=1000,
            now=1020,
        )
        # corrected_age_value = 30 + 5; resident_time = 20
        self.assertEqual(age, 55)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(
            age_header=None,
            date_value=900,
            request_time=1000,
            response_time=1000,
            now=1000,
        )
        self.assertEqual(age, 100)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", age=10, shared=True)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(None, header, age=0, shared=False).action, BYPASS)
        self.assertEqual(
            decide("no-store", "max-age=600", age=0, shared=True).action, BYPASS
        )
        self.assertEqual(
            decide(None, "No-Cache, NO-STORE", age=0, shared=False).action, BYPASS
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        header = "private, max-age=60"
        self.assertEqual(decide(None, header, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(None, header, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        decision = decide(None, "no-cache, max-age=600", age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(
            decide("no-cache", "max-age=600", age=0, shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=5", "max-age=600", age=10, shared=False).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=50", "max-age=600", age=10, shared=False).action,
            STORE_FRESH,
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        header = "max-age=600, immutable"
        fresh = decide("no-cache", header, age=10, shared=False)
        stale = decide("no-cache", header, age=700, shared=False)
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, age=59, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, header, age=60, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, header, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(None, header, age=90, shared=True).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        self.assertEqual(
            decide(
                None, "max-age=60, must-revalidate, stale-while-revalidate=30",
                age=70, shared=False,
            ).action,
            REVALIDATE,
        )
        # s-maxage implies proxy-revalidate for shared caches.
        header = "s-maxage=60, max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(None, header, age=70, shared=False).action, SERVE_STALE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=-30"
        self.assertEqual(decide(None, header, age=70, shared=False).action, REVALIDATE)

    def test_no_headers_revalidates(self) -> None:
        self.assertEqual(decide(None, None, age=0, shared=True).action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
