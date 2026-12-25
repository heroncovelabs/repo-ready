import unittest

from repo_ready.http_cache_validator_d24e1_365 import (
    BYPASS,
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

NO_REQUEST = CacheControl()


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
                private=True,
                public=True,
                immutable=True,
            ),
        )

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())


class TestMalformedHeaders(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_rejects_missing_or_empty_argument(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=+5").invalid, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=١").invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', "=,=", 'max-age="5', "\\", "max-age==5", "no-store=="):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        response = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=-1")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)

    def test_invalid_age_header_is_ignored(self) -> None:
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("ten"))
        self.assertEqual(parse_age("7, 9"), 7)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(NO_REQUEST, response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=120, shared=False).action, REVALIDATE)

    def test_s_maxage_zero_overrides_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=0")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_uses_resident_time_and_response_delay(self) -> None:
        age = current_age(date_value=100, request_time=98, response_time=100, now=130)
        self.assertEqual(age, 32)

    def test_age_header_and_apparent_age(self) -> None:
        age = current_age(
            date_value=90, request_time=100, response_time=100, now=105, age_value=20
        )
        self.assertEqual(age, 25)
        age = current_age(
            date_value=50, request_time=100, response_time=100, now=105, age_value=20
        )
        self.assertEqual(age, 55)

    def test_clock_skew_never_goes_negative(self) -> None:
        age = current_age(date_value=200, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, public, immutable, no-cache, stale-while-revalidate=60"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(NO_REQUEST, response, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        request = parse_cache_control("no-store, no-cache")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(request, response, age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=600, immutable")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_and_max_age_revalidate(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=0")
        self.assertEqual(decide(no_cache, response, age=5, shared=False).action, REVALIDATE)
        self.assertEqual(decide(max_age, response, age=5, shared=False).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(decide(request, response, age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, response, age=700, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=75, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, no-cache")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, age=75, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
