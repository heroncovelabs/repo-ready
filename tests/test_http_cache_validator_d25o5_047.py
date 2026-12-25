import unittest

from repo_ready.http_cache_validator_d25o5_047 import (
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

NO_DIRECTIVES = CacheControl()


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(""), NO_DIRECTIVES)
        self.assertEqual(parse_cache_control(" , ,"), NO_DIRECTIVES)

    def test_quoted_values_and_unknown_directives(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Vary", max-age="30", x-ext=1')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, frozenset())

    def test_malformed_age_directives_are_rejected(self) -> None:
        for header in (
            "max-age=-5",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=0x10",
            "max-age=10, max-age=20",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, frozenset({"max-age"}))

    def test_malformed_directive_does_not_affect_others(self) -> None:
        cc = parse_cache_control("s-maxage=-1, max-age=60, stale-while-revalidate=x, no-cache")
        self.assertEqual(cc.max_age, 60)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, frozenset({"s-maxage", "stale-while-revalidate"}))

    def test_repeated_identical_value_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, MAX-AGE=5").max_age, 5)

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', "=", "==,,=", 'max-age="10', "max-age = 1 2", "\x00\xff"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)


class TestParseDeltaSeconds(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)
        self.assertEqual(parse_delta_seconds("9" * 30), MAX_DELTA_SECONDS)
        for bad in (None, "", "-1", "+1", "1e3", "3.0", "١٢"):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(
            freshness_lifetime(NO_DIRECTIVES, shared=False, date=1000, expires=1300), 300
        )
        self.assertEqual(
            freshness_lifetime(NO_DIRECTIVES, shared=False, date=1000, expires=900), 0
        )
        self.assertEqual(freshness_lifetime(NO_DIRECTIVES, shared=False), 0)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=500), 10)

    def test_malformed_governing_directive_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=500), 0)
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=102)
        self.assertEqual(age, 50)

    def test_age_header_and_apparent_age(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=110, date=100, age_header="30"
        )
        self.assertEqual(age, 40)
        age = current_age(request_time=100, response_time=100, now=110, date=50)
        self.assertEqual(age, 60)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5"):
            with self.subTest(header=header):
                age = current_age(
                    request_time=0, response_time=0, now=10, age_header=header
                )
                self.assertEqual(age, 10)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=90, now=80, date=200)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def decide(self, response: str, *, age: int, shared: bool = False, request: str = ""):
        return decide(
            parse_cache_control(request),
            parse_cache_control(response),
            age=age,
            shared=shared,
        )

    def test_fresh_response(self) -> None:
        decision = self.decide("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=60).action, REVALIDATE)

    def test_s_maxage_override(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide(response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(self.decide(response, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cases = [
            ("no-store, max-age=600, immutable, public", ""),
            ("max-age=600, stale-while-revalidate=600", "no-store"),
            ("NO-STORE, no-cache", "max-age=1000"),
        ]
        for response, request in cases:
            for shared in (True, False):
                with self.subTest(response=response, request=request, shared=shared):
                    decision = self.decide(response, age=1, shared=shared, request=request)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_response(self) -> None:
        response = "private, max-age=60"
        self.assertEqual(self.decide(response, age=1, shared=True).action, BYPASS)
        self.assertEqual(self.decide(response, age=1, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("no-cache, max-age=60", age=1).action, REVALIDATE)
        self.assertEqual(
            self.decide("max-age=60", age=1, request="no-cache").action, REVALIDATE
        )

    def test_immutable_skips_request_no_cache_while_fresh(self) -> None:
        response = "max-age=60, immutable"
        self.assertEqual(self.decide(response, age=1, request="no-cache").action, STORE_FRESH)
        self.assertEqual(self.decide(response, age=61, request="no-cache").action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=20, request="max-age=10").action, REVALIDATE)
        self.assertEqual(self.decide("max-age=60", age=5, request="max-age=10").action, STORE_FRESH)
        self.assertEqual(self.decide("max-age=60", age=5, request="max-age=-1").action, STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.decide(response, age=59).action, STORE_FRESH)
        self.assertEqual(self.decide(response, age=60).action, SERVE_STALE)
        self.assertEqual(self.decide(response, age=90).action, SERVE_STALE)
        self.assertEqual(self.decide(response, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_with_s_maxage(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(self.decide(response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(self.decide(response, age=110, shared=False).action, REVALIDATE)

    def test_malformed_headers_fail_safe(self) -> None:
        self.assertEqual(self.decide("max-age=-60", age=0).action, REVALIDATE)
        self.assertEqual(self.decide("max-age=6.5", age=0).action, REVALIDATE)
        self.assertEqual(
            self.decide("max-age=60, stale-while-revalidate=-5", age=70).action, REVALIDATE
        )
        decision = self.decide("s-maxage=abc, max-age=60", age=1, shared=True)
        self.assertEqual(decision.action, REVALIDATE)

    def test_expires_based_freshness(self) -> None:
        decision = decide(NO_DIRECTIVES, NO_DIRECTIVES, age=10, shared=True, date=0, expires=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 30)

    def test_decisions_are_deterministic(self) -> None:
        first = self.decide("max-age=60, stale-while-revalidate=30", age=75)
        second = self.decide("max-age=60, stale-while-revalidate=30", age=75)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
