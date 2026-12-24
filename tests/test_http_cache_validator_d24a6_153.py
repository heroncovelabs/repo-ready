import unittest

from repo_ready.http_cache_validator_d24a6_153 import (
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

NO_REQUEST = CacheControl()


def action(response: str, *, age: int, shared: bool, request: str = "") -> str:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        shared=shared,
        age=age,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_absent_and_empty_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_case_insensitive(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="90", no-cache="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_unknown_extensions_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_overflowing_delta_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age",
            "max-age=",
            "max-age=١٢",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_conflicting_duplicates_are_invalid(self) -> None:
        cc = parse_cache_control("s-maxage=10, s-maxage=20")
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.invalid, ("s-maxage",))
        same = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(same.max_age, 10)
        self.assertEqual(same.invalid, ())

    def test_invalid_max_age_forces_revalidation(self) -> None:
        self.assertEqual(action("max-age=-5", age=0, shared=False), REVALIDATE)
        self.assertEqual(
            freshness_lifetime(parse_cache_control("max-age=x"), shared=False), 0
        )

    def test_invalid_s_maxage_only_affects_shared_caches(self) -> None:
        header = "max-age=60, s-maxage=oops"
        self.assertEqual(action(header, age=10, shared=True), REVALIDATE)
        self.assertEqual(action(header, age=10, shared=False), STORE_FRESH)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            action("max-age=10, stale-while-revalidate=-3", age=11, shared=False),
            REVALIDATE,
        )

    def test_malformed_age_header(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        for value in ("-1", "3.0", "", None, "ten"):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date_value=100, expires_value=160),
            60,
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date_value=100, expires_value=50),
            0,
        )
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(
            freshness_lifetime(
                CacheControl(max_age=5), shared=False, date_value=0, expires_value=99
            ),
            5,
        )


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        self.assertEqual(
            current_age(
                request_time=100,
                response_time=102,
                now=150,
                date_value=95,
                age_value=10,
            ),
            # corrected_initial_age = max(7, 10 + 2) = 12; resident = 48
            60,
        )

    def test_clock_skew_never_goes_negative(self) -> None:
        self.assertEqual(
            current_age(request_time=10, response_time=10, now=10, date_value=50),
            0,
        )


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        self.assertEqual(action("max-age=60", age=59, shared=False), STORE_FRESH)
        self.assertEqual(action("max-age=60", age=60, shared=False), REVALIDATE)

    def test_s_maxage_override_in_decisions(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(action(header, age=50, shared=True), STORE_FRESH)
        self.assertEqual(action(header, age=50, shared=False), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, immutable, stale-while-revalidate=60"
        self.assertEqual(action(header, age=0, shared=False), BYPASS)
        self.assertEqual(action(header, age=0, shared=True), BYPASS)
        self.assertEqual(
            action("max-age=600", age=0, shared=False, request="no-store"), BYPASS
        )
        self.assertEqual(action("no-store, no-cache", age=0, shared=False), BYPASS)

    def test_private_only_bypasses_shared_caches(self) -> None:
        self.assertEqual(action("private, max-age=60", age=1, shared=True), BYPASS)
        self.assertEqual(
            action("private, max-age=60", age=1, shared=False), STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(action("no-cache, max-age=60", age=0, shared=False), REVALIDATE)
        self.assertEqual(
            action("max-age=60", age=0, shared=False, request="no-cache"), REVALIDATE
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(header, age=30, shared=False), STORE_FRESH)
        self.assertEqual(action(header, age=60, shared=False), SERVE_STALE)
        self.assertEqual(action(header, age=89, shared=False), SERVE_STALE)
        self.assertEqual(action(header, age=90, shared=False), REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        swr = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            action(swr + ", must-revalidate", age=70, shared=False), REVALIDATE
        )
        self.assertEqual(
            action(swr + ", proxy-revalidate", age=70, shared=True), REVALIDATE
        )
        self.assertEqual(
            action(swr + ", proxy-revalidate", age=70, shared=False), SERVE_STALE
        )
        self.assertEqual(
            action(swr + ", s-maxage=60", age=70, shared=True), REVALIDATE
        )

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(
            action("max-age=600", age=100, shared=False, request="max-age=0"),
            REVALIDATE,
        )
        self.assertEqual(
            action(
                "max-age=600, immutable", age=100, shared=False, request="max-age=0"
            ),
            STORE_FRESH,
        )

    def test_decision_reports_lifetime_and_age(self) -> None:
        decision = decide(
            NO_REQUEST, parse_cache_control("s-maxage=30"), shared=True, age=5
        )
        self.assertEqual(decision.freshness_lifetime, 30)
        self.assertEqual(decision.current_age, 5)
        self.assertEqual(decision.reason, "fresh")


if __name__ == "__main__":
    unittest.main()
