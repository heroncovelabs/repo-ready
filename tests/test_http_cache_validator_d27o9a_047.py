import unittest
from dataclasses import FrozenInstanceError

from repo_ready.http_cache_validator_d27o9a_047 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide(response, age, request=None, shared=False):
    return decide_cache_action(
        parse_cache_control(response),
        current_age=age,
        request=parse_cache_control(request) if request is not None else None,
        shared=shared,
    )


class TestParse(unittest.TestCase):
    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "no-cache, no-store, immutable, private, must-revalidate, proxy-revalidate"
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
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_case_insensitive_and_whitespace(self) -> None:
        cc = parse_cache_control("  MAX-AGE=10 ,No-Store,S-MaxAge = 5,PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Foo", max-age="30"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_multiple_header_lines_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, no-cache"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_cache)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, x-ext"), CacheControl())

    def test_non_string_lines_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control([1, 2])

    def test_large_values_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("max-age=1").max_age = 2  # type: ignore[misc]


class TestMalformed(unittest.TestCase):
    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        for bad in ("-1", "1.5", "abc", "", "+5", "1e3", -3, True, None, 1.0):
            with self.subTest(bad=bad):
                self.assertIsNone(parse_delta_seconds(bad))

    def test_malformed_directives_recorded(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        for header in ('max-age="', "=,=,==", '"unterminated, max-age=5', "max-age==5"):
            with self.subTest(header=header):
                decision = decide(header, 0)
                self.assertIn(decision.action, ACTIONS)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=abc")), 0)
        decision = decide("max-age=abc", 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_allows_no_stale(self) -> None:
        decision = decide("max-age=10, stale-while-revalidate=x", 15)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_revalidates(self) -> None:
        decision = decide("max-age=60", 5, request="max-age=-1")
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_ignored(self) -> None:
        self.assertEqual(compute_current_age(response_time=100, now=110, age_value="-7"), 10)
        self.assertEqual(compute_current_age(response_time=100, now=110, age_value="x"), 10)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        age = compute_current_age(
            request_time=1000, response_time=1002, date_value=995, age_value="3", now=1010
        )
        # apparent 7, corrected age 3 + 2 = 5, initial 7, resident 8
        self.assertEqual(age, 15)

    def test_age_header_dominates(self) -> None:
        age = compute_current_age(
            request_time=1000, response_time=1001, date_value=1001, age_value=50, now=1001
        )
        self.assertEqual(age, 51)

    def test_clock_skew_never_negative(self) -> None:
        age = compute_current_age(response_time=1000, date_value=2000, now=900)
        self.assertEqual(age, 0)


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide("max-age=60, s-maxage=300", 120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, s-maxage=300", 120).action, REVALIDATE)

    def test_s_maxage_shorter_than_max_age(self) -> None:
        self.assertEqual(decide("max-age=600, s-maxage=10", 20, shared=True).action, REVALIDATE)
        self.assertEqual(decide("max-age=600, s-maxage=10", 20).action, STORE_FRESH)

    def test_no_freshness_information(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)
        self.assertEqual(decide("public", 0).action, REVALIDATE)


class TestDecision(unittest.TestCase):
    def test_fresh(self) -> None:
        decision = decide("max-age=60", 59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 59))

    def test_stale_at_lifetime(self) -> None:
        decision = decide("max-age=60", 60)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_no_store_precedence(self) -> None:
        headers = (
            "no-store, max-age=600, immutable, public",
            "max-age=600, stale-while-revalidate=60, no-store",
            "NO-STORE, no-cache",
        )
        for header in headers:
            for shared in (False, True):
                with self.subTest(header=header, shared=shared):
                    decision = decide(header, 0, shared=shared)
                    self.assertEqual(decision.action, BYPASS)
                    self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        self.assertEqual(decide("max-age=600", 0, request="no-store").action, BYPASS)

    def test_private_shared_vs_private_cache(self) -> None:
        self.assertEqual(decide("private, max-age=60", 0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", 0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_if_fresh(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600, immutable", 0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", 10, request="no-cache").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 10, request="max-age=5").action, REVALIDATE)
        self.assertEqual(decide("max-age=600", 10, request="max-age=10").action, STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        self.assertEqual(
            decide("max-age=600, immutable", 10, request="no-cache").action, STORE_FRESH
        )
        self.assertEqual(
            decide("max-age=600, immutable", 600, request="no-cache").action, REVALIDATE
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, 30).action, STORE_FRESH)
        self.assertEqual(decide(header, 60).action, SERVE_STALE)
        self.assertEqual(decide(header, 89).action, SERVE_STALE)
        self.assertEqual(decide(header, 90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, must-revalidate", 70).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, proxy-revalidate", 70, shared=True).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, proxy-revalidate", 70).action,
            SERVE_STALE,
        )
        self.assertEqual(
            decide("s-maxage=60, stale-while-revalidate=30", 70, shared=True).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30", 70, request="no-cache").action,
            REVALIDATE,
        )

    def test_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", 70, shared=True)
        second = decide("max-age=60, stale-while-revalidate=30", 70, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
