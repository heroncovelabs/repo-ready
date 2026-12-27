import unittest

from repo_ready.http_cache_validator_d27o9a_011 import (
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


def decide_headers(request: str | None, response: str | None, *, age: int, shared: bool):
    return decide(parse_cache_control(request), parse_cache_control(response), age=age, shared=shared)


class TestParse(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, Stale-While-Revalidate=30, No-Cache, NO-STORE, Immutable, Private, PUBLIC"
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
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="300"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 300)

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_delta_seconds_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformed(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "٣"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}, stale-while-revalidate={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(cc.malformed, {"max-age", "s-maxage", "stale-while-revalidate"})

    def test_age_directive_without_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, {"max-age"})

    def test_garbage_header_does_not_crash(self) -> None:
        for header in ('"unterminated, max-age=5', "=,=,==", "max-age==5", "\x00\xff"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds_rejects_non_integers(self) -> None:
        for value in (-3, 2.0, True, None, [], " 7x"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 7 "), 7)
        self.assertEqual(parse_delta_seconds(0), 0)

    def test_malformed_response_max_age_is_stale(self) -> None:
        decision = decide_headers(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_only_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_headers("max-age=abc", "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        decision = decide_headers(None, "max-age=10, stale-while-revalidate=-5", age=12, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_decides_shared_vs_private_action(self) -> None:
        self.assertEqual(decide_headers(None, "max-age=60, s-maxage=600", age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide_headers(None, "max-age=60, s-maxage=600", age=120, shared=False).action, REVALIDATE)
        self.assertEqual(decide_headers(None, "max-age=600, s-maxage=0", age=1, shared=True).action, REVALIDATE)

    def test_expires_fallback_and_default(self) -> None:
        response = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(response, shared=True, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(response, shared=True, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(response, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(request_time=100, response_time=102, now=150, date=95, age="10")
        # corrected initial age = max(102 - 95, 10 + 2) = 12; resident time = 48
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=70), 30)

    def test_invalid_age_header_is_ignored(self) -> None:
        for value in ("-5", "abc", 1.5, None):
            with self.subTest(value=value):
                self.assertEqual(current_age(request_time=0, response_time=0, now=20, age=value), 20)

    def test_list_age_header_uses_first_member(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=0, age="7, 100"), 7)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide_headers(None, "max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertTrue(decision.is_fresh)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 30))

    def test_stale_response_revalidates(self) -> None:
        decision = decide_headers(None, "max-age=60", age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertFalse(decision.is_fresh)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, stale-while-revalidate=60, immutable"),
            ("no-store", "max-age=600, public"),
            ("no-cache", "NO-STORE, no-cache"),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    self.assertEqual(decide_headers(request, response, age=0, shared=shared).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_headers(None, "private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide_headers(None, "private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide_headers(None, "no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)
        self.assertEqual(decide_headers("no-cache", "max-age=60", age=0, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_accepted_age(self) -> None:
        self.assertEqual(decide_headers("max-age=10", "max-age=60", age=20, shared=False).action, REVALIDATE)
        self.assertEqual(decide_headers("max-age=30", "max-age=60", age=20, shared=False).action, STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        response = "max-age=31536000, immutable"
        self.assertEqual(decide_headers("no-cache", response, age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_headers("max-age=0", response, age=5, shared=False).action, STORE_FRESH)
        self.assertEqual(decide_headers(None, "max-age=10, immutable", age=11, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_headers(None, response, age=70, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_headers(None, response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide_headers(None, response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_lifetime_in_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_headers(None, response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide_headers(None, response, age=110, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_headers("no-cache", response, age=70, shared=False).action, REVALIDATE)
        self.assertEqual(
            decide_headers(None, "no-cache, " + response, age=70, shared=False).action, REVALIDATE
        )

    def test_decisions_are_deterministic(self) -> None:
        first = decide_headers("max-age=5", "max-age=60, stale-while-revalidate=5", age=62, shared=True)
        second = decide_headers("max-age=5", "max-age=60, stale-while-revalidate=5", age=62, shared=True)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
