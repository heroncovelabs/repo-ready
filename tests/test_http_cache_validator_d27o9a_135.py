import unittest

from repo_ready.http_cache_validator_d27o9a_135 import (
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


def action(request: str, response: str, *, age: int, shared: bool = False) -> str:
    return decide(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
    ).action


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_case_insensitive_names_and_whitespace(self) -> None:
        cc = parse_cache_control("  MAX-AGE = 10 ,No-Store,S-MaxAge=5,PUBLIC ")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 5)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, Vary", no-cache="Foo"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, x-custom=1, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_value_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate, no-store"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))
        self.assertTrue(cc.no_store)

    def test_parse_delta_seconds_rejects_garbage(self) -> None:
        for value in (None, "", "abc", "-5", "+5", "1e3", "5 0", '"', '"-1"'):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertEqual(parse_delta_seconds(" 0 "), 0)

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertEqual(cc.invalid, ("max-age",))

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(action("", "max-age=abc", age=0), REVALIDATE)

    def test_malformed_s_maxage_is_stale_only_for_shared(self) -> None:
        self.assertEqual(action("", "max-age=60, s-maxage=-3", age=10, shared=True), REVALIDATE)
        self.assertEqual(action("", "max-age=60, s-maxage=-3", age=10), STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        self.assertEqual(action("", "max-age=10, stale-while-revalidate=x", age=12), REVALIDATE)

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(action("max-age=-1", "max-age=60", age=5), REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        self.assertEqual(action("", "max-age=60, s-maxage=300", age=120, shared=True), STORE_FRESH)
        self.assertEqual(action("", "max-age=60, s-maxage=300", age=120), REVALIDATE)
        self.assertEqual(action("", "max-age=300, s-maxage=60", age=120, shared=True), REVALIDATE)

    def test_no_directives_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1100, age_value=10
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 95
        self.assertEqual(age, 108)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(
            CacheControl(), parse_cache_control("max-age=60"), age=10, shared=False
        )
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_freshness_boundary(self) -> None:
        self.assertEqual(action("", "max-age=60", age=59), STORE_FRESH)
        self.assertEqual(action("", "max-age=60", age=60), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, s-maxage=600, stale-while-revalidate=600, immutable, public"
        self.assertEqual(action("", response, age=0), BYPASS)
        self.assertEqual(action("", response, age=0, shared=True), BYPASS)
        self.assertEqual(action("no-store", "max-age=600, immutable", age=0), BYPASS)
        self.assertEqual(action("", "no-cache, no-store", age=0), BYPASS)

    def test_private_bypasses_only_shared_cache(self) -> None:
        self.assertEqual(action("", "private, max-age=60", age=0, shared=True), BYPASS)
        self.assertEqual(action("", "private, max-age=60", age=0), STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(action("", "no-cache, max-age=600, immutable", age=0), REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(action("no-cache", "max-age=600", age=0), REVALIDATE)
        self.assertEqual(action("max-age=5", "max-age=600", age=10), REVALIDATE)
        self.assertEqual(action("max-age=50", "max-age=600", age=10), STORE_FRESH)

    def test_immutable_ignores_request_reload_while_fresh(self) -> None:
        self.assertEqual(action("no-cache", "max-age=600, immutable", age=10), STORE_FRESH)
        self.assertEqual(action("max-age=0", "max-age=600, immutable", age=10), STORE_FRESH)
        self.assertEqual(action("", "max-age=600, immutable", age=600), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action("", response, age=30), STORE_FRESH)
        self.assertEqual(action("", response, age=75), SERVE_STALE)
        self.assertEqual(action("", response, age=90), SERVE_STALE)
        self.assertEqual(action("", response, age=91), REVALIDATE)

    def test_stale_while_revalidate_respects_request_no_cache(self) -> None:
        self.assertEqual(
            action("no-cache", "max-age=60, stale-while-revalidate=30", age=70), REVALIDATE
        )

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(action("", response, age=110, shared=True), SERVE_STALE)
        self.assertEqual(action("", response, age=110), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
