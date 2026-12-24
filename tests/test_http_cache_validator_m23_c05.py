import unittest

from repo_ready.http_cache_validator_m23_c05 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


def decide(request: str, response: str, *, age: int, shared: bool) -> str:
    return decide_cache_action(
        parse_cache_control(request),
        parse_cache_control(response),
        age=age,
        shared=shared,
    ).action


class TestParse(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Foo", no-store')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.invalid, frozenset())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("must-understand, foo=bar, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))


class TestMalformed(unittest.TestCase):
    def test_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds('"7"'), 7)
        for bad in (None, "", "-1", "+5", "1.5", "abc", "1e3", "٣", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_age_directives_recorded(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").invalid, {"max-age"})
        self.assertEqual(parse_cache_control("max-age=").invalid, {"max-age"})

    def test_malformed_first_occurrence_is_not_overridden(self) -> None:
        cc = parse_cache_control("max-age=x, max-age=100")
        self.assertIsNone(cc.max_age)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(decide("", "max-age=-5", age=0, shared=False), REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_only(self) -> None:
        response = "s-maxage=oops, max-age=60"
        self.assertEqual(decide("", response, age=10, shared=True), REVALIDATE)
        self.assertEqual(decide("", response, age=10, shared=False), STORE_FRESH)

    def test_malformed_swr_does_not_allow_stale(self) -> None:
        self.assertEqual(
            decide("", "max-age=10, stale-while-revalidate=-3", age=11, shared=False),
            REVALIDATE,
        )

    def test_malformed_age_header_ignored(self) -> None:
        for bad in ("-3", "nope", -3, None):
            self.assertEqual(
                current_age(request_time=100, response_time=100, now=105, age=bad),
                5,
            )


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        response = "max-age=60, s-maxage=600"
        self.assertEqual(decide("", response, age=300, shared=True), STORE_FRESH)
        self.assertEqual(decide("", response, age=300, shared=False), REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1010, date=995, age="3"
        )
        # apparent 7 vs corrected 3 + 2; initial 7, resident 8.
        self.assertEqual(age, 15)

    def test_current_age_without_date(self) -> None:
        self.assertEqual(
            current_age(request_time=0, response_time=1, now=4, age=10), 14
        )


class TestDecisions(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        self.assertEqual(
            decide("", "no-store, max-age=600, no-cache, public", age=0, shared=False),
            BYPASS,
        )
        self.assertEqual(decide("no-store", "max-age=600", age=0, shared=True), BYPASS)
        self.assertEqual(
            decide("", "no-store, stale-while-revalidate=60", age=0, shared=False),
            BYPASS,
        )

    def test_private_response(self) -> None:
        self.assertEqual(decide("", "private, max-age=60", age=0, shared=True), BYPASS)
        self.assertEqual(
            decide("", "private, max-age=60", age=0, shared=False), STORE_FRESH
        )

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("", "no-cache, max-age=60", age=0, shared=False), REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=60", age=0, shared=False), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("", response, age=59, shared=False), STORE_FRESH)
        self.assertEqual(decide("", response, age=60, shared=False), SERVE_STALE)
        self.assertEqual(decide("", response, age=89, shared=False), SERVE_STALE)
        self.assertEqual(decide("", response, age=90, shared=False), REVALIDATE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(decide("max-age=0", "max-age=600", age=5, shared=False), REVALIDATE)
        self.assertEqual(
            decide("max-age=0", "max-age=600, immutable", age=5, shared=False),
            STORE_FRESH,
        )
        self.assertEqual(
            decide("", "max-age=600, immutable", age=600, shared=False), REVALIDATE
        )

    def test_decision_details(self) -> None:
        result = decide_cache_action(
            CacheControl(), parse_cache_control("max-age=60"), age=10, shared=True
        )
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)
        self.assertEqual(result.reason, "response is fresh")


if __name__ == "__main__":
    unittest.main()
