import unittest

from repo_ready.http_cache_validator_d24a6_165 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_000_000.0


def decide(response, request=None, *, shared=False, elapsed=0.0, **kwargs):
    return decide_cache_action(
        response, request, shared=shared, response_time=T0, now=T0 + elapsed, **kwargs
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache="X"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.malformed, ())

    def test_ignores_unknown_directives_and_whitespace(self) -> None:
        cc = parse_cache_control("  community=UCI ,  max-age = 10 ")
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_caps_huge_values(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_rejects_negative_non_integer_and_missing_values(self) -> None:
        for header in (
            "max-age=-1",
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=+5",
            'max-age="10',
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_values_do_not_hide_other_directives(self) -> None:
        cc = parse_cache_control("s-maxage=-5, stale-while-revalidate=x, public")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        result = decide("max-age=-10", elapsed=1)
        self.assertEqual(result.action, REVALIDATE)
        self.assertEqual(result.freshness_lifetime, 0)

    def test_malformed_max_age_ignores_expires(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 600), 0)

    def test_malformed_s_maxage_is_stale_only_in_shared_cache(self) -> None:
        self.assertEqual(decide("s-maxage=bad, max-age=60", shared=True).action, REVALIDATE)
        self.assertEqual(decide("s-maxage=bad, max-age=60", shared=False).action, STORE_FRESH)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        self.assertEqual(current_age(response_time=T0, now=T0 + 5, age_header="-3"), 5)
        self.assertEqual(current_age(response_time=T0, now=T0 + 5, age_header="1.5"), 5)

    def test_malformed_swr_does_not_serve_stale(self) -> None:
        self.assertEqual(decide("max-age=10, stale-while-revalidate=-5", elapsed=12).action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        cc = parse_cache_control("public")
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 + 300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=True, date=T0, expires=T0 - 300), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 300), 5)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(response_time=T0, now=T0 + 30), 30)

    def test_corrected_age_from_age_header_and_delay(self) -> None:
        age = current_age(
            request_time=T0 - 2, response_time=T0, now=T0 + 10, date=T0, age_header="100"
        )
        self.assertEqual(age, 112)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(response_time=T0, now=T0 + 10, date=T0 - 50, age_header="5")
        self.assertEqual(age, 60)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        result = decide("max-age=60", elapsed=10)
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", elapsed=60).action, REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=True, elapsed=50).action, STORE_FRESH)
        self.assertEqual(decide("max-age=10, s-maxage=100", shared=False, elapsed=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, s-maxage=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(header, shared=True).action, BYPASS)
        self.assertEqual(decide("max-age=600", "no-store").action, BYPASS)
        self.assertEqual(decide("no-cache, NO-STORE").action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", shared=False).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600, immutable").action, REVALIDATE)

    def test_request_no_cache_respects_immutable_while_fresh(self) -> None:
        self.assertEqual(decide("max-age=600", "no-cache").action, REVALIDATE)
        self.assertEqual(decide("max-age=600, immutable", "no-cache").action, STORE_FRESH)
        self.assertEqual(decide("max-age=600, immutable", "no-cache", elapsed=601).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", elapsed=31).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", elapsed=30).action, STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, elapsed=59).action, STORE_FRESH)
        self.assertEqual(decide(header, elapsed=60).action, SERVE_STALE)
        self.assertEqual(decide(header, elapsed=89).action, SERVE_STALE)
        self.assertEqual(decide(header, elapsed=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, shared=True, elapsed=110).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, elapsed=110).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        first = decide("max-age=60, stale-while-revalidate=30", elapsed=70)
        second = decide("max-age=60, stale-while-revalidate=30", elapsed=70)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
