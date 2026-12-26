from __future__ import annotations

import unittest

from repo_ready.http_cache_validator_d26o8b_074 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    evaluate_cache,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_directives_parsed(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, "
            "no-store, must-revalidate, private, public, immutable"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.malformed, ())

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Store, PRIVATE, Immutable")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)

    def test_quoted_and_whitespace_arguments(self) -> None:
        cc = parse_cache_control('max-age="30" ,  s-maxage = 40 , no-cache="Set-Cookie"')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.s_maxage, 40)
        self.assertTrue(cc.no_cache)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("community=\"UCI\", extension, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_negative_max_age_is_malformed_not_fresh(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=-1",))
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_non_integer_values_are_malformed(self) -> None:
        for header in (
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "s-maxage=+5",
            "s-maxage=1e3",
            "stale-while-revalidate=-2",
            "max-age=\u0661\u0662",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertEqual(len(cc.malformed), 1)
                self.assertEqual(
                    (cc.max_age, cc.s_maxage, cc.stale_while_revalidate),
                    (None, None, None),
                )

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.malformed)

    def test_identical_duplicates_are_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_bad_value_next_to_good_value_is_not_trusted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.malformed)

    def test_malformed_does_not_break_other_directives(self) -> None:
        cc = parse_cache_control("max-age=-1, no-store")
        self.assertTrue(cc.no_store)
        self.assertIsNone(cc.max_age)

    def test_huge_value_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertIsNone(parse_delta_seconds("-0"))
        self.assertIsNone(parse_delta_seconds("-5"))
        self.assertIsNone(parse_delta_seconds("3.0"))
        self.assertIsNone(parse_delta_seconds(""))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(7))  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_falls_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_s_maxage_zero_is_respected(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_directive_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_fresh_response_age_grows_with_resident_time(self) -> None:
        age = compute_current_age(request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30)

    def test_age_header_is_added(self) -> None:
        age = compute_current_age(request_time=100, response_time=100, now=105, age=20)
        self.assertEqual(age, 25)

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=100, now=100, date=40, age=5
        )
        self.assertEqual(age, 60)

    def test_clock_skew_is_clamped(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=100, now=50, date=200
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, request: str | None, response: str, *, shared: bool,
               age: int) -> str:
        return decide_cache_action(
            parse_cache_control(request),
            parse_cache_control(response),
            shared=shared,
            lifetime=freshness_lifetime(parse_cache_control(response), shared=shared),
            age=age,
        )

    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(self.decide(None, "max-age=60", shared=False, age=10), STORE_FRESH)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(self.decide(None, "max-age=60", shared=False, age=60), REVALIDATE)

    def test_no_store_precedence_over_freshness(self) -> None:
        self.assertEqual(self.decide(None, "max-age=60, no-store", shared=False, age=0), BYPASS)
        self.assertEqual(self.decide("no-store", "max-age=60", shared=False, age=0), BYPASS)
        self.assertEqual(
            self.decide("no-cache", "max-age=60, no-store", shared=False, age=0), BYPASS
        )

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        self.assertEqual(
            self.decide(None, "max-age=1, stale-while-revalidate=60, no-store", shared=False, age=30),
            BYPASS,
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(self.decide(None, "max-age=60, private", shared=True, age=0), BYPASS)
        self.assertEqual(self.decide(None, "max-age=60, private", shared=False, age=0), STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self) -> None:
        self.assertEqual(self.decide(None, "public, max-age=60", shared=True, age=0), STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide(None, "max-age=60, no-cache", shared=False, age=0), REVALIDATE)
        self.assertEqual(self.decide("no-cache", "max-age=60", shared=False, age=0), REVALIDATE)

    def test_request_max_age_limits_age(self) -> None:
        self.assertEqual(self.decide("max-age=5", "max-age=60", shared=False, age=10), REVALIDATE)
        self.assertEqual(self.decide("max-age=30", "max-age=60", shared=False, age=10), STORE_FRESH)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        self.assertEqual(
            self.decide(None, "max-age=60, stale-while-revalidate=30", shared=False, age=75),
            SERVE_STALE,
        )

    def test_stale_while_revalidate_window_expires(self) -> None:
        self.assertEqual(
            self.decide(None, "max-age=60, stale-while-revalidate=30", shared=False, age=90),
            SERVE_STALE,
        )
        self.assertEqual(
            self.decide(None, "max-age=60, stale-while-revalidate=30", shared=False, age=91),
            REVALIDATE,
        )

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        self.assertEqual(
            self.decide(
                None,
                "max-age=60, stale-while-revalidate=30, must-revalidate",
                shared=False,
                age=70,
            ),
            REVALIDATE,
        )

    def test_no_cache_blocks_stale_while_revalidate(self) -> None:
        self.assertEqual(
            self.decide(None, "max-age=60, stale-while-revalidate=30, no-cache", shared=False, age=70),
            REVALIDATE,
        )

    def test_s_maxage_controls_shared_freshness(self) -> None:
        # Fresh for a shared cache thanks to s-maxage, stale for a private one.
        self.assertEqual(self.decide(None, "max-age=10, s-maxage=100", shared=True, age=50), STORE_FRESH)
        self.assertEqual(self.decide(None, "max-age=10, s-maxage=100", shared=False, age=50), REVALIDATE)

    def test_malformed_max_age_never_fresh(self) -> None:
        self.assertEqual(self.decide(None, "max-age=-1", shared=False, age=0), REVALIDATE)
        self.assertEqual(self.decide(None, "max-age=abc", shared=True, age=0), REVALIDATE)


class TestEvaluateCache(unittest.TestCase):
    def test_end_to_end_fresh(self) -> None:
        result = evaluate_cache(
            None, "max-age=60", shared=True,
            request_time=1000, response_time=1000, now=1010,
            date=1000, age_header="5",
        )
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 15)

    def test_end_to_end_serve_stale(self) -> None:
        result = evaluate_cache(
            None, "s-maxage=10, stale-while-revalidate=100", shared=True,
            request_time=1000, response_time=1000, now=1050,
        )
        self.assertEqual(result.action, SERVE_STALE)
        self.assertEqual(result.current_age, 50)

    def test_malformed_age_header_is_ignored(self) -> None:
        result = evaluate_cache(
            None, "max-age=60", shared=False,
            request_time=0, response_time=0, now=10, age_header="-100",
        )
        self.assertEqual(result.current_age, 10)
        self.assertEqual(result.action, STORE_FRESH)

    def test_non_integer_age_header_is_ignored(self) -> None:
        result = evaluate_cache(
            None, "max-age=60", shared=False,
            request_time=0, response_time=0, now=10, age_header="1.5",
        )
        self.assertEqual(result.current_age, 10)

    def test_malformed_response_header_not_fresh(self) -> None:
        result = evaluate_cache(
            None, "max-age=-60", shared=False,
            request_time=0, response_time=0, now=0,
        )
        self.assertEqual(result.action, REVALIDATE)
        self.assertEqual(result.freshness_lifetime, 0)


if __name__ == "__main__":
    unittest.main()
