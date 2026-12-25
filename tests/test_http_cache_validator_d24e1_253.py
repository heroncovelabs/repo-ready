import unittest

from repo_ready.http_cache_validator_d24e1_253 import (
    ACTIONS,
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_cache_action,
    evaluate_response,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_known_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "no-cache, no-store, private, public, immutable"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.malformed, ())

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, No-Cache, NO-STORE, S-MaxAge=9, Private")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_quoted_delta_value_is_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_quoted_field_argument_keeps_commas_inside(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, Age", max-age=3')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, x-custom=1, max-age=7")
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, ())

    def test_zero_max_age_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_duplicate_delta_directive_keeps_smallest(self) -> None:
        self.assertEqual(parse_cache_control("max-age=100, max-age=10").max_age, 10)
        self.assertEqual(parse_cache_control("max-age=10, max-age=100").max_age, 10)

    def test_negative_max_age_is_malformed_and_ignored(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=-1",))

    def test_non_integer_values_are_malformed(self) -> None:
        for header in (
            "max-age=abc",
            "max-age=1.5",
            "max-age=",
            "max-age",
            "s-maxage=+3",
            "s-maxage=1e3",
            "stale-while-revalidate=-2",
            'max-age="x"',
            "max-age=\u0663",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(len(cc.malformed), 1)

    def test_malformed_does_not_crash_and_keeps_valid_parts(self) -> None:
        cc = parse_cache_control("max-age=oops, no-store, =5, s-maxage=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertEqual(len(cc.malformed), 2)

    def test_malformed_duplicate_does_not_override_valid_value(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=-3")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ("max-age=-3",))

    def test_non_string_header_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=60")  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_applies_only_to_shared(self) -> None:
        cc = parse_cache_control("s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)
        self.assertIsNone(freshness_lifetime(cc, shared=False))

    def test_no_explicit_lifetime_is_none(self) -> None:
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=True))
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=False))


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        age = compute_current_age(request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30)

    def test_age_header_is_added(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=100, now=110, age_value="20"
        )
        self.assertEqual(age, 30)

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=100, now=100, date=40, age_value=5
        )
        self.assertEqual(age, 60)

    def test_response_delay_is_added_to_age_header(self) -> None:
        age = compute_current_age(
            request_time=100, response_time=104, now=104, age_value=1
        )
        self.assertEqual(age, 5)

    def test_invalid_age_values_count_as_zero(self) -> None:
        for value in ("-5", "abc", "", "1.5", -5, True):
            with self.subTest(value=value):
                age = compute_current_age(
                    request_time=0, response_time=0, now=10, age_value=value
                )
                self.assertEqual(age, 10)

    def test_clock_skew_is_clamped(self) -> None:
        age = compute_current_age(
            request_time=50, response_time=40, now=30, date=100
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def decide(self, req: str, resp: str, *, shared: bool = True, age: float = 0):
        return decide_cache_action(
            parse_cache_control(req),
            parse_cache_control(resp),
            shared=shared,
            current_age=age,
        )

    def test_actions_constant(self) -> None:
        self.assertEqual(
            ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass")
        )

    def test_fresh_response_is_stored(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", age=59), STORE_FRESH)

    def test_fresh_boundary_is_stale(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", age=60), REVALIDATE)

    def test_no_lifetime_revalidates(self) -> None:
        self.assertEqual(self.decide("", "public", age=0), REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide("", resp, shared=True, age=50), STORE_FRESH)
        self.assertEqual(self.decide("", resp, shared=False, age=50), REVALIDATE)

    def test_no_store_precedence_over_fresh_response(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, no-store"), BYPASS)
        self.assertEqual(self.decide("no-store", "max-age=60"), BYPASS)

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        resp = "max-age=10, stale-while-revalidate=100, no-store"
        self.assertEqual(self.decide("", resp, age=20), BYPASS)

    def test_no_store_precedence_over_no_cache(self) -> None:
        self.assertEqual(self.decide("", "no-cache, no-store"), BYPASS)
        self.assertEqual(self.decide("no-cache", "no-store, max-age=5"), BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(self.decide("", "private, max-age=60", shared=True), BYPASS)
        self.assertEqual(
            self.decide("", "private, max-age=60", shared=False), STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("", "no-cache, max-age=60"), REVALIDATE)
        self.assertEqual(self.decide("no-cache", "max-age=60"), REVALIDATE)

    def test_request_max_age_exceeded_revalidates(self) -> None:
        self.assertEqual(self.decide("max-age=5", "max-age=60", age=5), REVALIDATE)
        self.assertEqual(self.decide("max-age=5", "max-age=60", age=4), STORE_FRESH)

    def test_request_max_age_without_response_lifetime_revalidates(self) -> None:
        self.assertEqual(self.decide("max-age=50", "", age=1), REVALIDATE)

    def test_stale_while_revalidate_serves_stale_inside_window(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, age=10), SERVE_STALE)
        self.assertEqual(self.decide("", resp, age=39), SERVE_STALE)

    def test_stale_while_revalidate_window_end_revalidates(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, age=40), REVALIDATE)

    def test_stale_while_revalidate_zero_revalidates(self) -> None:
        resp = "max-age=10, stale-while-revalidate=0"
        self.assertEqual(self.decide("", resp, age=10), REVALIDATE)

    def test_stale_while_revalidate_ignored_when_malformed(self) -> None:
        resp = "max-age=10, stale-while-revalidate=-30"
        self.assertEqual(self.decide("", resp, age=11), REVALIDATE)

    def test_immutable_fresh_response_is_stored(self) -> None:
        self.assertEqual(self.decide("", "max-age=31536000, immutable"), STORE_FRESH)

    def test_none_inputs_are_treated_as_empty(self) -> None:
        self.assertEqual(
            decide_cache_action(None, None, shared=True, current_age=0), REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(None, CacheControl(max_age=5), shared=False, current_age=1),
            STORE_FRESH,
        )


class TestEvaluateResponse(unittest.TestCase):
    def test_end_to_end_fresh_and_stale(self) -> None:
        kwargs = dict(shared=True, request_time=0, response_time=0)
        self.assertEqual(
            evaluate_response(None, "max-age=60", now=30, **kwargs), STORE_FRESH
        )
        self.assertEqual(
            evaluate_response(None, "max-age=60", now=90, **kwargs), REVALIDATE
        )

    def test_end_to_end_age_header_makes_response_stale(self) -> None:
        self.assertEqual(
            evaluate_response(
                None,
                "max-age=60",
                shared=True,
                request_time=0,
                response_time=0,
                now=0,
                age_value="60",
            ),
            REVALIDATE,
        )

    def test_end_to_end_malformed_age_header_is_ignored(self) -> None:
        self.assertEqual(
            evaluate_response(
                None,
                "max-age=60",
                shared=True,
                request_time=0,
                response_time=0,
                now=10,
                age_value="-100",
            ),
            STORE_FRESH,
        )


if __name__ == "__main__":
    unittest.main()
