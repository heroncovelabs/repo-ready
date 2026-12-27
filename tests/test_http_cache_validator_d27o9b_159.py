import unittest

from repo_ready.http_cache_validator_d27o9b_159 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    CacheControl,
    compute_current_age,
    decide_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_case_insensitive_directives(self) -> None:
        cc = parse_cache_control("Max-Age=60, NO-CACHE, Private")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            "s-maxage=10, no-store, must-revalidate, immutable, public, "
            "stale-while-revalidate=30"
        )
        self.assertEqual(cc.s_maxage, 10)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_none_empty_and_non_string_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control("  ,  , "), CacheControl())
        self.assertEqual(parse_cache_control(123), CacheControl())  # type: ignore[arg-type]

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5, baz")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_quoted_flag_argument_does_not_split_or_fail(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, Authorization", max-age=7')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.malformed, ())

    def test_quoted_age_value_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_malformed_negative_age_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_non_integer_ages_rejected(self) -> None:
        for header, name in [
            ("max-age=abc", "max-age"),
            ("max-age=1.5", "max-age"),
            ("s-maxage=+5", "s-maxage"),
            ("s-maxage=1e3", "s-maxage"),
            ("stale-while-revalidate=", "stale-while-revalidate"),
            ("max-age", "max-age"),
            ('max-age="', "max-age"),
        ]:
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age if name == "max-age" else cc.s_maxage
                                  if name == "s-maxage" else cc.stale_while_revalidate)
                self.assertEqual(cc.malformed, (name,))

    def test_conflicting_duplicate_ages_dropped(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=9")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_identical_duplicate_ages_kept(self) -> None:
        cc = parse_cache_control("max-age=5, MAX-AGE=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_malformed_does_not_affect_valid_directives(self) -> None:
        cc = parse_cache_control("max-age=-3, no-store, s-maxage=4")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.s_maxage, 4)
        self.assertEqual(cc.malformed, ("max-age",))


class TestParseDeltaSeconds(unittest.TestCase):
    def test_valid_values(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("3600"), 3600)

    def test_invalid_values(self) -> None:
        for value in [None, "", "-1", "1.0", "+3", "x", "1 2", "١"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_non_string_rejected(self) -> None:
        self.assertIsNone(parse_delta_seconds(5))  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_s_maxage_ignored_for_private(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_alone_only_for_shared(self) -> None:
        cc = parse_cache_control("s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_s_maxage_falls_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=50, s-maxage=-2")
        self.assertEqual(freshness_lifetime(cc, shared=True), 50)

    def test_no_directives_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False), 0)


class TestComputeCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        age = compute_current_age(
            age_header=None, date=1000.0, request_time=1000.0,
            response_time=1000.0, now=1030.0,
        )
        self.assertEqual(age, 30.0)

    def test_age_header_counts(self) -> None:
        age = compute_current_age(
            age_header="20", date=1000.0, request_time=1000.0,
            response_time=1000.0, now=1000.0,
        )
        self.assertEqual(age, 20.0)

    def test_malformed_age_header_ignored(self) -> None:
        for header in ["-5", "abc", "1.5"]:
            with self.subTest(header=header):
                age = compute_current_age(
                    age_header=header, date=1000.0, request_time=1000.0,
                    response_time=1000.0, now=1002.0,
                )
                self.assertEqual(age, 2.0)

    def test_apparent_age_from_clock_skew(self) -> None:
        # Date is 60s before response arrival, so apparent age dominates.
        age = compute_current_age(
            age_header="5", date=940.0, request_time=1000.0,
            response_time=1000.0, now=1000.0,
        )
        self.assertEqual(age, 60.0)

    def test_missing_date_and_negative_intervals_clamped(self) -> None:
        age = compute_current_age(
            age_header=None, date=None, request_time=1010.0,
            response_time=1000.0, now=990.0,
        )
        self.assertEqual(age, 0.0)


class TestDecideAction(unittest.TestCase):
    def decide(self, req: str = "", resp: str = "", *, shared: bool = True,
               age: float = 0.0) -> str:
        request = parse_cache_control(req)
        response = parse_cache_control(resp)
        return decide_action(
            request, response, shared=shared,
            freshness=freshness_lifetime(response, shared=shared), age=age,
        )

    def test_fresh_response_stored(self) -> None:
        self.assertEqual(self.decide(resp="max-age=60", age=10), ACTION_STORE_FRESH)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(self.decide(resp="max-age=60", age=60), ACTION_REVALIDATE)

    def test_no_store_precedence(self) -> None:
        self.assertEqual(self.decide(resp="max-age=60, no-store", age=0), ACTION_BYPASS)
        self.assertEqual(self.decide(req="no-store", resp="max-age=60", age=0), ACTION_BYPASS)
        self.assertEqual(
            self.decide(req="no-store", resp="max-age=60, stale-while-revalidate=99", age=61),
            ACTION_BYPASS,
        )
        self.assertEqual(
            self.decide(req="no-cache, no-store", resp="max-age=60", age=0), ACTION_BYPASS
        )

    def test_private_response_bypassed_by_shared_only(self) -> None:
        self.assertEqual(self.decide(resp="private, max-age=60", age=0), ACTION_BYPASS)
        self.assertEqual(
            self.decide(resp="private, max-age=60", shared=False, age=0), ACTION_STORE_FRESH
        )

    def test_no_cache_forces_revalidate(self) -> None:
        self.assertEqual(self.decide(resp="no-cache, max-age=60", age=0), ACTION_REVALIDATE)
        self.assertEqual(self.decide(req="no-cache", resp="max-age=60", age=0),
                         ACTION_REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        # Shared cache uses s-maxage=10, so age 20 is stale.
        self.assertEqual(self.decide(resp="max-age=100, s-maxage=10", age=20),
                         ACTION_REVALIDATE)
        # Private cache uses max-age=100, so age 20 is fresh.
        self.assertEqual(self.decide(resp="max-age=100, s-maxage=10", shared=False, age=20),
                         ACTION_STORE_FRESH)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        self.assertEqual(
            self.decide(resp="max-age=10, stale-while-revalidate=30", age=25),
            ACTION_SERVE_STALE,
        )

    def test_stale_while_revalidate_window_exceeded(self) -> None:
        self.assertEqual(
            self.decide(resp="max-age=10, stale-while-revalidate=30", age=41),
            ACTION_REVALIDATE,
        )

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        self.assertEqual(
            self.decide(resp="max-age=10, stale-while-revalidate=30, must-revalidate", age=25),
            ACTION_REVALIDATE,
        )

    def test_request_max_age_forces_revalidate(self) -> None:
        self.assertEqual(self.decide(req="max-age=5", resp="max-age=60", age=5),
                         ACTION_REVALIDATE)
        self.assertEqual(self.decide(req="max-age=5", resp="max-age=60", age=4),
                         ACTION_STORE_FRESH)

    def test_malformed_request_max_age_ignored(self) -> None:
        self.assertEqual(self.decide(req="max-age=-1", resp="max-age=60", age=4),
                         ACTION_STORE_FRESH)

    def test_no_freshness_information_revalidates(self) -> None:
        self.assertEqual(self.decide(resp="", age=0), ACTION_REVALIDATE)

    def test_malformed_response_headers_do_not_crash(self) -> None:
        self.assertEqual(self.decide(resp="max-age=x, stale-while-revalidate=-4", age=0),
                         ACTION_REVALIDATE)


if __name__ == "__main__":
    unittest.main()
