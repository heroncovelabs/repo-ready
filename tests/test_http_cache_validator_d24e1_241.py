import unittest

from repo_ready.http_cache_validator_d24e1_241 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParsing(unittest.TestCase):
    def test_none_and_empty_give_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_all_known_directives(self) -> None:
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
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=9, NO-STORE, Private")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 9)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=3, weird")
        self.assertEqual(cc, CacheControl(max_age=3))

    def test_quoted_flag_argument_accepted(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie", private="x"')
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)

    def test_whitespace_around_values(self) -> None:
        self.assertEqual(parse_cache_control("  max-age =  7 ").max_age, 7)

    def test_zero_max_age(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_non_string_header_is_malformed_not_crash(self) -> None:
        cc = parse_cache_control(42)  # type: ignore[arg-type]
        self.assertIsNone(cc.max_age)
        self.assertEqual(len(cc.malformed), 1)


class TestMalformed(unittest.TestCase):
    def test_negative_max_age_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=-1",))

    def test_non_integer_values_rejected(self) -> None:
        for header in (
            "max-age=1.5",
            "max-age=abc",
            "max-age=",
            "max-age",
            "max-age=1e3",
            "max-age=+4",
            'max-age="5"',
            "s-maxage=-2",
            "stale-while-revalidate=x",
            "stale-while-revalidate=-3",
        ):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertIsNone(cc.stale_while_revalidate)
                self.assertEqual(len(cc.malformed), 1)

    def test_malformed_does_not_discard_valid_directives(self) -> None:
        cc = parse_cache_control("max-age=bad, no-store, s-maxage=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.s_maxage, 10)
        self.assertTrue(cc.no_store)

    def test_conflicting_duplicates_rejected(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age=6",))

    def test_identical_duplicates_accepted(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 12 "), 12)
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertIsNone(parse_delta_seconds("-1"))
        self.assertIsNone(parse_delta_seconds("1_000"))
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds(5))
        self.assertIsNone(parse_delta_seconds(""))

    def test_age_header(self) -> None:
        self.assertEqual(parse_age_header("30"), 30)
        self.assertIsNone(parse_age_header("-30"))
        self.assertIsNone(parse_age_header("soon"))
        self.assertIsNone(parse_age_header(None))


class TestFreshness(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_for_private(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone_for_private_cache_is_zero(self) -> None:
        cc = parse_cache_control("s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_directive_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_basic(self) -> None:
        age = current_age(request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30)

    def test_current_age_uses_age_header_and_date(self) -> None:
        # Origin Date is 10s before response arrived: apparent age 10.
        # Age header says 25s; corrected value 25 + 0 transit beats 10.
        age = current_age(
            request_time=100,
            response_time=100,
            now=105,
            date_value=90,
            age_value=25,
        )
        self.assertEqual(age, 30)

    def test_current_age_apparent_age_wins(self) -> None:
        age = current_age(
            request_time=100,
            response_time=100,
            now=100,
            date_value=50,
            age_value=5,
        )
        self.assertEqual(age, 50)

    def test_current_age_never_negative(self) -> None:
        age = current_age(request_time=100, response_time=100, now=50)
        self.assertEqual(age, 0)


class TestDecision(unittest.TestCase):
    def setUp(self) -> None:
        self.none = CacheControl()

    def decide(self, resp: str, *, age: int, shared: bool = True, req: str = "") -> str:
        return decide_action(
            parse_cache_control(req),
            parse_cache_control(resp),
            shared=shared,
            age=age,
        )

    def test_fresh_is_store_fresh(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=59), STORE_FRESH)

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(self.decide("max-age=60", age=60), REVALIDATE)
        self.assertEqual(self.decide("max-age=60", age=500), REVALIDATE)

    def test_no_freshness_info_revalidates(self) -> None:
        self.assertEqual(self.decide("", age=0), REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self) -> None:
        resp = "max-age=10, s-maxage=100"
        self.assertEqual(self.decide(resp, age=50, shared=True), STORE_FRESH)
        self.assertEqual(self.decide(resp, age=50, shared=False), REVALIDATE)

    def test_no_store_precedence_over_fresh(self) -> None:
        self.assertEqual(self.decide("max-age=600, no-store", age=0), BYPASS)

    def test_no_store_in_request_bypasses(self) -> None:
        self.assertEqual(
            self.decide("max-age=600", age=0, req="no-store"), BYPASS
        )

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        resp = "max-age=10, stale-while-revalidate=100, no-store"
        self.assertEqual(self.decide(resp, age=20), BYPASS)

    def test_private_response_bypassed_by_shared_cache_only(self) -> None:
        resp = "max-age=60, private"
        self.assertEqual(self.decide(resp, age=0, shared=True), BYPASS)
        self.assertEqual(self.decide(resp, age=0, shared=False), STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self) -> None:
        self.assertEqual(
            self.decide("max-age=60, public", age=0, shared=True), STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("max-age=60, no-cache", age=0), REVALIDATE)
        self.assertEqual(
            self.decide("max-age=60", age=0, req="no-cache"), REVALIDATE
        )

    def test_request_max_age_exceeded_revalidates(self) -> None:
        self.assertEqual(
            self.decide("max-age=600", age=30, req="max-age=10"), REVALIDATE
        )
        self.assertEqual(
            self.decide("max-age=600", age=10, req="max-age=10"), STORE_FRESH
        )

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.decide(resp, age=60), SERVE_STALE)
        self.assertEqual(self.decide(resp, age=90), SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self.decide(resp, age=91), REVALIDATE)

    def test_stale_while_revalidate_zero_does_not_serve_stale(self) -> None:
        self.assertEqual(
            self.decide("max-age=60, stale-while-revalidate=0", age=60),
            REVALIDATE,
        )

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        resp = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self.decide(resp, age=70), REVALIDATE)

    def test_malformed_swr_is_ignored(self) -> None:
        self.assertEqual(
            self.decide("max-age=60, stale-while-revalidate=-5", age=61),
            REVALIDATE,
        )

    def test_malformed_max_age_yields_revalidate(self) -> None:
        self.assertEqual(self.decide("max-age=-1", age=0), REVALIDATE)

    def test_immutable_fresh_is_store_fresh(self) -> None:
        self.assertEqual(
            self.decide("max-age=31536000, immutable", age=5), STORE_FRESH
        )

    def test_negative_age_raises(self) -> None:
        with self.assertRaises(ValueError):
            decide_action(self.none, self.none, shared=True, age=-1)


if __name__ == "__main__":
    unittest.main()
