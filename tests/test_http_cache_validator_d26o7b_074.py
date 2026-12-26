import unittest

from repo_ready.http_cache_validator_d26o7b_074 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)

EMPTY = CacheControl()


def decide(req: str | None, resp: str | None, *, shared: bool, age: int = 0):
    rq = parse_cache_control(req)
    rs = parse_cache_control(resp)
    lifetime = freshness_lifetime(rs, shared=shared)
    return decide_cache_action(rq, rs, shared=shared, lifetime=lifetime, age=age)


class TestParsing(unittest.TestCase):
    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), EMPTY)
        self.assertEqual(parse_cache_control(""), EMPTY)
        self.assertEqual(parse_cache_control("   "), EMPTY)

    def test_max_age_and_s_maxage_parsed(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.malformed, frozenset())

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, S-Maxage=7, No-Cache, NO-STORE, Private, IMMUTABLE")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.public)

    def test_public_and_stale_while_revalidate_parsed(self) -> None:
        cc = parse_cache_control("public, max-age=10, stale-while-revalidate=30")
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)
        self.assertEqual(cc.stale_while_revalidate, 30)

    def test_quoted_age_values_accepted(self) -> None:
        cc = parse_cache_control('max-age="90"')
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.malformed, frozenset())

    def test_quoted_flag_argument_does_not_break_splitting(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", max-age=12')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 12)
        self.assertEqual(cc.malformed, frozenset())

    def test_repeated_identical_age_is_not_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())


class TestMalformedAndOverflow(unittest.TestCase):
    def test_negative_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self) -> None:
        for raw in ("1.5", "abc", "10s", "+5", "", '""', '"5"x', '"5', "0x10"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(f"max-age={raw}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_max_age_without_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_malformed_s_maxage_is_recorded(self) -> None:
        cc = parse_cache_control("s-maxage=-5")
        self.assertIn("s-maxage", cc.malformed)
        self.assertIsNone(cc.s_maxage)

    def test_malformed_stale_while_revalidate_is_recorded(self) -> None:
        cc = parse_cache_control("stale-while-revalidate=soon")
        self.assertIn("stale-while-revalidate", cc.malformed)
        self.assertIsNone(cc.stale_while_revalidate)

    def test_conflicting_duplicate_max_age_is_malformed(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=6")
        self.assertIn("max-age", cc.malformed)
        self.assertIsNone(cc.max_age)

    def test_overflow_clamps_to_two_to_the_31(self) -> None:
        cc = parse_cache_control(f"max-age={2**31 + 1000}")
        self.assertEqual(cc.max_age, 2**31)
        self.assertEqual(cc.malformed, frozenset())
        self.assertEqual(MAX_DELTA_SECONDS, 2**31)

    def test_huge_digit_string_clamps_without_error(self) -> None:
        cc = parse_cache_control("s-maxage=" + "9" * 400)
        self.assertEqual(cc.s_maxage, 2**31)

    def test_exactly_two_to_the_31_is_kept(self) -> None:
        self.assertEqual(parse_cache_control(f"max-age={2**31}").max_age, 2**31)

    def test_garbage_input_never_raises(self) -> None:
        for raw in (",,,", "=", "max-age=", "=5", '"', "max-age==5", "\\", ",max-age=1,"):
            with self.subTest(raw=raw):
                parse_cache_control(raw)

    def test_age_header_parsing(self) -> None:
        self.assertEqual(parse_age_header("42"), 42)
        self.assertEqual(parse_age_header('"42"'), 42)
        self.assertEqual(parse_age_header("99999999999"), 2**31)
        self.assertIsNone(parse_age_header(None))
        self.assertIsNone(parse_age_header("-3"))
        self.assertIsNone(parse_age_header("abc"))


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage_over_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_private_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_private_ignores_malformed_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_shared_s_maxage_only(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("s-maxage=30"), shared=True), 30)

    def test_shared_without_s_maxage_uses_max_age(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=45"), shared=True), 45)

    def test_malformed_max_age_gives_zero(self) -> None:
        cc = parse_cache_control("max-age=-9")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(EMPTY, shared=True), 0)
        self.assertEqual(freshness_lifetime(EMPTY, shared=False), 0)

    def test_overflow_lifetime_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(freshness_lifetime(cc, shared=False), 2**31)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(
            current_age(response_time=1000, request_time=1000, now=1030, date_value=1000), 30
        )

    def test_age_header_adds_to_age(self) -> None:
        self.assertEqual(
            current_age(
                response_time=1000, request_time=1000, now=1010, date_value=1000, age_value=50
            ),
            60,
        )

    def test_clock_skew_uses_corrected_age_value(self) -> None:
        # Date says the response was made 100s before we received it, so the
        # apparent age is 100 even though Age is only 5.
        self.assertEqual(
            current_age(
                response_time=1000, request_time=1000, now=1000, date_value=900, age_value=5
            ),
            100,
        )

    def test_never_negative_when_date_in_future(self) -> None:
        self.assertEqual(
            current_age(response_time=1000, request_time=1000, now=1000, date_value=2000), 0
        )

    def test_missing_date_and_age(self) -> None:
        self.assertEqual(current_age(response_time=10, request_time=10, now=12), 2)


class TestDecisions(unittest.TestCase):
    def test_fresh_shared_is_store_fresh(self) -> None:
        d = decide(None, "s-maxage=60", shared=True, age=10)
        self.assertEqual(d.action, STORE_FRESH)

    def test_stale_without_swr_revalidates(self) -> None:
        d = decide(None, "max-age=60", shared=False, age=61)
        self.assertEqual(d.action, REVALIDATE)
        self.assertEqual(d.reason, "stale")

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        # max-age alone would be fresh at age 30; shared cache uses s-maxage=10 and revalidates.
        self.assertEqual(
            decide(None, "max-age=60, s-maxage=10", shared=True, age=30).action, REVALIDATE
        )
        # Private cache ignores s-maxage, so the same response is fresh.
        self.assertEqual(
            decide(None, "max-age=60, s-maxage=10", shared=False, age=30).action, STORE_FRESH
        )

    def test_malformed_s_maxage_in_shared_cache_is_stale(self) -> None:
        # max-age=60 must not rescue a malformed s-maxage in a shared cache.
        self.assertEqual(
            decide(None, "max-age=60, s-maxage=bogus", shared=True, age=1).action, REVALIDATE
        )

    def test_malformed_s_maxage_in_private_cache_uses_max_age(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60, s-maxage=bogus", shared=False, age=1).action, STORE_FRESH
        )

    def test_no_store_request_bypasses(self) -> None:
        self.assertEqual(decide("no-store", "max-age=60", shared=True).action, BYPASS)

    def test_no_store_response_bypasses(self) -> None:
        self.assertEqual(decide(None, "no-store, max-age=60", shared=False).action, BYPASS)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        for shared in (True, False):
            with self.subTest(shared=shared):
                d = decide(
                    "no-store",
                    "no-store, private, no-cache, stale-while-revalidate=100, max-age=60",
                    shared=shared,
                    age=61,
                )
                self.assertEqual(d.action, BYPASS)
                self.assertEqual(d.reason, "request-no-store")

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        d = decide(None, "no-store, max-age=10, stale-while-revalidate=100", shared=False, age=11)
        self.assertEqual(d.action, BYPASS)

    def test_stale_while_revalidate_serves_stale(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=35)
        self.assertEqual(d.action, SERVE_STALE)

    def test_stale_while_revalidate_window_boundary(self) -> None:
        # Staleness 30 is inside a 30s window; staleness 31 is outside.
        self.assertEqual(
            decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=40).action,
            SERVE_STALE,
        )
        self.assertEqual(
            decide(None, "max-age=10, stale-while-revalidate=30", shared=False, age=41).action,
            REVALIDATE,
        )

    def test_stale_while_revalidate_ignored_when_no_cache(self) -> None:
        d = decide(None, "max-age=10, no-cache, stale-while-revalidate=30", shared=False, age=12)
        self.assertEqual(d.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_is_zero_window(self) -> None:
        d = decide(None, "max-age=10, stale-while-revalidate=-1", shared=False, age=11)
        self.assertEqual(d.action, REVALIDATE)

    def test_stale_while_revalidate_ignored_in_shared_cache_when_private(self) -> None:
        d = decide(None, "private, max-age=10, stale-while-revalidate=30", shared=True, age=12)
        self.assertEqual(d.action, BYPASS)

    def test_private_response_is_stored_by_private_cache(self) -> None:
        self.assertEqual(
            decide(None, "private, max-age=10", shared=False, age=1).action, STORE_FRESH
        )

    def test_request_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(
            decide("No-Cache", "max-age=60", shared=True, age=1).action, REVALIDATE
        )

    def test_response_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(
            decide(None, "no-cache, max-age=60", shared=False, age=1).action, REVALIDATE
        )

    def test_immutable_does_not_change_decision(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60, immutable", shared=False, age=1).action, STORE_FRESH
        )

    def test_no_explicit_lifetime_revalidates(self) -> None:
        self.assertEqual(decide(None, None, shared=True, age=0).action, REVALIDATE)

    def test_decision_is_deterministic(self) -> None:
        results = {decide("max-age=5", "max-age=10", shared=True, age=7) for _ in range(3)}
        self.assertEqual(len(results), 1)


if __name__ == "__main__":
    unittest.main()
