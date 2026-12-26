import unittest

from repo_ready.http_cache_validator_d26o7a_023 import (
    AGE_LIMIT,
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    decide,
    freshness_lifetime,
    current_age,
    parse_age_value,
    parse_cache_control,
)

T0 = 1_000_000  # request and response time for most cases


def run(resp, *, shared=True, req=None, now=None, age=None, date=None):
    return decide(
        request_cache_control=req,
        response_cache_control=resp,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 if now is None else now,
        date=date,
        age_header=age,
    )


class ParseTests(unittest.TestCase):
    def test_directives_parsed_case_insensitively(self):
        cc = parse_cache_control("MAX-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Private, Public, Immutable, Stale-While-Revalidate=30")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.malformed, frozenset())

    def test_missing_header_gives_defaults(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(parse_cache_control("").malformed, frozenset())

    def test_quoted_age_value_accepted(self):
        self.assertEqual(parse_cache_control('max-age="90"').max_age, 90)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=5, must-revalidate")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, frozenset())

    def test_age_value_above_limit_clamped(self):
        self.assertEqual(parse_age_value(str(2**31 + 1)), AGE_LIMIT)
        self.assertEqual(parse_age_value("99999999999999999999999999"), AGE_LIMIT)
        self.assertEqual(parse_age_value(str(2**31)), AGE_LIMIT)
        self.assertEqual(parse_age_value(str(2**31 - 1)), 2**31 - 1)

    def test_age_value_leading_zeros_accepted(self):
        self.assertEqual(parse_age_value("007"), 7)
        self.assertEqual(parse_age_value("0"), 0)


class MalformedHeaderTests(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for bad in ("1.5", "abc", "1e3", "+5", " ", "0x10", "1 2"):
            with self.subTest(value=bad):
                self.assertIn("max-age", parse_cache_control(f"max-age={bad}").malformed)

    def test_missing_max_age_value_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age").malformed)
        self.assertIn("max-age", parse_cache_control("max-age=").malformed)
        self.assertIn("max-age", parse_cache_control('max-age=""').malformed)

    def test_conflicting_duplicate_age_is_malformed(self):
        self.assertIn("max-age", parse_cache_control("max-age=5, max-age=10").malformed)
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").malformed, frozenset())

    def test_malformed_max_age_gives_zero_lifetime(self):
        d = run("max-age=-10")
        self.assertEqual(d.freshness_lifetime, 0)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_age_header_does_not_crash_and_counts_as_zero(self):
        self.assertEqual(
            current_age(request_time=T0, response_time=T0, now=T0 + 5, age_header="-3"), 5
        )
        d = run("max-age=10", age="garbage", now=T0 + 4)
        self.assertEqual(d.action, ACTION_STORE_FRESH)
        self.assertEqual(d.current_age, 4)

    def test_malformed_request_max_age_forces_revalidate(self):
        d = run("max-age=100", req="max-age=abc")
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_shared_malformed_s_maxage_does_not_fall_back_to_max_age(self):
        cc = parse_cache_control("max-age=300, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = run("max-age=300, s-maxage=-1", shared=True)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=300, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 300)
        d = run("max-age=300, s-maxage=oops", shared=False)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_malformed_stale_while_revalidate_grants_no_window(self):
        d = run('max-age=10, stale-while-revalidate="x"', now=T0 + 11)
        self.assertEqual(d.action, ACTION_REVALIDATE)


class SMaxAgeTests(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(run("max-age=10, s-maxage=100", now=T0 + 50).action, ACTION_STORE_FRESH)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(run("max-age=10, s-maxage=100", shared=False, now=T0 + 50).action, ACTION_REVALIDATE)

    def test_shared_cache_uses_max_age_when_no_s_maxage(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=7"), shared=True), 7)

    def test_s_maxage_zero_overrides_max_age_in_shared_cache(self):
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=50, s-maxage=0"), shared=True), 0)


class NoStoreTests(unittest.TestCase):
    def test_response_no_store_beats_freshness(self):
        d = run("max-age=1000, no-store")
        self.assertEqual(d.action, ACTION_BYPASS)
        self.assertEqual(d.reason, "response no-store")

    def test_request_no_store_beats_freshness(self):
        self.assertEqual(run("max-age=1000", req="no-store").action, ACTION_BYPASS)

    def test_no_store_beats_s_maxage_and_stale_window(self):
        d = run("s-maxage=1000, stale-while-revalidate=1000, no-store", now=T0 + 1)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_private_response_bypassed_in_shared_cache_only(self):
        self.assertEqual(run("max-age=10, private", shared=True).action, ACTION_BYPASS)
        self.assertEqual(run("max-age=10, private", shared=False).action, ACTION_STORE_FRESH)


class StaleWhileRevalidateTests(unittest.TestCase):
    def test_serve_stale_inside_window(self):
        d = run("max-age=10, stale-while-revalidate=30", now=T0 + 25)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        self.assertEqual(d.current_age, 25)

    def test_revalidate_once_window_exhausted(self):
        self.assertEqual(run("max-age=10, stale-while-revalidate=30", now=T0 + 40).action, ACTION_REVALIDATE)

    def test_window_boundary_is_exclusive(self):
        self.assertEqual(run("max-age=10, stale-while-revalidate=30", now=T0 + 40 - 1).action, ACTION_SERVE_STALE)
        self.assertEqual(run("max-age=10, stale-while-revalidate=30", now=T0 + 40).action, ACTION_REVALIDATE)

    def test_still_fresh_inside_lifetime(self):
        self.assertEqual(run("max-age=10, stale-while-revalidate=30", now=T0 + 9).action, ACTION_STORE_FRESH)

    def test_no_cache_disables_stale_window(self):
        d = run("max-age=10, stale-while-revalidate=30, no-cache", now=T0 + 15)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_request_max_age_limits_stale_serving(self):
        d = run("max-age=10, stale-while-revalidate=30", req="max-age=5", now=T0 + 12)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.reason, "request max-age exceeded")


class DecisionTests(unittest.TestCase):
    def test_no_directives_always_revalidates(self):
        self.assertEqual(run(None).action, ACTION_REVALIDATE)

    def test_no_cache_revalidates_even_when_fresh(self):
        self.assertEqual(run("max-age=100, no-cache").action, ACTION_REVALIDATE)

    def test_request_no_cache_revalidates(self):
        self.assertEqual(run("max-age=100", req="No-Cache").action, ACTION_REVALIDATE)

    def test_age_header_counts_toward_current_age(self):
        d = run("max-age=10", age="8", now=T0 + 3)
        self.assertEqual(d.current_age, 11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_date_header_apparent_age(self):
        age = current_age(request_time=T0, response_time=T0, now=T0, date=T0 - 30)
        self.assertEqual(age, 30)

    def test_clamped_max_age_is_fresh_for_long_time(self):
        d = run("max-age=99999999999", now=T0 + 10**6)
        self.assertEqual(d.freshness_lifetime, AGE_LIMIT)
        self.assertEqual(d.action, ACTION_STORE_FRESH)

    def test_decision_is_deterministic(self):
        self.assertEqual(run("max-age=10, stale-while-revalidate=5", now=T0 + 12),
                         run("max-age=10, stale-while-revalidate=5", now=T0 + 12))


if __name__ == "__main__":
    unittest.main()
