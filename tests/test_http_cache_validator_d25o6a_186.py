import unittest

from repo_ready.http_cache_validator_d25o6a_186 import (
    ACTION_BYPASS,
    ACTION_REVALIDATE,
    ACTION_SERVE_STALE,
    ACTION_STORE_FRESH,
    MAX_DELTA_SECONDS,
    current_age,
    decide,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
    parse_delta_seconds,
)


def run(header, *, shared=True, age=0, req_header=None, date=None, age_header=0):
    """Decide for a response stored and requested at t=0, checked at t=`age`."""
    return decide(
        response_cc=parse_cache_control(header),
        request_cc=parse_cache_control(req_header) if req_header is not None else None,
        shared=shared,
        age_header=age_header,
        request_time=0.0,
        response_time=0.0,
        now=age,
        date=date,
    )


class TestParsing(unittest.TestCase):
    def test_directives_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=60, S-Maxage=30, No-Cache, NO-STORE, Stale-While-Revalidate=5, Immutable, PRIVATE, Public")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertEqual(cc.stale_while_revalidate, 5)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)

    def test_request_directives_parsed(self):
        cc = parse_cache_control("max-age=0, max-stale=10, min-fresh=5, no-cache")
        self.assertEqual(cc.max_age, 0)
        self.assertEqual(cc.max_stale, 10)
        self.assertEqual(cc.min_fresh, 5)
        self.assertTrue(cc.no_cache)

    def test_quoted_values_are_accepted(self):
        cc = parse_cache_control('max-age="120", s-maxage="7"')
        self.assertEqual(cc.max_age, 120)
        self.assertEqual(cc.s_maxage, 7)
        self.assertEqual(cc.malformed, frozenset())

    def test_multiple_field_lines_are_combined(self):
        cc = parse_cache_control(["max-age=10", "no-store"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.no_store)

    def test_quoted_comma_does_not_split_directives(self):
        cc = parse_cache_control('private="a,b", max-age=9')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 9)

    def test_missing_header_gives_empty_directives(self):
        cc = parse_cache_control(None)
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, frozenset())

    def test_age_values_above_2_pow_31_are_clamped(self):
        self.assertEqual(parse_delta_seconds(str(2**31 + 1)), 2**31)
        self.assertEqual(parse_delta_seconds("9" * 5000), 2**31)
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)
        self.assertEqual(parse_delta_seconds(str(2**31)), 2**31)

    def test_leading_zeros_are_allowed(self):
        self.assertEqual(parse_delta_seconds("000042"), 42)
        self.assertEqual(parse_delta_seconds("0"), 0)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_non_integer_max_age_is_malformed(self):
        for value in ("1.5", "abc", "1e3", "0x10", "+5", " 5 x", '""', "", "\u0661"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_value_missing_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        cc = parse_cache_control("max-age=")
        self.assertIn("max-age", cc.malformed)

    def test_malformed_max_age_means_stale(self):
        self.assertEqual(run("max-age=-5", shared=False, age=1).action, ACTION_REVALIDATE)

    def test_malformed_age_header_is_ignored(self):
        self.assertEqual(parse_age_header("-3"), 0)
        self.assertEqual(parse_age_header("x"), 0)
        self.assertEqual(parse_age_header(None), 0)
        self.assertEqual(parse_age_header("12"), 12)

    def test_conflicting_duplicate_max_age_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_duplicate_max_age_is_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_no_crash_on_garbage(self):
        for header in (",,,", "=", "=5", "max-age=\"5", '"', "max-age=5,,", "\x00\xff"):
            with self.subTest(header=header):
                parse_cache_control(header)


class TestSOverride(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=10, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(run("max-age=10, s-maxage=0", shared=False, age=5).action, ACTION_STORE_FRESH)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared_cache(self):
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(run("max-age=100, s-maxage=-1", shared=True, age=1).action, ACTION_REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self):
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)
        self.assertEqual(run("max-age=100, s-maxage=-1", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_s_maxage_clamped_in_shared_cache(self):
        cc = parse_cache_control("s-maxage=" + str(2**40))
        self.assertEqual(freshness_lifetime(cc, shared=True), MAX_DELTA_SECONDS)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_beats_fresh(self):
        d = run("max-age=1000, no-store", shared=False, age=1)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_request_no_store_beats_fresh(self):
        d = run("max-age=1000", shared=False, age=1, req_header="no-store")
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate(self):
        d = run("max-age=1, stale-while-revalidate=100, no-store", shared=False, age=5)
        self.assertEqual(d.action, ACTION_BYPASS)

    def test_no_store_beats_stale_while_revalidate_for_shared(self):
        d = run("s-maxage=1, stale-while-revalidate=100, no-store", shared=True, age=5)
        self.assertEqual(d.action, ACTION_BYPASS)


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_serve_stale_inside_window(self):
        d = run("max-age=10, stale-while-revalidate=30", shared=False, age=20)
        self.assertEqual(d.action, ACTION_SERVE_STALE)
        self.assertEqual(d.freshness_lifetime, 10)

    def test_window_end_is_revalidate(self):
        d = run("max-age=10, stale-while-revalidate=30", shared=False, age=40)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_no_window_means_revalidate(self):
        d = run("max-age=10", shared=False, age=11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_malformed_stale_while_revalidate_gives_no_window(self):
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-1")
        self.assertIn("stale-while-revalidate", cc.malformed)
        d = run("max-age=10, stale-while-revalidate=-1", shared=False, age=11)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_no_cache_disables_stale_while_revalidate(self):
        d = run("max-age=10, stale-while-revalidate=30, no-cache", shared=False, age=20)
        self.assertEqual(d.action, ACTION_REVALIDATE)

    def test_fresh_response_is_store_fresh_not_serve_stale(self):
        d = run("max-age=10, stale-while-revalidate=30", shared=False, age=5)
        self.assertEqual(d.action, ACTION_STORE_FRESH)


class TestSharedVersusPrivate(unittest.TestCase):
    def test_private_response_bypassed_by_shared_cache(self):
        self.assertEqual(run("max-age=100, private", shared=True, age=1).action, ACTION_BYPASS)

    def test_private_response_stored_by_private_cache(self):
        self.assertEqual(run("max-age=100, private", shared=False, age=1).action, ACTION_STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self):
        self.assertEqual(run("max-age=100, public", shared=True, age=1).action, ACTION_STORE_FRESH)

    def test_request_no_cache_forces_revalidate(self):
        self.assertEqual(run("max-age=100", shared=True, age=1, req_header="no-cache").action, ACTION_REVALIDATE)

    def test_request_max_age_exceeded_forces_revalidate(self):
        self.assertEqual(run("max-age=100", shared=True, age=50, req_header="max-age=10").action, ACTION_REVALIDATE)

    def test_malformed_request_max_age_forces_revalidate(self):
        self.assertEqual(run("max-age=100", shared=True, age=1, req_header="max-age=x").action, ACTION_REVALIDATE)

    def test_no_explicit_lifetime_is_revalidate(self):
        d = run("", shared=True, age=0)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.freshness_lifetime, 0)


class TestAge(unittest.TestCase):
    def test_age_header_counts_towards_current_age(self):
        d = run("max-age=10", shared=False, age=5, age_header=8)
        self.assertEqual(d.action, ACTION_REVALIDATE)
        self.assertEqual(d.current_age, 13)

    def test_current_age_uses_apparent_age_when_larger(self):
        age = current_age(age_header=0, request_time=100, response_time=100, now=100, date=40)
        self.assertEqual(age, 60)

    def test_current_age_never_negative(self):
        age = current_age(age_header=0, request_time=0, response_time=0, now=0, date=50)
        self.assertEqual(age, 0)

    def test_current_age_includes_resident_time(self):
        age = current_age(age_header=5, request_time=0, response_time=0, now=7)
        self.assertEqual(age, 12)


if __name__ == "__main__":
    unittest.main()
