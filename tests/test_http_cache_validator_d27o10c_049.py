import unittest

from repo_ready.http_cache_validator_d27o10c_049 import (
    AGE_LIMIT,
    CacheControl,
    current_age,
    decide_action,
    evaluate,
    freshness_lifetime,
    parse_age_header,
    parse_cache_control,
)


def _eval(**kwargs):
    base = dict(
        request_cache_control=None,
        response_cache_control=None,
        shared=True,
        request_time=0,
        response_time=0,
        now=0,
        date=None,
        age_header=None,
    )
    base.update(kwargs)
    return evaluate(**base)


class TestParseDirectives(unittest.TestCase):
    def test_all_directives_parsed_case_insensitively(self):
        cc = parse_cache_control(
            "MAX-AGE=60, S-Maxage=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, Public, Must-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertEqual(cc.malformed, frozenset())

    def test_empty_and_none_headers(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_value_is_unquoted(self):
        self.assertEqual(parse_cache_control('max-age="42"').max_age, 42)

    def test_quoted_field_name_argument_does_not_split_on_comma(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=5')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 5)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, extension")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, frozenset())

    def test_values_above_limit_clamped(self):
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, AGE_LIMIT)
        self.assertEqual(AGE_LIMIT, 2**31)
        self.assertEqual(parse_cache_control("s-maxage=2147483648").s_maxage, 2**31)

    def test_value_at_limit_kept(self):
        self.assertEqual(parse_cache_control("max-age=2147483647").max_age, 2**31 - 1)


class TestSMaxAgeOverride(unittest.TestCase):
    def test_shared_cache_uses_s_maxage_over_max_age(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=True), 100)

    def test_private_cache_ignores_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_private_cache_ignores_malformed_s_maxage(self):
        cc = parse_cache_control("max-age=10, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)

    def test_shared_s_maxage_zero_overrides_max_age(self):
        cc = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_s_maxage_clamped_in_lifetime(self):
        cc = parse_cache_control("s-maxage=9999999999")
        self.assertEqual(freshness_lifetime(cc, shared=True), AGE_LIMIT)

    def test_evaluate_shared_vs_private_action(self):
        resp = "max-age=10, s-maxage=100"
        shared = _eval(response_cache_control=resp, shared=True, now=50)
        private = _eval(response_cache_control=resp, shared=False, now=50)
        self.assertEqual(shared.action, "store_fresh")
        self.assertEqual(shared.freshness_lifetime, 100)
        self.assertEqual(private.action, "revalidate")
        self.assertEqual(private.freshness_lifetime, 10)


class TestNoStorePrecedence(unittest.TestCase):
    def test_response_no_store_bypasses_even_when_fresh(self):
        d = _eval(response_cache_control="no-store, max-age=100", now=1)
        self.assertEqual(d.action, "bypass")

    def test_request_no_store_bypasses_even_when_fresh(self):
        d = _eval(request_cache_control="no-store", response_cache_control="max-age=100", now=1)
        self.assertEqual(d.action, "bypass")

    def test_no_store_beats_stale_while_revalidate(self):
        d = _eval(
            response_cache_control="no-store, max-age=10, stale-while-revalidate=100",
            now=20,
        )
        self.assertEqual(d.action, "bypass")

    def test_no_store_beats_private_cache_rules(self):
        d = _eval(response_cache_control="no-store, max-age=100", shared=False, now=1)
        self.assertEqual(d.action, "bypass")

    def test_shared_cache_bypasses_private_response(self):
        d = _eval(response_cache_control="private, max-age=100", shared=True, now=1)
        self.assertEqual(d.action, "bypass")
        d = _eval(response_cache_control="private, max-age=100", shared=False, now=1)
        self.assertEqual(d.action, "store_fresh")


class TestStaleWhileRevalidate(unittest.TestCase):
    def test_stale_within_window_serves_stale(self):
        d = _eval(response_cache_control="max-age=10, stale-while-revalidate=30", now=35)
        self.assertEqual(d.action, "serve_stale")

    def test_stale_window_boundary_inclusive(self):
        d = _eval(response_cache_control="max-age=10, stale-while-revalidate=30", now=40)
        self.assertEqual(d.action, "serve_stale")

    def test_stale_beyond_window_revalidates(self):
        d = _eval(response_cache_control="max-age=10, stale-while-revalidate=30", now=41)
        self.assertEqual(d.action, "revalidate")

    def test_no_window_directive_revalidates(self):
        d = _eval(response_cache_control="max-age=10", now=11)
        self.assertEqual(d.action, "revalidate")

    def test_fresh_response_is_store_fresh_not_stale(self):
        d = _eval(response_cache_control="max-age=10, stale-while-revalidate=30", now=5)
        self.assertEqual(d.action, "store_fresh")

    def test_window_applies_to_shared_s_maxage(self):
        d = _eval(
            response_cache_control="max-age=1000, s-maxage=10, stale-while-revalidate=5",
            shared=True,
            now=12,
        )
        self.assertEqual(d.action, "serve_stale")

    def test_no_cache_disables_stale_while_revalidate(self):
        d = _eval(response_cache_control="no-cache, max-age=10, stale-while-revalidate=30", now=12)
        self.assertEqual(d.action, "revalidate")

    def test_malformed_swr_grants_no_window(self):
        d = _eval(response_cache_control='max-age=10, stale-while-revalidate="-5"', now=11)
        self.assertEqual(d.action, "revalidate")


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_malformed_and_stale(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_non_integer_max_age_is_malformed(self):
        for raw in ("max-age=abc", "max-age=1.5", "max-age=1e3", "max-age=0x10", "max-age=+5"):
            with self.subTest(raw=raw):
                cc = parse_cache_control(raw)
                self.assertIsNone(cc.max_age)
                self.assertIn("max-age", cc.malformed)

    def test_missing_value_is_malformed(self):
        cc = parse_cache_control("max-age")
        self.assertIn("max-age", cc.malformed)
        cc = parse_cache_control("max-age=")
        self.assertIn("max-age", cc.malformed)

    def test_quoted_digits_are_valid_but_quoted_junk_is_not(self):
        self.assertEqual(parse_cache_control('max-age="7"').max_age, 7)
        self.assertIn("max-age", parse_cache_control('max-age="7x"').malformed)
        self.assertIn("max-age", parse_cache_control('max-age="7').malformed)
        self.assertIn("max-age", parse_cache_control('max-age=7"').malformed)

    def test_malformed_max_age_makes_response_stale(self):
        d = _eval(response_cache_control="max-age=-5", now=0)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age_in_shared(self):
        cc = parse_cache_control("max-age=100, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        d = _eval(response_cache_control="max-age=100, s-maxage=abc", shared=True, now=1)
        self.assertEqual(d.action, "revalidate")
        self.assertEqual(d.freshness_lifetime, 0)

    def test_malformed_s_maxage_falls_back_to_max_age_in_private(self):
        cc = parse_cache_control("max-age=100, s-maxage=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_conflicting_repeated_age_directive_is_malformed(self):
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_identical_repeated_age_directive_is_fine(self):
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, frozenset())

    def test_request_malformed_max_age_forces_revalidate(self):
        d = _eval(
            request_cache_control="max-age=-1",
            response_cache_control="max-age=100",
            now=1,
        )
        self.assertEqual(d.action, "revalidate")

    def test_malformed_age_header_counts_as_zero(self):
        self.assertEqual(parse_age_header("-3"), 0)
        self.assertEqual(parse_age_header("nope"), 0)
        self.assertEqual(parse_age_header(None), 0)
        self.assertEqual(parse_age_header("12"), 12)
        self.assertEqual(parse_age_header("99999999999"), AGE_LIMIT)

    def test_non_string_header_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_cache_control(123)  # type: ignore[arg-type]


class TestFreshnessAndAge(unittest.TestCase):
    def test_no_directives_means_zero_lifetime(self):
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_without_date_or_age_header(self):
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=7), 7
        )

    def test_current_age_uses_date_apparent_age(self):
        # Origin Date was 100s before response arrived; resident 5s.
        self.assertEqual(
            current_age(request_time=0, response_time=100, now=105, date=0), 105
        )

    def test_current_age_uses_age_header_when_larger(self):
        self.assertEqual(
            current_age(request_time=0, response_time=0, now=10, date=0, age_value=50), 60
        )

    def test_current_age_never_negative(self):
        self.assertEqual(current_age(request_time=0, response_time=0, now=-10), 0)

    def test_fresh_boundary_is_stale_at_exact_lifetime(self):
        self.assertEqual(_eval(response_cache_control="max-age=10", now=9).action, "store_fresh")
        self.assertEqual(_eval(response_cache_control="max-age=10", now=10).action, "revalidate")


class TestDecisionRules(unittest.TestCase):
    def test_response_no_cache_revalidates_even_when_fresh(self):
        d = _eval(response_cache_control="no-cache, max-age=100", now=1)
        self.assertEqual(d.action, "revalidate")

    def test_request_no_cache_revalidates_fresh_response(self):
        d = _eval(request_cache_control="no-cache", response_cache_control="max-age=100", now=1)
        self.assertEqual(d.action, "revalidate")

    def test_immutable_fresh_response_survives_request_no_cache(self):
        d = _eval(
            request_cache_control="no-cache",
            response_cache_control="max-age=100, immutable",
            now=1,
        )
        self.assertEqual(d.action, "store_fresh")

    def test_request_max_age_exceeded_revalidates(self):
        d = _eval(request_cache_control="max-age=5", response_cache_control="max-age=100", now=6)
        self.assertEqual(d.action, "revalidate")

    def test_request_max_age_satisfied_stores_fresh(self):
        d = _eval(request_cache_control="max-age=5", response_cache_control="max-age=100", now=5)
        self.assertEqual(d.action, "store_fresh")

    def test_decide_action_direct(self):
        self.assertEqual(
            decide_action(
                request=CacheControl(),
                response=CacheControl(),
                shared=True,
                current_age=0,
                lifetime=0,
            ),
            "revalidate",
        )


if __name__ == "__main__":
    unittest.main()
