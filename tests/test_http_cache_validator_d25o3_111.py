import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o3_111 as cv
from repo_ready.http_cache_validator_d25o3_111 import (
    ACTIONS,
    CacheDirectives,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cv.__all__:
            self.assertTrue(hasattr(cv, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_blank_give_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheDirectives())
        self.assertEqual(parse_cache_control(""), CacheDirectives())
        self.assertEqual(parse_cache_control(" , ,"), CacheDirectives())

    def test_max_age_and_s_maxage(self) -> None:
        d = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual((d.max_age, d.s_maxage), (60, 120))
        self.assertEqual(d.malformed, ())

    def test_case_insensitive_names(self) -> None:
        d = parse_cache_control("MAX-AGE=10, No-Store, PUBLIC")
        self.assertEqual(d.max_age, 10)
        self.assertTrue(d.no_store)
        self.assertTrue(d.public)

    def test_all_flags(self) -> None:
        d = parse_cache_control(
            "no-cache, no-store, no-transform, must-revalidate, proxy-revalidate, only-if-cached, immutable, private, public"
        )
        self.assertEqual(
            (d.no_cache, d.no_store, d.no_transform, d.must_revalidate, d.proxy_revalidate),
            (True, True, True, True, True),
        )
        self.assertEqual((d.only_if_cached, d.immutable, d.private, d.public), (True, True, True, True))
        self.assertEqual(d.malformed, ())

    def test_stale_directives(self) -> None:
        d = parse_cache_control("max-age=0, stale-while-revalidate=30, stale-if-error=300")
        self.assertEqual((d.max_age, d.stale_while_revalidate, d.stale_if_error), (0, 30, 300))

    def test_field_name_argument_on_private_and_no_cache(self) -> None:
        d = parse_cache_control('private="Set-Cookie", no-cache="Authorization"')
        self.assertTrue(d.private)
        self.assertTrue(d.no_cache)
        self.assertEqual(d.malformed, ())

    def test_quoted_delta_seconds_are_malformed(self) -> None:
        d = parse_cache_control('max-age="30"')
        self.assertIsNone(d.max_age)
        self.assertEqual(len(d.malformed), 1)

    def test_quoted_comma_does_not_split(self) -> None:
        d = parse_cache_control('no-cache="a,max-age=5", max-age=7')
        self.assertTrue(d.no_cache)
        self.assertEqual(d.max_age, 7)
        self.assertEqual(d.malformed, ())

    def test_unknown_directive_ignored(self) -> None:
        d = parse_cache_control("community=\"UCI\", max-age=5")
        self.assertEqual(d.max_age, 5)
        self.assertEqual(d.malformed, ())

    def test_delta_value_clamped(self) -> None:
        d = parse_cache_control("max-age=99999999999999")
        self.assertEqual(d.max_age, 2147483648)

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("s-maxage=0").s_maxage, 0)

    def test_negative_delta_is_malformed_not_raised(self) -> None:
        d = parse_cache_control("max-age=-5, s-maxage=10")
        self.assertIsNone(d.max_age)
        self.assertEqual(d.s_maxage, 10)
        self.assertEqual(len(d.malformed), 1)
        self.assertIn("max-age", d.malformed[0])

    def test_non_integer_delta_is_malformed(self) -> None:
        for header in ["max-age=1.5", "max-age=abc", "max-age=", "max-age", "stale-while-revalidate=+3", "s-maxage=1e3"]:
            with self.subTest(header=header):
                d = parse_cache_control(header)
                delta = (d.max_age, d.s_maxage, d.stale_while_revalidate, d.stale_if_error)
                self.assertEqual(delta, (None, None, None, None))
                self.assertEqual(len(d.malformed), 1)

    def test_flag_with_argument_is_malformed(self) -> None:
        d = parse_cache_control("no-store=yes")
        self.assertFalse(d.no_store)
        self.assertEqual(len(d.malformed), 1)

    def test_conflicting_duplicate_delta_is_malformed(self) -> None:
        d = parse_cache_control("max-age=5, max-age=9")
        self.assertEqual(d.max_age, 5)
        self.assertEqual(len(d.malformed), 1)

    def test_repeated_identical_delta_is_fine(self) -> None:
        d = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(d.max_age, 5)
        self.assertEqual(d.malformed, ())

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(5)  # type: ignore[arg-type]

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            CacheDirectives().max_age = 1  # type: ignore[misc]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        self.assertEqual(parse_age(" 0 "), 0)

    def test_absent_or_blank(self) -> None:
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age(""))

    def test_negative_and_malformed_give_none(self) -> None:
        for value in ["-1", "+1", "1.0", "ten", "1 2"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_clamped(self) -> None:
        self.assertEqual(parse_age("9999999999"), 2147483648)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(3)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        d = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(d, shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        d = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(d, shared=False), 60)

    def test_max_age_used_when_no_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("max-age=60"), shared=True), 60)

    def test_no_freshness_directive_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheDirectives(), shared=True), 0)

    def test_s_maxage_zero_in_shared_cache(self) -> None:
        d = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(d, shared=True), 0)

    def test_bad_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime({}, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheDirectives(), shared=1)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_no_age_header_uses_resident_time(self) -> None:
        # received at 1000, Date 1000, now 1030 -> age 30
        self.assertEqual(current_age(None, 1000, 1000, 1030), 30)

    def test_age_header_adds_to_resident_time(self) -> None:
        # Age 50 header, apparent age 0, resident 10 -> 60
        self.assertEqual(current_age(50, 1000, 1000, 1010), 60)

    def test_apparent_age_from_date_skew(self) -> None:
        # Date 900 received 1000 -> apparent 100; Age 20 -> corrected 100; now 1005 -> 105
        self.assertEqual(current_age(20, 900, 1000, 1005), 105)

    def test_future_date_never_reduces_age(self) -> None:
        self.assertEqual(current_age(None, 2000, 1000, 1000), 0)

    def test_now_before_response_time_raises(self) -> None:
        with self.assertRaises(ValueError):
            current_age(None, 1000, 1000, 999)

    def test_negative_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            current_age(-1, 1000, 1000, 1000)
        with self.assertRaises(ValueError):
            current_age(None, -1, 0, 0)

    def test_wrong_types_raise(self) -> None:
        with self.assertRaises(TypeError):
            current_age(None, 1.5, 1000, 1000)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(True, 1000, 1000, 1000)  # type: ignore[arg-type]


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        d = decide(parse_cache_control("max-age=60"), age=10)
        self.assertEqual(d.action, "store_fresh")

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        d = decide(parse_cache_control("max-age=60"), age=60)
        self.assertEqual(d.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=5, s-maxage=100")
        self.assertEqual(decide(response, age=50, shared=True).action, "store_fresh")
        self.assertEqual(decide(response, age=50, shared=False).action, "revalidate")

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, s-maxage=600")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, "bypass")

    def test_no_store_in_request_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(response, age=0, request=request).action, "bypass")

    def test_private_bypassed_only_by_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=600")
        self.assertEqual(decide(response, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(response, age=0, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(response, age=1).action, "revalidate")

    def test_request_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, age=1, request=request).action, "revalidate")

    def test_request_max_age_smaller_than_age_revalidates(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(response, age=30, request=parse_cache_control("max-age=10")).action, "revalidate")
        self.assertEqual(decide(response, age=5, request=parse_cache_control("max-age=10")).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=70).action, "serve_stale")
        self.assertEqual(decide(response, age=90).action, "serve_stale")

    def test_stale_while_revalidate_window_boundary(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=91).action, "revalidate")

    def test_stale_without_swr_revalidates(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60"), age=61).action, "revalidate")

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70).action, "revalidate")

    def test_proxy_revalidate_only_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, age=70, shared=True).action, "revalidate")
        self.assertEqual(decide(response, age=70, shared=False).action, "serve_stale")

    def test_malformed_max_age_is_not_a_lifetime(self) -> None:
        d = decide(parse_cache_control("max-age=-5"), age=0)
        self.assertEqual(d.action, "revalidate")

    def test_decision_has_reason(self) -> None:
        d = decide(parse_cache_control("max-age=60"), age=1)
        self.assertTrue(d.reason)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decide({}, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(CacheDirectives(), age=-1)
        with self.assertRaises(TypeError):
            decide(CacheDirectives(), age=0, request={})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
