import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o6b_099 as cache
from repo_ready.http_cache_validator_d25o6b_099 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in cache.__all__:
            self.assertTrue(hasattr(cache, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParseDirectives(unittest.TestCase):
    def test_none_and_empty_have_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("Max-Age=60, NO-STORE, Public")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertFalse(cc.private)

    def test_all_known_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=1, s-maxage=2, stale-while-revalidate=3, stale-if-error=4, min-fresh=5, "
            "no-cache, no-store, no-transform, must-revalidate, proxy-revalidate, "
            "private, immutable, only-if-cached"
        )
        self.assertEqual(
            (cc.max_age, cc.s_maxage, cc.stale_while_revalidate, cc.stale_if_error, cc.min_fresh),
            (1, 2, 3, 4, 5),
        )
        for flag in (
            "no_cache",
            "no_store",
            "no_transform",
            "must_revalidate",
            "proxy_revalidate",
            "private",
            "immutable",
            "only_if_cached",
        ):
            with self.subTest(flag=flag):
                self.assertTrue(getattr(cc, flag))
        self.assertFalse(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=abc, foo, max-age=9")
        self.assertEqual(cc, CacheControl(max_age=9))

    def test_repeated_identical_value_is_accepted(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_repeated_conflicting_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]

    def test_record_is_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("no-store").no_store = False  # type: ignore[misc]


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_max_age_is_invalid(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_non_integer_values_are_invalid(self) -> None:
        for value in ["1.5", "abc", "", "10s", "+3", " 1 2"]:
            with self.subTest(value=value):
                cc = parse_cache_control(f"s-maxage={value}")
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.invalid, ("s-maxage",))

    def test_missing_value_is_invalid(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_invalid_does_not_crash_on_huge_value(self) -> None:
        cc = parse_cache_control("max-age=" + "9" * 40)
        self.assertEqual(cc.max_age, 10**40 - 1)

    def test_invalid_then_valid_stays_invalid(self) -> None:
        cc = parse_cache_control("max-age=x, max-age=5")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_parse_age_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_parse_age_malformed_returns_none(self) -> None:
        for value in [None, "", "-1", "1.0", "abc", "1e3", 5]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_for_private_cache(self) -> None:
        cc = parse_cache_control("max-age=100")
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=30")
        self.assertEqual(freshness_lifetime(cc, shared=True), 30)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_zero_is_honoured(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_expires_used_when_no_directive(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires_lifetime=50), 50)

    def test_negative_expires_clamped_to_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires_lifetime=-20), 0)

    def test_no_information_is_none(self) -> None:
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=True))

    def test_invalid_max_age_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=99")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 99)

    def test_invalid_s_maxage_means_stale_for_shared(self) -> None:
        cc = parse_cache_control("max-age=50, s-maxage=oops")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 50)

    def test_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime(None, shared=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheControl(), shared=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheControl(), shared=True, expires_lifetime=True)
        with self.assertRaises(TypeError):
            freshness_lifetime(CacheControl(), shared=True, expires_lifetime=1.5)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_simple_resident_age(self) -> None:
        # apparent age 10, corrected initial age 10, resident 10
        age = current_age(now=1020, date=1000, response_time=1010, request_time=1010)
        self.assertEqual(age, 20)

    def test_age_header_and_delay_corrected(self) -> None:
        # corrected age value = 5 + 2 = 7; apparent 10 -> initial 10; resident 10
        age = current_age(now=1020, date=1000, response_time=1010, request_time=1008, age=5)
        self.assertEqual(age, 20)

    def test_age_header_dominates_when_larger(self) -> None:
        # apparent 0 (date equals response time); corrected value 100 + 0 -> initial 100
        age = current_age(now=1005, date=1000, response_time=1000, request_time=1000, age=100)
        self.assertEqual(age, 105)

    def test_skewed_date_uses_zero_apparent_age(self) -> None:
        age = current_age(now=1000, date=2000, response_time=1000, request_time=1000)
        self.assertEqual(age, 0)

    def test_invalid_ordering_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=1000, date=1000, response_time=1001, request_time=1000)
        with self.assertRaises(ValueError):
            current_age(now=1000, date=1000, response_time=999, request_time=1000)

    def test_negative_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            current_age(now=10, date=-1, response_time=5, request_time=5)
        with self.assertRaises(ValueError):
            current_age(now=10, date=1, response_time=5, request_time=5, age=-2)

    def test_non_integer_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            current_age(now=10.0, date=1, response_time=5, request_time=5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            current_age(now=10, date=True, response_time=5, request_time=5)


class TestDecide(unittest.TestCase):
    def test_no_store_precedence_over_fresh(self) -> None:
        resp = parse_cache_control("max-age=100, no-store")
        d = decide(resp, shared=False, lifetime=100, age=1)
        self.assertEqual(d.action, "bypass")

    def test_no_store_in_request_wins(self) -> None:
        req = parse_cache_control("no-store")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(decide(resp, req, shared=True, lifetime=100, age=0).action, "bypass")

    def test_private_bypassed_only_in_shared_cache(self) -> None:
        resp = parse_cache_control("max-age=100, private")
        self.assertEqual(decide(resp, shared=True, lifetime=100, age=1).action, "bypass")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=1).action, "store_fresh")

    def test_fresh_response_stored(self) -> None:
        resp = parse_cache_control("max-age=100")
        d = decide(resp, shared=False, lifetime=100, age=99)
        self.assertEqual((d.action, d.reason), ("store_fresh", "fresh"))

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        resp = parse_cache_control("max-age=100")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=100).action, "revalidate")

    def test_no_cache_forces_revalidate(self) -> None:
        resp = parse_cache_control("max-age=100, no-cache")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=0).action, "revalidate")

    def test_request_max_age_limits_freshness(self) -> None:
        req = parse_cache_control("max-age=10")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(decide(resp, req, shared=False, lifetime=100, age=11).action, "revalidate")
        self.assertEqual(decide(resp, req, shared=False, lifetime=100, age=10).action, "store_fresh")

    def test_min_fresh_limits_freshness(self) -> None:
        req = parse_cache_control("min-fresh=20")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(decide(resp, req, shared=False, lifetime=100, age=81).action, "revalidate")
        self.assertEqual(decide(resp, req, shared=False, lifetime=100, age=79).action, "store_fresh")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        resp = parse_cache_control("max-age=100, stale-while-revalidate=30")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=130).action, "serve_stale")

    def test_stale_while_revalidate_boundary(self) -> None:
        resp = parse_cache_control("max-age=100, stale-while-revalidate=30")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=131).action, "revalidate")

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        resp = parse_cache_control("max-age=100, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=110).action, "revalidate")

    def test_proxy_revalidate_only_for_shared(self) -> None:
        resp = parse_cache_control("max-age=100, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(resp, shared=True, lifetime=100, age=110).action, "revalidate")
        self.assertEqual(decide(resp, shared=False, lifetime=100, age=110).action, "serve_stale")

    def test_only_if_cached_bypasses_stale(self) -> None:
        req = parse_cache_control("only-if-cached")
        resp = parse_cache_control("max-age=100")
        self.assertEqual(decide(resp, req, shared=False, lifetime=100, age=200).action, "bypass")

    def test_missing_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(CacheControl(), shared=True, lifetime=None, age=0).action, "revalidate")

    def test_s_maxage_drives_shared_decision(self) -> None:
        resp = parse_cache_control("max-age=500, s-maxage=10")
        life = freshness_lifetime(resp, shared=True)
        self.assertEqual(decide(resp, shared=True, lifetime=life, age=20).action, "revalidate")
        self.assertEqual(decide(resp, shared=False, lifetime=500, age=20).action, "store_fresh")

    def test_invalid_max_age_never_fresh(self) -> None:
        resp = parse_cache_control("max-age=abc")
        life = freshness_lifetime(resp, shared=False)
        self.assertEqual(decide(resp, shared=False, lifetime=life, age=0).action, "revalidate")

    def test_actions_are_known(self) -> None:
        resp = parse_cache_control("max-age=5")
        self.assertIn(decide(resp, shared=True, lifetime=5, age=9).action, ACTIONS)

    def test_bad_arguments(self) -> None:
        with self.assertRaises(TypeError):
            decide(None, shared=True, lifetime=1, age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(CacheControl(), shared=True, lifetime=1, age=-1)
        with self.assertRaises(ValueError):
            decide(CacheControl(), shared=True, lifetime=-1, age=0)
        with self.assertRaises(TypeError):
            decide(CacheControl(), shared="yes", lifetime=1, age=0)  # type: ignore[arg-type]
