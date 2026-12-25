import unittest

from repo_ready import http_cache_validator_d25o3_059 as mod
from repo_ready.http_cache_validator_d25o3_059 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "serve_stale", "revalidate", "bypass"))


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        control = parse_cache_control("Max-Age=60, NO-STORE, S-MaxAge=120, Public, IMMUTABLE")
        self.assertEqual(control.max_age, 60)
        self.assertEqual(control.s_maxage, 120)
        self.assertTrue(control.no_store)
        self.assertTrue(control.public)
        self.assertTrue(control.immutable)
        self.assertFalse(control.private)

    def test_all_named_directives(self) -> None:
        control = parse_cache_control("max-age=1, s-maxage=2, stale-while-revalidate=3, no-cache, no-store, must-revalidate, proxy-revalidate, private, immutable")
        self.assertEqual((control.max_age, control.s_maxage, control.stale_while_revalidate), (1, 2, 3))
        self.assertTrue(control.no_cache and control.no_store and control.must_revalidate)
        self.assertTrue(control.proxy_revalidate and control.private and control.immutable)
        self.assertEqual(control.invalid, ())

    def test_quoted_field_lists(self) -> None:
        control = parse_cache_control('no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertFalse(control.no_cache)
        self.assertEqual(control.no_cache_fields, ("set-cookie", "x-token"))
        self.assertFalse(control.private)
        self.assertEqual(control.private_fields, ("authorization",))

    def test_unknown_directives_ignored(self) -> None:
        control = parse_cache_control("community=\"UCI\", max-age=5")
        self.assertEqual(control.max_age, 5)
        self.assertEqual(control.invalid, ())

    def test_malformed_negative_age_is_ignored(self) -> None:
        control = parse_cache_control("max-age=-1, s-maxage=-5")
        self.assertIsNone(control.max_age)
        self.assertIsNone(control.s_maxage)
        self.assertEqual(control.invalid, ("max-age", "s-maxage"))

    def test_malformed_non_integer_age_is_ignored(self) -> None:
        for value in ["abc", "1.5", "+5", "", '"10"', "1e3"]:
            with self.subTest(value=value):
                control = parse_cache_control(f"max-age={value}")
                self.assertIsNone(control.max_age)
                self.assertEqual(control.invalid, ("max-age",))

    def test_age_without_value_is_invalid(self) -> None:
        control = parse_cache_control("max-age")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age",))

    def test_flag_with_value_is_invalid(self) -> None:
        control = parse_cache_control("no-store=yes")
        self.assertFalse(control.no_store)
        self.assertEqual(control.invalid, ("no-store",))

    def test_conflicting_duplicate_ages_are_invalid(self) -> None:
        control = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(control.max_age)
        self.assertEqual(control.invalid, ("max-age",))

    def test_identical_duplicate_ages_are_accepted(self) -> None:
        control = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(control.max_age, 10)
        self.assertEqual(control.invalid, ())

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestParseAge(unittest.TestCase):
    def test_valid(self) -> None:
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_invalid_returns_none(self) -> None:
        for value in [None, "", "-1", "2.5", "x", "+3"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_prefers_s_maxage(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(control, shared=True), 600)
        self.assertEqual(freshness_lifetime(control, shared=False), 60)

    def test_s_maxage_zero_overrides_max_age(self) -> None:
        control = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(control, shared=True), 0)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl()), 0)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime("max-age=1")  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_added(self) -> None:
        self.assertEqual(current_age(100, 100, 130, date=100), 30.0)

    def test_apparent_age_from_date_skew(self) -> None:
        # Origin Date is 20 seconds behind the response time.
        self.assertEqual(current_age(100, 100, 100, date=80), 20.0)

    def test_age_header_and_delay(self) -> None:
        # corrected age value = 5 + 2 second delay = 7, larger than apparent age 0.
        self.assertEqual(current_age(100, 102, 102, date=102, age_value=5), 7.0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            current_age(100, 99, 120)
        with self.assertRaises(ValueError):
            current_age(100, 100, 99)
        with self.assertRaises(ValueError):
            current_age(100, 100, 100, age_value=-1)
        with self.assertRaises(ValueError):
            current_age(float("nan"), 100, 100)
        with self.assertRaises(TypeError):
            current_age(True, 100, 100)
        with self.assertRaises(TypeError):
            current_age(100, 100, 100, age_value=1.5)  # type: ignore[arg-type]


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_is_store_fresh(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), 10)
        self.assertEqual((decision.action, decision.freshness_lifetime, decision.current_age), ("store_fresh", 60, 10.0))

    def test_boundary_age_equal_lifetime_is_stale(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=60"), 60)
        self.assertEqual(decision.action, "revalidate")

    def test_no_freshness_info_revalidates(self) -> None:
        decision = decide_cache_action(CacheControl(), 0)
        self.assertEqual(decision.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        control = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(decide_cache_action(control, 50, shared=True).action, "store_fresh")
        self.assertEqual(decide_cache_action(control, 50, shared=False).action, "revalidate")

    def test_no_store_precedence(self) -> None:
        control = parse_cache_control("no-store, max-age=100")
        self.assertEqual(decide_cache_action(control, 0).action, "bypass")
        self.assertEqual(decide_cache_action(control, 0, shared=True).action, "bypass")

    def test_request_no_store_wins(self) -> None:
        response = parse_cache_control("max-age=100")
        request = parse_cache_control("no-store")
        self.assertEqual(decide_cache_action(response, 1, request=request).action, "bypass")

    def test_private_bypassed_in_shared_only(self) -> None:
        control = parse_cache_control("private, max-age=100")
        self.assertEqual(decide_cache_action(control, 1, shared=True).action, "bypass")
        self.assertEqual(decide_cache_action(control, 1, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        decision = decide_cache_action(parse_cache_control("no-cache, max-age=100"), 1)
        self.assertEqual((decision.action, decision.reason), ("revalidate", "no-cache"))

    def test_request_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=100")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide_cache_action(response, 1, request=request).action, "revalidate")

    def test_request_max_age_limits_freshness(self) -> None:
        response = parse_cache_control("max-age=100")
        request = parse_cache_control("max-age=5")
        self.assertEqual(decide_cache_action(response, 4, request=request).action, "store_fresh")
        self.assertEqual(decide_cache_action(response, 6, request=request).action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        control = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(control, 39).action, "serve_stale")
        self.assertEqual(decide_cache_action(control, 40).action, "revalidate")

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        control = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide_cache_action(control, 20).action, "revalidate")

    def test_proxy_revalidate_blocks_stale_only_in_shared(self) -> None:
        control = parse_cache_control("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide_cache_action(control, 20, shared=True).action, "revalidate")
        self.assertEqual(decide_cache_action(control, 20, shared=False).action, "serve_stale")

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            decide_cache_action("max-age=1", 1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide_cache_action(CacheControl(), "1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide_cache_action(CacheControl(), -1)
        with self.assertRaises(ValueError):
            decide_cache_action(CacheControl(), float("inf"))
        with self.assertRaises(TypeError):
            decide_cache_action(CacheControl(), 1, request="no-store")  # type: ignore[arg-type]


class TestMalformedEndToEnd(unittest.TestCase):
    def test_malformed_max_age_does_not_store_fresh(self) -> None:
        decision = decide_cache_action(parse_cache_control("max-age=-30"), 0)
        self.assertEqual(decision.action, "revalidate")
        self.assertEqual(decision.freshness_lifetime, 0)


if __name__ == "__main__":
    unittest.main()
