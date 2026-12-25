import unittest
from dataclasses import FrozenInstanceError

from repo_ready import http_cache_validator_d25o2_111 as mod
from repo_ready.http_cache_validator_d25o2_111 import (
    ACTIONS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParse(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions_constant(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_none_and_empty(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_case_insensitive_directives(self) -> None:
        cc = parse_cache_control("Max-Age=60, NO-STORE, Public, IMMUTABLE")
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)
        self.assertTrue(cc.immutable)
        self.assertFalse(cc.private)
        self.assertEqual(cc.warnings, ())

    def test_all_named_directives(self) -> None:
        cc = parse_cache_control("s-maxage=10, stale-while-revalidate=30, no-cache, private, no-transform")
        self.assertEqual(cc.s_maxage, 10)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_transform)

    def test_field_arguments(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-A", private="Authorization"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-a"))
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("authorization",))

    def test_quoted_delta_seconds(self) -> None:
        self.assertEqual(parse_cache_control('max-age="120"').max_age, 120)

    def test_negative_age_is_ignored_with_warning(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(len(cc.warnings), 1)

    def test_non_integer_age_is_ignored_with_warning(self) -> None:
        for header in ("max-age=1.5", "max-age=abc", "max-age=", "max-age", "s-maxage=+5", "max-age=1e3"):
            with self.subTest(header=header):
                cc = parse_cache_control(header)
                self.assertIsNone(cc.max_age)
                self.assertEqual(len(cc.warnings), 1)

    def test_conflicting_repeated_age_is_dropped(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=9")
        self.assertIsNone(cc.max_age)
        self.assertTrue(cc.warnings)

    def test_repeated_identical_age_is_kept(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=5")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.warnings, ())

    def test_unknown_and_malformed_directives_warn(self) -> None:
        cc = parse_cache_control("bogus, no-store=yes,@@, max-age=3")
        self.assertTrue(cc.no_store is False)
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(len(cc.warnings), 3)

    def test_non_string_header_raises(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(b"max-age=1")  # type: ignore[arg-type]

    def test_records_are_frozen(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            parse_cache_control("").max_age = 1  # type: ignore[misc]


class TestLifetimeAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_s_maxage_alone_for_private_cache_is_ignored(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("s-maxage=10"), shared=False), 0)

    def test_s_maxage_zero_overrides_max_age(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_directive_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_lifetime_rejects_wrong_type(self) -> None:
        with self.assertRaises(TypeError):
            freshness_lifetime({"max-age": 1}, shared=True)  # type: ignore[arg-type]

    def test_age_simple_resident_time(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_uses_date_and_age_header(self) -> None:
        # Apparent age 5 (response 105 - date 100), corrected Age 7 + 2 transit = 9.
        self.assertEqual(
            current_age(request_time=103, response_time=105, now=110, date=100, age_value=7),
            9 + 5,
        )

    def test_age_never_negative_from_date(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=200), 0)

    def test_age_rejects_bad_clock_values(self) -> None:
        with self.assertRaises(ValueError):
            current_age(request_time=10, response_time=5, now=20)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=10, now=5)
        with self.assertRaises(ValueError):
            current_age(request_time=-1, response_time=0, now=0)
        with self.assertRaises(TypeError):
            current_age(request_time=0, response_time=0, now=0, age_value=True)
        with self.assertRaises(ValueError):
            current_age(request_time=0, response_time=0, now=0, age_value=-3)


class TestDecide(unittest.TestCase):
    NONE = CacheControl()

    def test_fresh_stores(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=60"), shared=False, current_age=10)
        self.assertEqual((d.action, d.freshness_lifetime, d.current_age), ("store_fresh", 60, 10))

    def test_boundary_age_equal_to_lifetime_is_stale(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=60"), shared=False, current_age=60)
        self.assertEqual(d.action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=100, s-maxage=5")
        self.assertEqual(decide(self.NONE, response, shared=True, current_age=10).action, "revalidate")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=10).action, "store_fresh")

    def test_request_max_age_lowers_limit(self) -> None:
        d = decide(parse_cache_control("max-age=5"), parse_cache_control("max-age=60"), shared=False, current_age=10)
        self.assertEqual(d.action, "revalidate")

    def test_no_store_precedence_on_request_and_response(self) -> None:
        response = parse_cache_control("max-age=60, no-store")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=0).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(request, parse_cache_control("max-age=60"), shared=True, current_age=0).action, "bypass")

    def test_private_bypasses_shared_only(self) -> None:
        response = parse_cache_control("max-age=60, private")
        self.assertEqual(decide(self.NONE, response, shared=True, current_age=0).action, "bypass")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=0).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=60, no-cache")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=0).action, "revalidate")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(request, parse_cache_control("max-age=60"), shared=False, current_age=0).action, "revalidate")

    def test_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide(self.NONE, response, shared=False, current_age=35)
        self.assertEqual((d.action, d.reason), ("serve_stale", "stale-while-revalidate"))

    def test_stale_while_revalidate_boundary(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=40).action, "serve_stale")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=41).action, "revalidate")

    def test_must_revalidate_blocks_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=15).action, "revalidate")

    def test_proxy_revalidate_blocks_only_shared(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(self.NONE, response, shared=True, current_age=15).action, "revalidate")
        self.assertEqual(decide(self.NONE, response, shared=False, current_age=15).action, "serve_stale")

    def test_stale_without_swr_revalidates(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=10"), shared=True, current_age=11)
        self.assertEqual((d.action, d.reason), ("revalidate", "stale"))

    def test_malformed_age_falls_back_to_zero_lifetime(self) -> None:
        d = decide(self.NONE, parse_cache_control("max-age=-5"), shared=False, current_age=0)
        self.assertEqual(d.action, "revalidate")

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            decide(None, self.NONE, shared=False, current_age=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(self.NONE, self.NONE, shared=1, current_age=0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(self.NONE, self.NONE, shared=False, current_age=-1)


if __name__ == "__main__":
    unittest.main()
