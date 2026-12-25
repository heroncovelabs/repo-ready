import unittest

from repo_ready import http_cache_validator_d25o5_159 as mod
from repo_ready.http_cache_validator_d25o5_159 import (
    ACTIONS,
    CacheControl,
    CacheDecision,
    compute_current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestModuleSurface(unittest.TestCase):
    def test_exports(self) -> None:
        for name in mod.__all__:
            self.assertTrue(hasattr(mod, name), name)

    def test_actions(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))


class TestParsing(unittest.TestCase):
    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control("  ,  "), CacheControl())

    def test_case_insensitive_names(self) -> None:
        parsed = parse_cache_control("MAX-AGE=60, S-MaxAge=30, No-Cache, PRIVATE")
        self.assertEqual(parsed.max_age, 60)
        self.assertEqual(parsed.s_maxage, 30)
        self.assertTrue(parsed.has("no-cache"))
        self.assertTrue(parsed.has("private"))
        self.assertFalse(parsed.has("public"))

    def test_all_known_directives(self) -> None:
        parsed = parse_cache_control(
            "max-age=1, s-maxage=2, no-cache, no-store, stale-while-revalidate=3, immutable, public"
        )
        self.assertEqual((parsed.max_age, parsed.s_maxage, parsed.stale_while_revalidate), (1, 2, 3))
        self.assertEqual(parsed.flags, frozenset({"no-cache", "no-store", "immutable", "public"}))
        self.assertEqual(parsed.errors, ())

    def test_quoted_delta_value(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_zero_is_valid(self) -> None:
        self.assertEqual(parse_cache_control("max-age=0").max_age, 0)

    def test_extensions_kept(self) -> None:
        parsed = parse_cache_control('foo=bar, x, baz="q"')
        self.assertEqual(parsed.extensions, {"foo": "bar", "x": "", "baz": "q"})

    def test_repeated_equal_values_accepted(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=10")
        self.assertEqual(parsed.max_age, 10)
        self.assertEqual(parsed.errors, ())

    def test_conflicting_values_rejected(self) -> None:
        parsed = parse_cache_control("max-age=10, max-age=20")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.errors, ("max-age: conflicting values",))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_is_ignored(self) -> None:
        parsed = parse_cache_control("max-age=-1")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.errors, ("max-age: value must be a non-negative integer",))

    def test_fractional_and_signed_values_are_ignored(self) -> None:
        for header in ["max-age=1.5", "s-maxage=+5", "max-age=1e3", "max-age=abc", "max-age=", "max-age"]:
            with self.subTest(header=header):
                parsed = parse_cache_control(header)
                self.assertIsNone(parsed.max_age)
                self.assertIsNone(parsed.s_maxage)
                self.assertEqual(len(parsed.errors), 1)

    def test_valid_directives_survive_malformed_neighbours(self) -> None:
        parsed = parse_cache_control("max-age=-5, s-maxage=20, no-store=1, private")
        self.assertIsNone(parsed.max_age)
        self.assertEqual(parsed.s_maxage, 20)
        self.assertTrue(parsed.has("private"))
        self.assertEqual(len(parsed.errors), 2)

    def test_flag_with_value_is_error(self) -> None:
        parsed = parse_cache_control("no-store=yes")
        self.assertFalse(parsed.has("no-store"))
        self.assertEqual(parsed.errors, ("no-store: directive takes no value",))

    def test_invalid_name_is_error(self) -> None:
        parsed = parse_cache_control("max age=5, =3")
        self.assertEqual(parsed.max_age, None)
        self.assertEqual(len(parsed.errors), 2)

    def test_parse_age_malformed_is_zero(self) -> None:
        for value in ["-1", "1.5", "abc", "", "   ", "+3", "1e2"]:
            with self.subTest(value=value):
                self.assertEqual(parse_age(value), 0)

    def test_parse_age_valid(self) -> None:
        self.assertEqual(parse_age(None), 0)
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertEqual(parse_age("600"), 600)

    def test_parse_age_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_age(5)  # type: ignore[arg-type]


class TestCurrentAge(unittest.TestCase):
    def test_age_from_date_when_no_age_header(self) -> None:
        # Response dated 1000, received at 1030 (apparent age 30), request sent at 1025
        # (delay 5), now 1040: corrected initial age max(30, 5) = 30, resident 10 -> 40.
        age = compute_current_age(now=1040, request_time=1025, response_time=1030, date_value=1000)
        self.assertEqual(age, 40)

    def test_age_header_adds_response_delay(self) -> None:
        # Age header 100 plus delay 5 = 105 beats apparent age 30; resident 10 -> 115.
        age = compute_current_age(
            now=1040, request_time=1025, response_time=1030, date_value=1000, age_value=100
        )
        self.assertEqual(age, 115)

    def test_apparent_age_clamped_when_date_in_future(self) -> None:
        # Date later than response_time gives apparent age 0; delay 0; resident 5 -> 5.
        age = compute_current_age(now=105, request_time=100, response_time=100, date_value=500)
        self.assertEqual(age, 5)

    def test_zero_everything(self) -> None:
        self.assertEqual(compute_current_age(now=0, request_time=0, response_time=0, date_value=0), 0)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            compute_current_age(now=1.0, request_time=0, response_time=0, date_value=0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compute_current_age(now=5, request_time=0, response_time=0, date_value=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_current_age(now=5, request_time=0, response_time=0, date_value=-1)
        with self.assertRaises(ValueError):
            compute_current_age(now=5, request_time=0, response_time=0, date_value=0, age_value=-3)
        with self.assertRaises(ValueError):
            compute_current_age(now=5, request_time=4, response_time=3, date_value=0)
        with self.assertRaises(ValueError):
            compute_current_age(now=5, request_time=0, response_time=6, date_value=0)

    def test_private_and_no_cache_field_lists(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie", no-cache="Authorization"')
        self.assertTrue(parsed.has("private"))
        self.assertTrue(parsed.has("no-cache"))
        self.assertEqual(parsed.errors, ())


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=True), 10)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_alone(self) -> None:
        cc = parse_cache_control("s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_no_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestDecisions(unittest.TestCase):
    def test_fresh_within_lifetime(self) -> None:
        d = decide(parse_cache_control("max-age=60"), current_age=10)
        self.assertEqual(d, CacheDecision("store_fresh", 60, 10, "fresh"))

    def test_boundary_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60"), current_age=59).action, "store_fresh")
        self.assertEqual(decide(parse_cache_control("max-age=60"), current_age=60).action, "revalidate")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=10")
        self.assertEqual(decide(response, current_age=30, shared=True).action, "revalidate")
        self.assertEqual(decide(response, current_age=30, shared=False).action, "store_fresh")

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("max-age=100, no-store")
        self.assertEqual(decide(response, current_age=0).action, "bypass")
        request = parse_cache_control("no-store")
        d = decide(parse_cache_control("max-age=100"), current_age=0, request=request)
        self.assertEqual((d.action, d.reason), ("bypass", "no-store"))

    def test_no_store_beats_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=60, no-store")
        self.assertEqual(decide(response, current_age=20).action, "bypass")

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, private")
        self.assertEqual(decide(response, current_age=0, shared=True).action, "bypass")
        self.assertEqual(decide(response, current_age=0, shared=False).action, "store_fresh")

    def test_public_is_not_bypass(self) -> None:
        response = parse_cache_control("max-age=60, public")
        self.assertEqual(decide(response, current_age=1).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=60, no-cache")
        self.assertEqual(decide(response, current_age=0).action, "revalidate")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(parse_cache_control("max-age=60"), current_age=0, request=request).action, "revalidate")

    def test_stale_within_stale_while_revalidate_serves_stale(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        d = decide(response, current_age=20)
        self.assertEqual(d, CacheDecision("serve_stale", 10, 20, "stale-while-revalidate"))

    def test_stale_while_revalidate_boundary(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=30")
        self.assertEqual(decide(response, current_age=40).action, "serve_stale")
        d = decide(response, current_age=41)
        self.assertEqual(d, CacheDecision("revalidate", 10, 41, "stale"))

    def test_stale_without_swr_revalidates(self) -> None:
        d = decide(parse_cache_control("max-age=10"), current_age=11)
        self.assertEqual(d, CacheDecision("revalidate", 10, 11, "stale"))

    def test_stale_by_overrides_derived_staleness(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=5")
        self.assertEqual(decide(response, current_age=100, stale_by=5).action, "serve_stale")
        self.assertEqual(decide(response, current_age=11, stale_by=6).action, "revalidate")

    def test_no_freshness_information_revalidates(self) -> None:
        self.assertEqual(decide(CacheControl(), current_age=0).action, "revalidate")

    def test_invalid_current_age_rejected(self) -> None:
        response = parse_cache_control("max-age=10")
        with self.assertRaises(ValueError):
            decide(response, current_age=-1)
        with self.assertRaises(TypeError):
            decide(response, current_age=1.5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decide(response, current_age=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decide(response, current_age=0, stale_by=-2)


if __name__ == "__main__":
    unittest.main()
