import dataclasses
import inspect
import textwrap
import unittest

from repo_ready.feature_flag_cleanup_scanner import (
    FLAG_CALL_NAMES,
    KEYWORD_FLAG_NAMES,
    FeatureFlagScan,
    FlagUsage,
    ParseError,
    scan_feature_flags,
)


def scan(source, *, active=(), path="mod.py"):
    """Scan a single dedented source and return its ``FeatureFlagScan``."""
    return scan_feature_flags({path: textwrap.dedent(source)}, active_flags=active)


def usages(source, *, active=(), path="mod.py"):
    return list(scan(source, active=active, path=path).usages)


def summary(source, *, active=()):
    return [
        (u.flag, u.polarity, u.kind, u.line, u.column, u.end_line, u.end_column)
        for u in usages(source, active=active)
    ]


class TestPublicApi(unittest.TestCase):
    def test_exported_names(self):
        import repo_ready.feature_flag_cleanup_scanner as module

        self.assertIn("FlagUsage", module.__all__)
        self.assertIn("scan_feature_flags", module.__all__)

    def test_scan_signature(self):
        params = inspect.signature(scan_feature_flags).parameters
        self.assertIn("sources", params)
        self.assertIn("active_flags", params)
        self.assertEqual(params["active_flags"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_active_flags_is_keyword_only(self):
        with self.assertRaises(TypeError):
            scan_feature_flags({}, [])  # type: ignore[misc]

    def test_usage_fields(self):
        expected = {
            "path",
            "line",
            "column",
            "end_line",
            "end_column",
            "flag",
            "polarity",
            "kind",
            "branch_start_line",
            "branch_end_line",
            "dead",
            "dead_branches",
        }
        self.assertEqual({f.name for f in dataclasses.fields(FlagUsage)}, expected)


class TestDataclasses(unittest.TestCase):
    def test_flag_usage_is_frozen(self):
        usage = usages('if flag("a"):\n    pass\n')[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            usage.flag = "b"  # type: ignore[misc]

    def test_scan_is_frozen(self):
        result = scan("x = 1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.dead_branches = 3  # type: ignore[misc]

    def test_parse_error_is_frozen(self):
        result = scan("x = (\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.parse_errors[0].path = "other.py"  # type: ignore[misc]

    def test_to_dict_round_trip_shape(self):
        result = scan('if flag("a"):\n    pass\n', active=[])
        data = result.to_dict()
        self.assertEqual(
            set(data),
            {
                "usages",
                "stale_flags",
                "unused_active_flags",
                "dead_branches",
                "flag_totals",
                "parse_errors",
            },
        )
        self.assertEqual(data["usages"][0]["flag"], "a")
        self.assertEqual(set(data["usages"][0]), {f.name for f in dataclasses.fields(FlagUsage)})


class TestGuardShapes(unittest.TestCase):
    def test_each_bare_predicate_name_is_a_guard(self):
        for name in sorted(FLAG_CALL_NAMES):
            with self.subTest(name=name):
                found = usages(f'if {name}("x"):\n    pass\n')
                self.assertEqual(len(found), 1)
                self.assertEqual(found[0].flag, "x")
                self.assertEqual(found[0].polarity, "on")
                self.assertEqual(found[0].kind, "if")

    def test_dotted_predicate_is_a_guard(self):
        cases = ["flags.is_enabled('x')", "settings.feature_flag('x')", "flags.enabled('x')"]
        for call in cases:
            with self.subTest(call=call):
                found = usages(f"if {call}:\n    pass\n")
                self.assertEqual([(u.flag, u.polarity) for u in found], [("x", "on")])

    def test_keyword_arguments_carry_the_flag_name(self):
        for keyword in KEYWORD_FLAG_NAMES:
            with self.subTest(keyword=keyword):
                found = usages(f'if flag({keyword}="x"):\n    pass\n')
                self.assertEqual([(u.flag, u.kind) for u in found], [("x", "if")])

    def test_first_positional_argument_wins_over_keyword(self):
        found = usages('if flag("pos", name="kw"):\n    pass\n')
        self.assertEqual([u.flag for u in found], ["pos"])

    def test_computed_name_is_not_a_guard(self):
        for source in (
            "if flag(name):\n    pass\n",
            'if flag("a" + "b"):\n    pass\n',
            'if flag(f"{x}"):\n    pass\n',
            "if flag():\n    pass\n",
            'if flag(""):\n    pass\n',
            "if flag(1):\n    pass\n",
            "if flag(None):\n    pass\n",
            "if flag(*args):\n    pass\n",
        ):
            with self.subTest(source=source):
                self.assertEqual(usages(source), [])

    def test_unknown_function_name_is_not_a_guard(self):
        for source in (
            'if check("x"):\n    pass\n',
            'if enabled_flag_v2("x"):\n    pass\n',
            'if other.is_ready("x"):\n    pass\n',
        ):
            with self.subTest(source=source):
                self.assertEqual(usages(source), [])

    def test_env_lookup_forms_are_guards(self):
        source = """\
            import os
            from os import environ, getenv
            import os as operating

            if os.environ["a"]:
                pass
            if os.environ.get("b"):
                pass
            if os.getenv("c"):
                pass
            if environ["d"]:
                pass
            if getenv("e"):
                pass
            if operating.environ["f"]:
                pass
            if operating.getenv("g"):
                pass
        """
        flags = [u.flag for u in usages(source)]
        self.assertEqual(flags, ["a", "b", "c", "d", "e", "f", "g"])

    def test_env_lookup_with_alias_imports(self):
        source = """\
            from os import environ as env, getenv as ge
            import os as operating

            if env["a"]:
                pass
            if env.get("b"):
                pass
            if ge("c"):
                pass
            if operating.getenv("d"):
                pass
        """
        self.assertEqual([u.flag for u in usages(source)], ["a", "b", "c", "d"])

    def test_bare_environ_without_import_is_not_recognised(self):
        self.assertEqual(usages('if environ["a"]:\n    pass\n'), [])
        self.assertEqual(usages('if os.environ["a"]:\n    pass\n'), [])

    def test_relative_os_import_is_not_matched(self):
        source = """\
            from .os import getenv
            if getenv("a"):
                pass
        """
        self.assertEqual(usages(source), [])

    def test_os_getenv_keyword_key_carries_the_name(self):
        source = """\
            import os
            if os.getenv(key="a"):
                pass
        """
        self.assertEqual([u.flag for u in usages(source)], ["a"])

    def test_non_literal_env_subscript_is_ignored(self):
        source = """\
            import os
            if os.environ[name]:
                pass
            if os.getenv(name):
                pass
        """
        self.assertEqual(usages(source), [])


class TestPolarity(unittest.TestCase):
    def test_not_flips_polarity(self):
        found = usages('if not flag("x"):\n    pass\n')
        self.assertEqual(found[0].polarity, "off")

    def test_double_not_restores_positive(self):
        found = usages('if not not flag("x"):\n    pass\n')
        self.assertEqual(found[0].polarity, "on")

    def test_boolean_literal_comparisons(self):
        positive = [
            'flag("x") == True',
            'flag("x") is True',
            'flag("x") is not False',
            'flag("x") != False',
            'True == flag("x")',
            'False != flag("x")',
        ]
        negative = [
            'flag("x") == False',
            'flag("x") is False',
            'flag("x") is not True',
            'flag("x") != True',
            'False == flag("x")',
            'True != flag("x")',
        ]
        for expr in positive:
            with self.subTest(expr=expr):
                self.assertEqual([u.polarity for u in usages(f"if {expr}:\n    pass\n")], ["on"])
        for expr in negative:
            with self.subTest(expr=expr):
                self.assertEqual([u.polarity for u in usages(f"if {expr}:\n    pass\n")], ["off"])

    def test_comparison_against_non_boolean_is_not_a_guard(self):
        for expr in (
            'flag("x") is None',
            'flag("x") == None',
            'flag("x") != None',
            'flag("x") == 0',
            'flag("x") == "yes"',
            'flag("x") < 3',
            'flag("x") < y < flag("x")',
        ):
            with self.subTest(expr=expr):
                self.assertEqual(usages(f"if {expr}:\n    pass\n"), [])

    def test_negating_a_comparison_flips_polarity(self):
        self.assertEqual(
            [u.polarity for u in usages('if not flag("x") == True:\n    pass\n')],
            ["off"],
        )

    def test_boolean_operators_report_each_operand(self):
        found = usages('if flag("a") and not flag("b"):\n    pass\n')
        self.assertEqual([(u.flag, u.polarity) for u in found], [("a", "on"), ("b", "off")])

    def test_or_expression_reports_each_operand(self):
        found = usages('if not flag("a") or flag("b"):\n    pass\n')
        self.assertEqual([(u.flag, u.polarity) for u in found], [("a", "off"), ("b", "on")])

    def test_nested_boolean_report_each_operand(self):
        found = usages('if flag("a") or (not flag("b") and flag("c")):\n    pass\n')
        self.assertEqual(
            [(u.flag, u.polarity) for u in found],
            [("a", "on"), ("b", "off"), ("c", "on")],
        )

    def test_not_over_compound_expression_flips_each_guard(self):
        found = usages('if not (flag("a") and flag("b")):\n    pass\n')
        self.assertEqual([(u.flag, u.polarity) for u in found],
                         [("a", "off"), ("b", "off")])


class TestBooleanContexts(unittest.TestCase):
    def test_if_kind(self):
        found = usages('if flag("x"):\n    pass\n')
        self.assertEqual(found[0].kind, "if")

    def test_elif_branch_kind(self):
        source = """\
            if flag("a"):
                pass
            elif flag("b"):
                pass
            elif flag("c"):
                pass
        """
        self.assertEqual([(u.flag, u.kind) for u in usages(source)],
                         [("a", "if"), ("b", "elif"), ("c", "elif")])

    def test_nested_if_in_else_is_not_an_elif(self):
        source = """\
            if flag("a"):
                pass
            else:
                if flag("b"):
                    pass
        """
        self.assertEqual([(u.flag, u.kind) for u in usages(source)],
                         [("a", "if"), ("b", "if")])

    def test_nested_if_in_else_after_elif(self):
        source = """\
            if flag("a"):
                pass
            elif flag("b"):
                pass
            else:
                if flag("c"):
                    pass
        """
        self.assertEqual([(u.flag, u.kind) for u in usages(source)],
                         [("a", "if"), ("b", "elif"), ("c", "if")])

    def test_while_kind(self):
        found = usages('while flag("x"):\n    pass\n')
        self.assertEqual(found[0].kind, "while")

    def test_conditional_expression_kind(self):
        found = usages('x = 1 if flag("x") else 2\n')
        self.assertEqual(found[0].kind, "ifexp")

    def test_assert_kind(self):
        found = usages('assert flag("x")\n')
        self.assertEqual(found[0].kind, "assert")

    def test_assert_with_message(self):
        found = usages('assert flag("x"), "boom"\n')
        self.assertEqual(found[0].kind, "assert")

    def test_guards_outside_boolean_contexts_are_ignored(self):
        source = """\
            f(flag("a"))
            x = flag("b")
            y = lambda: flag("c")
            z = [i for i in xs if flag("d")]
            @flag("e")
            def g():
                return flag("f")
            def h(default=flag("g")):
                pass
            match value:
                case 1 if flag("h"):
                    pass
        """
        self.assertEqual(usages(source), [])


class TestSpans(unittest.TestCase):
    def test_span_covers_the_guard_expression(self):
        source = 'if flag("x"):\n    pass\n'
        usage = usages(source)[0]
        self.assertEqual((usage.line, usage.column, usage.end_line, usage.end_column),
                         (1, 4, 1, 13))
        line = source.splitlines()[0]
        self.assertEqual(line[usage.column - 1:usage.end_column - 1], 'flag("x")')

    def test_span_of_negated_guard_covers_the_call_only(self):
        source = 'if not flag("x"):\n    pass\n'
        usage = usages(source)[0]
        line = source.splitlines()[0]
        self.assertEqual(line[usage.column - 1:usage.end_column - 1], 'flag("x")')

    def test_span_of_each_operand_in_boolean_expression(self):
        source = 'if flag("a") and flag("b"):\n    pass\n'
        line = source.splitlines()[0]
        spans = [line[u.column - 1:u.end_column - 1] for u in usages(source)]
        self.assertEqual(spans, ['flag("a")', 'flag("b")'])

    def test_multiline_guard_span(self):
        source = """\
            if (
                flag(
                    "x"
                )
            ):
                pass
        """
        usage = usages(source)[0]
        lines = textwrap.dedent(source).splitlines()
        self.assertEqual(usage.line, 2)
        self.assertEqual(usage.end_line, 4)
        self.assertEqual(lines[usage.line - 1][usage.column - 1:].strip(), "flag(")
        self.assertEqual(lines[usage.end_line - 1][:usage.end_column - 1].strip(), ")")

    def test_columns_are_one_based(self):
        usage = usages('if flag("x"):\n    pass\n')[0]
        self.assertEqual(usage.line, 1)
        self.assertGreaterEqual(usage.column, 1)
        self.assertGreaterEqual(usage.end_column, usage.column)

    def test_columns_count_characters_after_non_ascii_text(self):
        source = "if 'é' == 'é' and flag('a'):\n    pass\n"
        usage = scan_feature_flags({"m.py": source}, active_flags=[]).usages[0]
        line = source.splitlines()[0]
        self.assertEqual(line[usage.column - 1:usage.end_column - 1], "flag('a')")

    def test_columns_count_characters_for_bytes_source(self):
        source = "if 'é' == 'é' and flag('a'):\n    pass\n".encode("utf-8")
        usage = scan_feature_flags({"m.py": source}, active_flags=[]).usages[0]
        self.assertEqual((usage.column, usage.end_column), (19, 28))


class TestBranchAccounting(unittest.TestCase):
    def test_if_without_else_guards_its_body(self):
        source = """\
            if flag("x"):
                a = 1
                b = 2
            c = 3
        """
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (2, 4))

    def test_if_with_else_stops_at_the_else_line(self):
        source = """\
            if flag("x"):
                a = 1
            else:
                b = 2
        """
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (2, 3))

    def test_elif_branch_stops_at_the_next_elif(self):
        source = """\
            if flag("a"):
                x = 1
            elif flag("b"):
                x = 2
            else:
                x = 3
        """
        found = {u.flag: u for u in usages(source)}
        self.assertEqual((found["a"].branch_start_line, found["a"].branch_end_line), (2, 3))
        self.assertEqual((found["b"].branch_start_line, found["b"].branch_end_line), (4, 5))

    def test_single_line_if_guards_its_one_line(self):
        source = 'if flag("x"): a = 1\n'
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (1, 2))

    def test_while_without_else_has_no_branch(self):
        usage = usages('while flag("x"):\n    pass\n')[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (0, 0))

    def test_while_with_else_guards_the_else_clause(self):
        source = """\
            while flag("x"):
                a = 1
            else:
                b = 2
        """
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (4, 5))

    def test_conditional_expression_guards_the_else_expression(self):
        source = 'x = 1 if flag("x") else 2\n'
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (1, 2))

    def test_multiline_conditional_expression(self):
        source = """\
            x = (
                1
                if flag("x")
                else 2
            )
        """
        usage = usages(source)[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (4, 5))

    def test_assert_without_message_has_no_branch(self):
        usage = usages('assert flag("x")\n')[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (0, 0))

    def test_assert_with_message_guards_the_message(self):
        usage = usages('assert flag("x"), "boom"\n')[0]
        self.assertEqual((usage.branch_start_line, usage.branch_end_line), (1, 2))


class TestStaleAndDeadBranches(unittest.TestCase):
    def test_active_flag_is_live(self):
        found = usages('if flag("x"):\n    a = 1\n', active=["x"])
        self.assertFalse(found[0].dead)
        self.assertEqual(found[0].dead_branches, 0)

    def test_stale_flag_is_dead(self):
        found = usages('if flag("x"):\n    a = 1\n', active=[])
        self.assertTrue(found[0].dead)
        self.assertEqual(found[0].dead_branches, 1)

    def test_stale_flag_with_unknown_other_filters(self):
        found = usages('if flag("x"):\n    a = 1\n', active=["other"])
        self.assertTrue(found[0].dead)

    def test_report_stale_flags_are_sorted_and_deduplicated(self):
        source = """\
            if flag("z"):
                pass
            if flag("a"):
                pass
            if flag("z"):
                pass
            if flag("a"):
                pass
        """
        result = scan(source, active=[])
        self.assertEqual(result.stale_flags, ("a", "z"))

    def test_unused_active_flags_are_reported(self):
        result = scan('if flag("x"):\n    pass\n', active=["x", "never_used"])
        self.assertEqual(result.unused_active_flags, ("never_used",))

    def test_flag_totals_counts_every_guard(self):
        source = """\
            if flag("a"):
                pass
            if flag("a") and flag("b"):
                pass
        """
        result = scan(source, active=["a"])
        self.assertEqual(result.flag_totals, {"a": 2, "b": 1})

    def test_dead_branches_total_sums_dead_guards_with_branches(self):
        source = """\
            if flag("stale"):
                pass
            if flag("live"):
                pass
            assert flag("stale_bare")
        """
        result = scan(source, active=["live"])
        # two stale guards: one if (has branch) and one bare assert (no branch)
        self.assertEqual(result.dead_branches, 1)

    def test_ok_property(self):
        self.assertTrue(scan('if flag("x"):\n    pass\n', active=["x"]).ok)
        self.assertFalse(scan('if flag("x"):\n    pass\n', active=[]).ok)
        self.assertFalse(scan("x = (\n", active=[]).ok)

    def test_no_guards_yields_empty_report(self):
        result = scan("x = 1\ny = 2\n", active=["a"])
        self.assertEqual(result.usages, ())
        self.assertEqual(result.stale_flags, ())
        self.assertEqual(result.unused_active_flags, ("a",))
        self.assertEqual(result.dead_branches, 0)
        self.assertEqual(result.flag_totals, {})
        self.assertTrue(result.ok)


class TestMultipleSources(unittest.TestCase):
    def test_results_are_sorted_by_path_then_position(self):
        sources = {
            "b.py": 'if flag("b"):\n    pass\n',
            "a.py": 'x = 1\nif flag("a"):\n    pass\n',
        }
        result = scan_feature_flags(sources, active_flags=[])
        self.assertEqual([(u.path, u.flag) for u in result.usages],
                         [("a.py", "a"), ("b.py", "b")])

    def test_mapping_order_does_not_change_output(self):
        first = {"a.py": 'if flag("a"):\n    pass\n', "b.py": 'if flag("b"):\n    pass\n'}
        second = {"b.py": first["b.py"], "a.py": first["a.py"]}
        self.assertEqual(
            scan_feature_flags(first, active_flags=[]),
            scan_feature_flags(second, active_flags=[]),
        )

    def test_stale_flags_span_sources(self):
        sources = {
            "a.py": 'if flag("shared"):\n    pass\n',
            "b.py": 'if flag("shared"):\n    pass\n',
        }
        result = scan_feature_flags(sources, active_flags=[])
        self.assertEqual(result.stale_flags, ("shared",))
        self.assertEqual(result.flag_totals, {"shared": 2})
        self.assertEqual(result.dead_branches, 2)

    def test_active_flag_referenced_in_one_source_is_not_unused(self):
        sources = {"a.py": 'if flag("x"):\n    pass\n', "b.py": "y = 1\n"}
        result = scan_feature_flags(sources, active_flags=["x"])
        self.assertEqual(result.unused_active_flags, ())

    def test_same_flag_sorted_by_line_then_column(self):
        source = 'if flag("x") and flag("x"):\n    pass\n'
        found = usages(source)
        self.assertEqual([(u.line, u.column) for u in found],
                         sorted((u.line, u.column) for u in found))


class TestParseErrors(unittest.TestCase):
    def test_syntax_error_is_reported_not_raised(self):
        result = scan("y = 1\nz = (\n")
        self.assertEqual(len(result.parse_errors), 1)
        error = result.parse_errors[0]
        self.assertIsInstance(error, ParseError)
        self.assertEqual(error.path, "mod.py")
        self.assertGreaterEqual(error.line, 1)
        self.assertGreaterEqual(error.column, 1)
        self.assertTrue(error.message)
        self.assertEqual(result.usages, ())

    def test_parse_error_does_not_abort_other_sources(self):
        sources = {
            "broken.py": "x = (\n",
            "fine.py": 'if flag("x"):\n    pass\n',
        }
        result = scan_feature_flags(sources, active_flags=[])
        self.assertEqual([e.path for e in result.parse_errors], ["broken.py"])
        self.assertEqual([u.path for u in result.usages], ["fine.py"])

    def test_parse_errors_are_in_path_order(self):
        sources = {"z.py": "(", "a.py": "(", "m.py": "("}
        result = scan_feature_flags(sources, active_flags=[])
        self.assertEqual([e.path for e in result.parse_errors], ["a.py", "m.py", "z.py"])

    def test_parse_error_position_is_one_based(self):
        result = scan("if True\n")
        error = result.parse_errors[0]
        self.assertEqual(error.line, 1)
        self.assertGreaterEqual(error.column, 1)

    def test_null_byte_parse_error_falls_back_to_line_one(self):
        result = scan("x = 1\x00\n")
        self.assertEqual(len(result.parse_errors), 1)
        self.assertEqual(result.parse_errors[0].line, 1)
        self.assertEqual(result.parse_errors[0].column, 1)

    def test_empty_source_is_fine(self):
        result = scan("")
        self.assertEqual(result.parse_errors, ())
        self.assertEqual(result.usages, ())


class TestInputValidation(unittest.TestCase):
    def test_active_flags_must_be_iterable(self):
        with self.assertRaises(TypeError):
            scan_feature_flags({}, active_flags=5)  # type: ignore[arg-type]

    def test_active_flags_string_is_rejected(self):
        with self.assertRaises(TypeError):
            scan_feature_flags({}, active_flags="flag_x")

    def test_active_flags_entries_must_be_strings(self):
        with self.assertRaises(TypeError):
            scan_feature_flags({}, active_flags=["ok", 3])  # type: ignore[list-item]

    def test_active_flags_accept_any_iterable(self):
        result = scan_feature_flags(
            {"a.py": 'if flag("x"):\n    pass\n'},
            active_flags=iter(["x"]),
        )
        self.assertEqual(result.unused_active_flags, ())
        self.assertEqual(result.stale_flags, ())

    def test_active_flags_set_and_duplicates(self):
        result = scan_feature_flags({"a.py": "x = 1\n"}, active_flags={"a", "a"})
        self.assertEqual(result.unused_active_flags, ("a",))

    def test_sources_must_be_a_mapping(self):
        with self.assertRaises(TypeError):
            scan_feature_flags(["a.py"], active_flags=[])  # type: ignore[arg-type]

    def test_source_values_must_be_text_or_bytes(self):
        with self.assertRaises(TypeError):
            scan_feature_flags({"a.py": 3}, active_flags=[])  # type: ignore[dict-item]

    def test_bytes_source_is_accepted(self):
        source = b'if flag("x"):\n    pass\n'
        result = scan_feature_flags({"a.py": source}, active_flags=[])
        self.assertEqual([u.flag for u in result.usages], ["x"])

    def test_bytes_source_parse_error_is_reported(self):
        result = scan_feature_flags({"a.py": b"x = (\n"}, active_flags=[])
        self.assertEqual(len(result.parse_errors), 1)

    def test_empty_mapping_is_ok(self):
        result = scan_feature_flags({}, active_flags=[])
        self.assertIsInstance(result, FeatureFlagScan)
        self.assertTrue(result.ok)
        self.assertEqual(result.usages, ())


class TestEqualityAndHashability(unittest.TestCase):
    def test_identical_usages_compare_equal(self):
        first = usages('if flag("x"):\n    pass\n')[0]
        second = usages('if flag("x"):\n    pass\n')[0]
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

    def test_usage_is_hashable_for_set_membership(self):
        found = usages('if flag("a"):\n    pass\nif flag("b"):\n    pass\n')
        self.assertEqual(len(set(found)), 2)

    def test_scans_compare_equal_across_calls(self):
        first = scan('if flag("x"):\n    pass\n', active=[])
        second = scan('if flag("x"):\n    pass\n', active=[])
        self.assertEqual(first, second)


class TestMoreEdgeCases(unittest.TestCase):
    def test_negated_while_guard(self):
        found = usages('while not flag("x"):\n    pass\n')
        self.assertEqual([(u.flag, u.polarity, u.kind) for u in found],
                         [("x", "off", "while")])

    def test_assert_in_function(self):
        source = """\
            def f():
                assert flag("x"), "boom"
        """
        found = usages(source)
        self.assertEqual([(u.flag, u.kind, u.line) for u in found],
                         [("x", "assert", 2)])

    def test_guard_inside_nested_function_body(self):
        source = """\
            def outer():
                def inner():
                    if flag("x"):
                        return 1
                return inner
        """
        found = usages(source)
        self.assertEqual([(u.flag, u.kind, u.line) for u in found],
                         [("x", "if", 3)])

    def test_stale_flag_in_elif_branch_counts_as_dead(self):
        source = """\
            if other_condition:
                pass
            elif flag("old"):
                pass
        """
        found = usages(source, active=[])
        self.assertEqual([(u.flag, u.kind, u.dead) for u in found],
                         [("old", "elif", True)])

    def test_dead_branch_per_guard_operand(self):
        source = 'if flag("stale_a") and flag("stale_b"):\n    pass\n'
        result = scan(source, active=[])
        self.assertEqual(result.dead_branches, 2)
        self.assertEqual(result.flag_totals, {"stale_a": 1, "stale_b": 1})

    def test_guard_in_decorated_function_body(self):
        source = """\
            @decorator
            def f():
                if flag("x"):
                    pass
        """
        self.assertEqual([u.flag for u in usages(source)], ["x"])

    def test_same_flag_twice_in_one_test(self):
        source = 'if flag("x") or flag("x"):\n    pass\n'
        result = scan(source, active=[])
        self.assertEqual(result.flag_totals, {"x": 2})
        self.assertEqual(result.dead_branches, 2)
        self.assertEqual(len(result.usages), 2)

    def test_guard_with_parenthesised_call(self):
        source = 'if (flag("x")):\n    pass\n'
        self.assertEqual([u.flag for u in usages(source)], ["x"])

    def test_unicode_flag_name(self):
        source = 'if flag("flägg"):\n    pass\n'
        result = scan(source, active=[])
        self.assertEqual(result.stale_flags, ("flägg",))
        self.assertEqual([u.flag for u in result.usages], ["flägg"])


class TestDeterminism(unittest.TestCase):
    def test_repeated_calls_are_identical(self):
        source = """\
            import os
            if flag("a"):
                pass
            elif not flag("b"):
                pass
            if os.environ["c"]:
                pass
        """
        sources = {"a.py": textwrap.dedent(source), "b.py": 'if flag("d"):\n    pass\n'}
        first = scan_feature_flags(sources, active_flags=["a", "c"])
        second = scan_feature_flags(sources, active_flags=["c", "a"])
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_to_dict_has_no_unstable_fields(self):
        data = scan('if flag("x"):\n    pass\n', active=[]).to_dict()
        self.assertNotIn("timestamp", str(data))
        self.assertNotIn("time", data)


if __name__ == "__main__":
    unittest.main()
