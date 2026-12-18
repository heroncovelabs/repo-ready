import unittest

from repo_ready.makefile_audit import CHECKS, FAIL, PASS, STANDARD_TARGETS, WARN, audit_makefile

CLEAN_MAKEFILE = """\
# Project tasks
BUILD_DIR := build
PYTHON ?= python3

.PHONY: test lint \\
        build clean

test:
\t$(PYTHON) -m pytest -q

lint:
\truff check .

build: $(BUILD_DIR)/app

$(BUILD_DIR)/app: main.c
\t@mkdir -p "$(BUILD_DIR)"
\t$(CC) -o $@ $<

clean:
\trm -rf "$(BUILD_DIR)"
"""


def statuses(result: dict) -> dict:
    """Map each check to the list of ``(status, line)`` findings it produced."""
    grouped: dict = {}
    for finding in result["findings"]:
        grouped.setdefault(finding["check"], []).append((finding["status"], finding["line"]))
    return grouped


class TestCleanMakefile(unittest.TestCase):
    def test_all_checks_pass(self) -> None:
        result = audit_makefile(CLEAN_MAKEFILE)
        self.assertEqual(statuses(result), {check: [(PASS, None)] for check in CHECKS})
        self.assertEqual(result["summary"], {PASS: 3, WARN: 0, FAIL: 0})
        self.assertEqual(result["status"], PASS)

    def test_empty_text_passes(self) -> None:
        result = audit_makefile("")
        self.assertEqual(result["status"], PASS)
        self.assertEqual([f["check"] for f in result["findings"]], list(CHECKS))

    def test_standard_targets(self) -> None:
        self.assertEqual(STANDARD_TARGETS, ("test", "lint", "build", "clean"))

    def test_deterministic(self) -> None:
        self.assertEqual(audit_makefile(CLEAN_MAKEFILE), audit_makefile(CLEAN_MAKEFILE))


class TestPhonyTargets(unittest.TestCase):
    def test_missing_phony_warns_in_line_order(self) -> None:
        text = "clean:\n\trm -f a.o\n\ntest:\n\tpytest\n"
        result = audit_makefile(text)
        self.assertEqual(statuses(result)["phony_targets"], [(WARN, 1), (WARN, 4)])
        self.assertEqual(result["findings"][0]["message"], "standard target clean is not declared .PHONY")
        self.assertEqual(result["status"], WARN)

    def test_partially_declared(self) -> None:
        text = ".PHONY: test\ntest:\n\tpytest\nlint:\n\truff check .\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(WARN, 4)])

    def test_multiple_phony_lines_accumulate(self) -> None:
        text = ".PHONY: test\n.PHONY: lint\ntest:\n\tpytest\nlint:\n\truff check .\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(PASS, None)])

    def test_undefined_standard_targets_are_ignored(self) -> None:
        text = "all: app\napp: main.c\n\tcc -o app main.c\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(PASS, None)])

    def test_multiple_targets_on_one_rule(self) -> None:
        text = ".PHONY: lint\ntest lint: deps\n\techo $@\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(WARN, 2)])

    def test_double_colon_rule(self) -> None:
        text = "clean::\n\trm -f a.o\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(WARN, 1)])

    def test_first_definition_line_is_reported(self) -> None:
        text = "build: a\nbuild: b\n\techo built\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(WARN, 1)])

    def test_assignments_are_not_rules(self) -> None:
        text = "test := 1\nlint ::= 2\nbuild ?= 3\nclean = a:b\n"
        self.assertEqual(statuses(audit_makefile(text))["phony_targets"], [(PASS, None)])

    def test_targets_inside_define_are_ignored(self) -> None:
        text = "define TEMPLATE\ntest:\n    echo hi\nendef\n"
        result = audit_makefile(text)
        self.assertEqual(result["status"], PASS)


class TestRecipeIndent(unittest.TestCase):
    def test_space_indented_recipe_fails(self) -> None:
        text = ".PHONY: test\ntest:\n    pytest\n\techo ok\n  echo again\n"
        result = audit_makefile(text)
        self.assertEqual(statuses(result)["recipe_indent"], [(FAIL, 3), (FAIL, 5)])
        self.assertEqual(result["status"], FAIL)
        self.assertIn("spaces instead of a tab", result["findings"][1]["message"])

    def test_blank_and_comment_lines_inside_recipe(self) -> None:
        text = ".PHONY: test\ntest:\n\tpytest\n\n    # a comment\n\techo ok\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_recipe_continuation_may_use_spaces(self) -> None:
        text = ".PHONY: test\ntest:\n\tpytest \\\n        -q \\\n        tests\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_rule_continuation_may_use_spaces(self) -> None:
        text = "app: a.o \\\n    b.o\n\tcc -o app a.o b.o\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_indented_conditionals_and_assignments_are_allowed(self) -> None:
        text = (
            ".PHONY: test\ntest:\n  ifeq ($(CI),1)\n\tpytest --ci\n  else\n\tpytest\n  endif\n"
            "  EXTRA += -v\n"
        )
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_space_indented_lines_outside_rules_are_ignored(self) -> None:
        text = "ifeq ($(OS),Windows_NT)\n    EXE = .exe\nendif\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_non_indented_line_ends_rule(self) -> None:
        text = ".PHONY: test\ntest:\n\tpytest\nVAR = 1\n    echo stray\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(PASS, None)])

    def test_crlf_line_endings(self) -> None:
        text = ".PHONY: test\r\ntest:\r\n    pytest\r\n"
        self.assertEqual(statuses(audit_makefile(text))["recipe_indent"], [(FAIL, 3)])


class TestDangerousRm(unittest.TestCase):
    def check(self, recipe: str) -> list:
        return statuses(audit_makefile(f".PHONY: clean\nclean:\n\t{recipe}\n"))["dangerous_rm"]

    def test_unquoted_variable_fails(self) -> None:
        self.assertEqual(self.check("rm -rf $(BUILD_DIR)/"), [(FAIL, 3)])
        self.assertEqual(self.check("rm -r ${OUT}/cache"), [(FAIL, 3)])
        self.assertEqual(self.check("rm -fr $$HOME/tmp"), [(FAIL, 3)])

    def test_message_names_operands(self) -> None:
        result = audit_makefile(".PHONY: clean\nclean:\n\trm -rf $(A) safe $(B)\n")
        message = [f["message"] for f in result["findings"] if f["check"] == "dangerous_rm"]
        self.assertEqual(message, ["recursive rm on unsafe operand $(A) $(B)"])

    def test_quoted_variable_passes(self) -> None:
        self.assertEqual(self.check('rm -rf "$(BUILD_DIR)"'), [(PASS, None)])
        self.assertEqual(self.check("rm -rf '$(BUILD_DIR)/cache'"), [(PASS, None)])
        self.assertEqual(self.check('rm -rf "$(BUILD_DIR) dir"'), [(PASS, None)])

    def test_partially_quoted_variable_fails(self) -> None:
        self.assertEqual(self.check('rm -rf "$(A)"/$(B)'), [(FAIL, 3)])

    def test_root_and_home_paths_fail_even_quoted(self) -> None:
        for operand in ("/", "/*", "~", "~/", '"/"'):
            with self.subTest(operand=operand):
                self.assertEqual(self.check(f"rm -rf {operand}"), [(FAIL, 3)])

    def test_non_recursive_rm_passes(self) -> None:
        self.assertEqual(self.check("rm -f $(OBJS)"), [(PASS, None)])

    def test_literal_paths_pass(self) -> None:
        self.assertEqual(self.check("rm -rf build dist *.egg-info"), [(PASS, None)])

    def test_long_recursive_flag_and_rm_variable(self) -> None:
        self.assertEqual(self.check("rm --recursive --force $(DIR)"), [(FAIL, 3)])
        self.assertEqual(self.check("$(RM) -r $(DIR)"), [(FAIL, 3)])

    def test_prefixes_and_paths(self) -> None:
        self.assertEqual(self.check("@-sudo /bin/rm -Rf $(DIR)"), [(FAIL, 3)])

    def test_end_of_options(self) -> None:
        self.assertEqual(self.check("rm -r -- -$(X)"), [(FAIL, 3)])
        self.assertEqual(self.check("rm -- -r $(X)"), [(PASS, None)])

    def test_each_command_in_compound_line(self) -> None:
        self.assertEqual(self.check("cd sub && rm -rf $(A); echo $(B) | rm -rf $(C)"), [(FAIL, 3), (FAIL, 3)])

    def test_other_commands_are_ignored(self) -> None:
        self.assertEqual(self.check("echo rm -rf $(DIR)"), [(PASS, None)])
        self.assertEqual(self.check("perform -rf $(DIR)"), [(PASS, None)])

    def test_continued_recipe_reports_first_line(self) -> None:
        text = ".PHONY: clean\nclean:\n\techo start; \\\n\trm -rf \\\n\t  $(OUT)\n"
        self.assertEqual(statuses(audit_makefile(text))["dangerous_rm"], [(FAIL, 3)])

    def test_tab_lines_outside_rules_are_ignored(self) -> None:
        text = "\trm -rf $(DIR)\n"
        self.assertEqual(statuses(audit_makefile(text))["dangerous_rm"], [(PASS, None)])


class TestSummary(unittest.TestCase):
    def test_summary_and_worst_status(self) -> None:
        text = "test:\n    pytest\nclean:\n\trm -rf $(OUT)\n"
        result = audit_makefile(text)
        self.assertEqual(
            statuses(result),
            {
                "phony_targets": [(WARN, 1), (WARN, 3)],
                "recipe_indent": [(FAIL, 2)],
                "dangerous_rm": [(FAIL, 4)],
            },
        )
        self.assertEqual(result["summary"], {PASS: 0, WARN: 2, FAIL: 2})
        self.assertEqual(result["status"], FAIL)


if __name__ == "__main__":
    unittest.main()
