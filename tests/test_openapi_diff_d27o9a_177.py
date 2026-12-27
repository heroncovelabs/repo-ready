import unittest

from repo_ready.openapi_diff_d27o9a_177 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def spec(paths: dict) -> dict:
    return {"openapi": "3.0.3", "paths": paths}


def get_op(**extra) -> dict:
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return {"get": op}


def kinds(report) -> list[tuple[str, str]]:
    return [(change.severity, change.kind) for change in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        base = spec({"/pets": get_op()})
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self) -> None:
        base = spec({"/pets": get_op(), "/owners": get_op()})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "path.removed")
        self.assertEqual(change.path, "/owners")

    def test_added_path_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(), "/owners": get_op()})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(kinds(report), [(NON_BREAKING, "path.added")])

    def test_removed_method_is_breaking(self) -> None:
        base = spec({"/pets": {"get": get_op()["get"], "post": get_op()["get"]}})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "operation.removed")])
        self.assertEqual(report.changes[0].method, "post")

    def test_added_method_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": {"get": get_op()["get"], "put": get_op()["get"]}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "operation.added")])
        self.assertEqual(report.changes[0].method, "put")

    def test_removed_response_status_is_breaking(self) -> None:
        base = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        cand = spec({"/pets": get_op()})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "response.removed")])
        self.assertEqual(report.changes[0].location, "response:404")

    def test_added_response_status_is_non_breaking(self) -> None:
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "missing"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "response.added")])


class TestParameters(unittest.TestCase):
    def param_op(self, *params) -> dict:
        return spec({"/pets": get_op(parameters=list(params))})

    def test_new_required_parameter_is_breaking(self) -> None:
        base = self.param_op()
        cand = self.param_op({"name": "limit", "in": "query", "required": True})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.required_added")])
        self.assertEqual(report.changes[0].location, "param:query:limit")

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        base = self.param_op()
        cand = self.param_op({"name": "limit", "in": "query"})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter.added")])

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        base = self.param_op({"name": "q", "in": "query"})
        cand = self.param_op({"name": "q", "in": "query", "required": True})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.became_required")])

    def test_required_parameter_becoming_optional_is_non_breaking(self) -> None:
        base = self.param_op({"name": "q", "in": "query", "required": True})
        cand = self.param_op({"name": "q", "in": "query"})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter.became_optional")])

    def test_removed_required_parameter_is_breaking(self) -> None:
        base = self.param_op({"name": "id", "in": "path", "required": True})
        cand = self.param_op()
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "parameter.removed")])

    def test_removed_optional_parameter_is_non_breaking(self) -> None:
        base = self.param_op({"name": "q", "in": "query"})
        cand = self.param_op()
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "parameter.removed")])

    def test_same_name_in_different_location_is_a_different_parameter(self) -> None:
        base = self.param_op({"name": "id", "in": "query"})
        cand = self.param_op({"name": "id", "in": "header"})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(NON_BREAKING, "parameter.added"), (NON_BREAKING, "parameter.removed")],
        )


class TestRequestBodySchemas(unittest.TestCase):
    def body_op(self, schema: dict) -> dict:
        return spec({"/pets": {"post": {
            "requestBody": {"content": {"application/json": {"schema": schema}}},
            "responses": {"201": {"description": "created"}},
        }}})

    def test_new_required_field_is_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
            "required": ["tag"],
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "property.required_added")])
        self.assertEqual(report.changes[0].location, "requestBody.tag")

    def test_additive_optional_field_is_non_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}, "note": {"type": "string"}},
        })
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(kinds(report), [(NON_BREAKING, "property.added")])

    def test_optional_field_becoming_required_is_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self.body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "property.became_required")])

    def test_removed_required_request_field_is_breaking(self) -> None:
        base = self.body_op({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        cand = self.body_op({"type": "object", "properties": {}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "property.removed")])

    def test_removed_optional_request_field_is_non_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {"note": {"type": "string"}}})
        cand = self.body_op({"type": "object", "properties": {}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "property.removed")])

    def test_narrowed_enum_is_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]}}})
        cand = self.body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "enum.narrowed")])
        self.assertEqual(report.changes[0].location, "requestBody.color")
        self.assertEqual(report.changes[0].detail, "values removed: [\"'blue'\"]")

    def test_widened_enum_is_non_breaking(self) -> None:
        base = self.body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        cand = self.body_op({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})
        report = compare_openapi(base, cand)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.changes, ())


class TestNestedSchemas(unittest.TestCase):
    def owner_op(self, owner_schema: dict) -> dict:
        return spec({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": {
                "type": "object",
                "properties": {"owner": owner_schema},
            }}},
        }}}}})

    def test_removed_nested_response_property_is_breaking(self) -> None:
        base = self.owner_op({"type": "object", "properties": {
            "name": {"type": "string"}, "email": {"type": "string"}}})
        cand = self.owner_op({"type": "object", "properties": {
            "name": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "property.removed")])
        self.assertEqual(report.changes[0].location, "response:200.owner.email")

    def test_nested_added_optional_response_property_is_non_breaking(self) -> None:
        base = self.owner_op({"type": "object", "properties": {
            "name": {"type": "string"}}})
        cand = self.owner_op({"type": "object", "properties": {
            "name": {"type": "string"}, "phone": {"type": "string"}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "property.added")])
        self.assertEqual(report.changes[0].location, "response:200.owner.phone")

    def test_nested_new_required_request_field_in_array_items_is_breaking(self) -> None:
        def body(item_schema: dict) -> dict:
            return spec({"/pets": {"post": {
                "requestBody": {"content": {"application/json": {"schema": {
                    "type": "object",
                    "properties": {"tags": {"type": "array", "items": item_schema}},
                }}}},
                "responses": {"201": {"description": "created"}},
            }}})

        base = body({"type": "object", "properties": {"id": {"type": "string"}}})
        cand = body({
            "type": "object",
            "properties": {"id": {"type": "string"}, "kind": {"type": "string"}},
            "required": ["kind"],
        })
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "property.required_added")])
        self.assertEqual(report.changes[0].location, "requestBody.tags[].kind")


class TestReportAndValidation(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self) -> None:
        base = spec({"/b": get_op(), "/a": get_op()})
        cand = spec({})
        report = compare_openapi(base, cand)
        self.assertEqual([c.path for c in report.changes], ["/a", "/b"])

    def test_breaking_and_non_breaking_partitions(self) -> None:
        base = spec({"/pets": get_op()})
        cand = spec({"/pets": get_op(), "/owners": get_op()})
        removed = spec({})
        self.assertEqual(len(compare_openapi(base, cand).non_breaking_changes), 1)
        self.assertEqual(compare_openapi(base, cand).breaking_changes, ())
        self.assertEqual(len(compare_openapi(base, removed).breaking_changes), 1)

    def test_missing_paths_key_is_treated_as_empty(self) -> None:
        report = compare_openapi({"openapi": "3.0.3"}, spec({"/x": get_op()}))
        self.assertEqual(kinds(report), [(NON_BREAKING, "path.added")])

    def test_non_mapping_spec_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], spec({}))
        with self.assertRaises(TypeError):
            compare_openapi(spec({}), None)

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, spec({}))

    def test_malformed_parameter_raises_value_error(self) -> None:
        base = spec({"/pets": get_op(parameters=[{"in": "query"}])})
        cand = spec({"/pets": get_op()})
        with self.assertRaises(ValueError):
            compare_openapi(base, cand)


if __name__ == "__main__":
    unittest.main()
