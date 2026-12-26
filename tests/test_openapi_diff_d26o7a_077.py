import copy
import unittest

from repo_ready.openapi_diff_d26o7a_077 import (
    CHANGE_KINDS,
    OpenApiChange,
    OpenApiDiffReport,
    compare_openapi_specs,
)


def _doc(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _json_body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _response(schema=None):
    resp = {"description": "ok"}
    if schema is not None:
        resp["content"] = {"application/json": {"schema": schema}}
    return resp


def _only(report, kind):
    """Return the single change of ``kind``; fail if there is not exactly one."""
    matches = [c for c in report.changes if c.kind == kind]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind!r}, got {report.changes}")
    return matches[0]


def _orders(schema_props, required=()):
    return {
        "type": "object",
        "properties": schema_props,
        "required": list(required),
    }


ORDER_SCHEMA = _orders({"id": {"type": "integer"}, "status": {"type": "string"}}, required=["id"])


def _base_doc():
    return _doc(
        {
            "/orders": {
                "get": {
                    "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                    "responses": {"200": _response(ORDER_SCHEMA)},
                },
                "post": {
                    "requestBody": _json_body(ORDER_SCHEMA, required=True),
                    "responses": {"201": _response(ORDER_SCHEMA)},
                },
            },
            "/orders/{id}": {
                "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}],
                "delete": {"responses": {"204": {"description": "gone"}}},
            },
        }
    )


class TestCatalog(unittest.TestCase):
    def test_every_kind_has_a_breaking_flag(self):
        for kind, breaking in CHANGE_KINDS.items():
            self.assertIsInstance(breaking, bool, kind)

    def test_identical_documents_have_no_changes(self):
        report = compare_openapi_specs(_base_doc(), copy.deepcopy(_base_doc()))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)
        self.assertIsInstance(report, OpenApiDiffReport)

    def test_non_mapping_input_raises(self):
        with self.assertRaises(TypeError):
            compare_openapi_specs("{}", _base_doc())
        with self.assertRaises(TypeError):
            compare_openapi_specs(_base_doc(), None)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        cand = _base_doc()
        del cand["paths"]["/orders/{id}"]
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/orders/{id}")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        cand = _base_doc()
        del cand["paths"]["/orders"]["post"]
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/orders", "post"))
        self.assertTrue(report.has_breaking_changes)

    def test_removed_status_code_is_breaking(self):
        cand = _base_doc()
        del cand["paths"]["/orders"]["post"]["responses"]["201"]
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "response_status_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses/201")

    def test_removed_response_body_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response()
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(_only(report, "response_body_removed").breaking)


class TestAdditions(unittest.TestCase):
    """Each of these additions is non-breaking."""

    def test_added_path_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/refunds"] = {"get": {"responses": {"200": _response()}}}
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "path_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.path, "/refunds")
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["put"] = {"responses": {"200": _response()}}
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "put")
        self.assertFalse(report.has_breaking_changes)

    def test_added_status_code_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["post"]["responses"]["409"] = {"description": "conflict"}
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "response_status_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.location, "responses/409")
        self.assertFalse(report.has_breaking_changes)

    def test_added_response_property_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders(
                {
                    "id": {"type": "integer"},
                    "status": {"type": "string"},
                    "note": {"type": "string"},
                },
                required=["id"],
            )
        )
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "response_field_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.location, "responses/200/schema/properties/note")
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_parameter_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"].append({"name": "cursor", "in": "query"})
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "parameter_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.location, "parameters/query/cursor")
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_request_field_is_not_breaking(self):
        cand = _base_doc()
        schema = _orders(
            {
                "id": {"type": "integer"},
                "status": {"type": "string"},
                "coupon": {"type": "string"},
            },
            required=["id"],
        )
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(schema, required=True)
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "request_field_added")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)


class TestNewlyRequiredParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "parameters/query/tenant")
        self.assertTrue(report.has_breaking_changes)

    def test_optional_parameter_made_required_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "parameter_made_required")
        self.assertTrue(change.breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_parameter_made_optional_is_not_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi_specs(base, _base_doc())
        change = _only(report, "parameter_made_optional")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_parameter_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"] = []
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "parameter_removed")
        self.assertFalse(change.breaking)

    def test_path_level_required_parameter_applies_to_every_operation(self):
        cand = _base_doc()
        cand["paths"]["/orders/{id}"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True, "schema": {"type": "string"}}
        )
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "required_parameter_added")
        self.assertTrue(change.breaking)
        self.assertEqual((change.path, change.method), ("/orders/{id}", "delete"))
        self.assertEqual(change.location, "parameters/query/tenant")

    def test_parameter_ref_is_resolved(self):
        base = _doc(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}], "responses": {}}}},
            components={"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}},
        )
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        report = compare_openapi_specs(base, cand)
        self.assertEqual(_only(report, "parameter_made_required").location, "parameters/query/limit")


class TestSchemaDiffs(unittest.TestCase):
    """Nested schema diffs, in both request and response direction."""

    def _post_with(self, schema, required=True):
        cand = _base_doc()
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(schema, required=required)
        return cand

    def test_new_required_request_field_is_breaking(self):
        schema = _orders(
            {"id": {"type": "integer"}, "status": {"type": "string"}, "sku": {"type": "string"}},
            required=["id", "sku"],
        )
        report = compare_openapi_specs(_base_doc(), self._post_with(schema))
        change = _only(report, "request_required_field_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody/schema/properties/sku")

    def test_optional_request_field_made_required_is_breaking(self):
        schema = _orders({"id": {"type": "integer"}, "status": {"type": "string"}}, required=["id", "status"])
        report = compare_openapi_specs(_base_doc(), self._post_with(schema))
        change = _only(report, "request_field_made_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody/schema/properties/status")

    def test_request_field_made_optional_is_not_breaking(self):
        schema = _orders({"id": {"type": "integer"}, "status": {"type": "string"}}, required=[])
        report = compare_openapi_specs(_base_doc(), self._post_with(schema))
        self.assertFalse(_only(report, "request_field_made_optional").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_removed_request_field_is_not_breaking(self):
        schema = _orders({"id": {"type": "integer"}}, required=["id"])
        report = compare_openapi_specs(_base_doc(), self._post_with(schema))
        self.assertFalse(_only(report, "request_field_removed").breaking)

    def test_removed_response_property_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer"}}, required=["id"])
        )
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses/200/schema/properties/status")

    def test_response_field_no_longer_required_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer"}, "status": {"type": "string"}}, required=[])
        )
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(_only(report, "response_field_made_optional").breaking)

    def test_response_field_newly_required_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer"}, "status": {"type": "string"}}, required=["id", "status"])
        )
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertFalse(_only(report, "response_field_made_required").breaking)

    def test_nested_object_field_removal_is_reported_at_depth(self):
        def order(address_props):
            return _orders(
                {
                    "id": {"type": "integer"},
                    "address": _orders(address_props, required=[]),
                },
                required=["id"],
            )

        base = _doc({"/o": {"get": {"responses": {"200": _response(order({"city": {"type": "string"}, "zip": {"type": "string"}}))}}}})
        cand = _doc({"/o": {"get": {"responses": {"200": _response(order({"city": {"type": "string"}}))}}}})
        report = compare_openapi_specs(base, cand)
        change = _only(report, "response_field_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "responses/200/schema/properties/address/properties/zip")

    def test_array_items_are_compared(self):
        base = _doc({"/l": {"get": {"responses": {"200": _response({"type": "array", "items": ORDER_SCHEMA})}}}})
        items = _orders({"id": {"type": "integer"}}, required=["id"])
        cand = _doc({"/l": {"get": {"responses": {"200": _response({"type": "array", "items": items})}}}})
        report = compare_openapi_specs(base, cand)
        change = _only(report, "response_field_removed")
        self.assertEqual(change.location, "responses/200/schema/items/properties/status")

    def test_ref_schemas_are_resolved_and_cycles_terminate(self):
        node = {
            "type": "object",
            "properties": {"name": {"type": "string"}, "child": {"$ref": "#/components/schemas/Node"}},
            "required": ["name"],
        }
        base = _doc(
            {"/n": {"post": {"requestBody": _json_body({"$ref": "#/components/schemas/Node"}, required=True), "responses": {}}}},
            components={"schemas": {"Node": node}},
        )
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["Node"]["properties"]["name"] = {"type": "integer"}
        report = compare_openapi_specs(base, cand)
        change = _only(report, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody/schema/properties/name")


class TestConstraintKinds(unittest.TestCase):
    def test_changed_request_field_type_is_breaking(self):
        cand = _base_doc()
        schema = _orders({"id": {"type": "string"}, "status": {"type": "string"}}, required=["id"])
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(schema, required=True)
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.detail, '"integer" -> "string"')

    def test_changed_response_field_type_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "string"}, "status": {"type": "string"}}, required=["id"])
        )
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(_only(report, "type_changed").breaking)

    def test_changed_parameter_type_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"][0]["schema"] = {"type": "string"}
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(_only(report, "type_changed").breaking)

    def test_request_enum_gaining_a_value_is_not_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["parameters"][0]["schema"] = {"type": "string", "enum": ["a", "b"]}
        cand = copy.deepcopy(base)
        cand["paths"]["/orders"]["get"]["parameters"][0]["schema"]["enum"] = ["a", "b", "c"]
        report = compare_openapi_specs(base, cand)
        change = _only(report, "enum_widened")
        self.assertFalse(change.breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["parameters"][0]["schema"] = {"type": "string", "enum": ["a", "b"]}
        cand = copy.deepcopy(base)
        del cand["paths"]["/orders"]["get"]["parameters"][0]["schema"]["enum"]
        report = compare_openapi_specs(base, cand)
        self.assertFalse(_only(report, "enum_removed").breaking)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["parameters"][0]["schema"] = {"type": "integer", "enum": [1, 2]}
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "enum_introduced")
        self.assertTrue(change.breaking)
        self.assertTrue(report.has_breaking_changes)

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        cand = _base_doc()
        schema = _orders(
            {"id": {"type": "integer"}, "status": {"type": "string", "enum": ["open"]}},
            required=["id"],
        )
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(schema, required=True)
        report = compare_openapi_specs(_base_doc(), cand)
        change = _only(report, "enum_introduced")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody/schema/properties/status")

    def test_request_enum_value_removed_is_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["parameters"][0]["schema"] = {"type": "string", "enum": ["a", "b"]}
        cand = copy.deepcopy(base)
        cand["paths"]["/orders"]["get"]["parameters"][0]["schema"]["enum"] = ["a"]
        report = compare_openapi_specs(base, cand)
        change = _only(report, "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.detail, 'removed ["b"]')

    def test_response_enum_narrowed_is_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer"}, "status": {"type": "string", "enum": ["open", "closed"]}}, required=["id"])
        )
        cand = copy.deepcopy(base)
        cand["paths"]["/orders"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["status"]["enum"] = ["open"]
        report = compare_openapi_specs(base, cand)
        self.assertTrue(_only(report, "enum_narrowed").breaking)

    def test_response_enum_introduced_is_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer", "enum": [1]}, "status": {"type": "string"}}, required=["id"])
        )
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(_only(report, "enum_introduced").breaking)

    def test_response_enum_widened_is_not_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["get"]["responses"]["200"] = _response(
            _orders({"id": {"type": "integer"}, "status": {"type": "string", "enum": ["open"]}}, required=["id"])
        )
        cand = copy.deepcopy(base)
        cand["paths"]["/orders"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["status"]["enum"] = ["open", "closed"]
        report = compare_openapi_specs(base, cand)
        self.assertFalse(_only(report, "enum_widened").breaking)


class TestRequestBody(unittest.TestCase):
    def test_request_body_became_required_is_breaking(self):
        base = _base_doc()
        base["paths"]["/orders"]["post"]["requestBody"] = _json_body(ORDER_SCHEMA, required=False)
        report = compare_openapi_specs(base, _base_doc())
        change = _only(report, "request_body_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.location, "requestBody")

    def test_request_body_added_optional_is_not_breaking(self):
        base = _base_doc()
        del base["paths"]["/orders"]["post"]["requestBody"]
        cand = _base_doc()
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(ORDER_SCHEMA, required=False)
        report = compare_openapi_specs(base, cand)
        self.assertFalse(_only(report, "request_body_added").breaking)

    def test_request_body_added_required_is_breaking(self):
        base = _base_doc()
        del base["paths"]["/orders"]["post"]["requestBody"]
        cand = _base_doc()
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(ORDER_SCHEMA, required=True)
        report = compare_openapi_specs(base, cand)
        self.assertTrue(_only(report, "request_body_required").breaking)

    def test_request_body_made_optional_is_not_breaking(self):
        cand = _base_doc()
        cand["paths"]["/orders"]["post"]["requestBody"] = _json_body(ORDER_SCHEMA, required=False)
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertFalse(_only(report, "request_body_made_optional").breaking)

    def test_request_body_removed_is_not_breaking(self):
        cand = _base_doc()
        del cand["paths"]["/orders"]["post"]["requestBody"]
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertFalse(_only(report, "request_body_removed").breaking)


class TestDeterminism(unittest.TestCase):
    def _mixed_change(self):
        cand = _base_doc()
        del cand["paths"]["/orders/{id}"]
        cand["paths"]["/zeta"] = {"get": {"responses": {"200": _response()}}}
        cand["paths"]["/orders"]["post"]["responses"]["409"] = {"description": "x"}
        del cand["paths"]["/orders"]["get"]
        cand["paths"]["/orders"]["get"] = {"responses": {"200": _response(ORDER_SCHEMA)}}
        return cand

    def test_changes_are_sorted_by_path_method_and_kind(self):
        report = compare_openapi_specs(_base_doc(), self._mixed_change())
        keys = [c.sort_key() for c in report.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(report.changes[0].path, "/orders")

    def test_same_inputs_give_identical_reports(self):
        first = compare_openapi_specs(_base_doc(), self._mixed_change())
        second = compare_openapi_specs(_base_doc(), self._mixed_change())
        self.assertEqual(first, second)
        self.assertEqual(first.changes, second.changes)

    def test_changes_are_immutable_records(self):
        report = compare_openapi_specs(_base_doc(), self._mixed_change())
        self.assertIsInstance(report.changes[0], OpenApiChange)
        self.assertIsInstance(report.changes, tuple)

    def test_gate_is_false_for_additive_only_changes(self):
        cand = _base_doc()
        cand["paths"]["/new"] = {"get": {"responses": {"200": _response()}}}
        report = compare_openapi_specs(_base_doc(), cand)
        self.assertTrue(report.changes)
        self.assertFalse(report.has_breaking_changes)

    def test_inputs_are_not_modified(self):
        base, cand = _base_doc(), self._mixed_change()
        base_copy, cand_copy = copy.deepcopy(base), copy.deepcopy(cand)
        compare_openapi_specs(base, cand)
        self.assertEqual(base, base_copy)
        self.assertEqual(cand, cand_copy)


if __name__ == "__main__":
    unittest.main()
