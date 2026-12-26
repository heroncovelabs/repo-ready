import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6a_177 import ChangeRecord, DiffReport, compare_openapi


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema):
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def _resp(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}], "responses": {"200": {"description": "ok"}}},
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path"}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _kinds(report):
    return [(c.kind, c.path, c.method, c.subject) for c in report.changes]


class TestIdentical(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        report = compare_openapi(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(report.changes, ())

    def test_empty_documents_have_no_changes(self) -> None:
        report = compare_openapi({}, {})
        self.assertEqual(report, DiffReport(changes=(), has_breaking_changes=False))


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        report = compare_openapi(BASE, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [("path_removed", "/health", None, None)])
        self.assertTrue(report.changes[0].breaking)

    def test_removed_method_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        report = compare_openapi(BASE, after)
        self.assertEqual(_kinds(report), [("method_removed", "/users", "post", None)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["responses"]["201"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report), [("response_status_removed", "/users", "post", "201")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_and_method_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        after["paths"]["/health"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [
                ("method_added", "/health", "put", None),
                ("path_added", "/new", None, None),
            ],
        )
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(report.breaking(), ())


class TestParameters(unittest.TestCase):
    def test_new_required_query_param_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "page", "in": "query", "required": True}
        )
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report), [("required_param_added", "/users", "get", "query:page")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_param_that_becomes_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report), [("required_param_added", "/users", "get", "query:limit")]
        )

    def test_new_optional_param_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "sort", "in": "query", "required": False}
        )
        report = compare_openapi(BASE, after)
        self.assertEqual(_kinds(report), [("param_added", "/users", "get", "query:sort")])
        self.assertFalse(report.has_breaking_changes)

    def test_new_path_parameter_is_always_required(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users/{id}"]["get"]["parameters"] = [
            {"name": "slug", "in": "path"}
        ]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [("required_param_added", "/users/{id}", "get", "path:slug")],
        )
        self.assertTrue(report.has_breaking_changes)


class TestRequestSchemas(unittest.TestCase):
    def _post(self, schema):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/users"]["post"].update(_body(schema))
        return spec

    def test_newly_required_request_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report), [("required_field_added", "/users", "post", "email")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_optional_request_field_added_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nick": {"type": "string"}},
        })
        report = compare_openapi(before, after)
        self.assertEqual(_kinds(report), [("request_field_added", "/users", "post", "nick")])
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_added_with_required_field_is_breaking(self) -> None:
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        before = copy.deepcopy(BASE)
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report), [("required_field_added", "/users", "post", "name")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_narrowed_request_enum_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]}}})
        after = self._post({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]}}})
        report = compare_openapi(before, after)
        self.assertEqual(_kinds(report), [("enum_narrowed", "/users", "post", "color")])
        self.assertTrue(report.has_breaking_changes)

    def test_widened_request_enum_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]}}})
        after = self._post({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]}}})
        report = compare_openapi(before, after)
        self.assertEqual(_kinds(report), [("enum_widened", "/users", "post", "color")])
        self.assertFalse(report.has_breaking_changes)


class TestResponseSchemas(unittest.TestCase):
    def _get(self, schema):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/users"]["get"]["responses"] = _resp(schema)
        return spec

    def test_removed_response_property_is_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        after = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", "/users", "get", "name")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_added_response_property_is_non_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        after = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [("response_property_added", "/users", "get", "name")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestNestedSchemas(unittest.TestCase):
    def _post(self, schema):
        spec = copy.deepcopy(BASE)
        spec["paths"]["/users"]["post"].update(_body(schema))
        return spec

    def test_nested_required_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}}}}})
        after = self._post({"type": "object", "properties": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"]}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report), [("required_field_added", "/users", "post", "address.zip")]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_nested_enum_narrowed_inside_array_items_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": ["a", "b"]}}}}}})
        after = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "object", "properties": {
                "kind": {"type": "string", "enum": ["a"]}}}}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report), [("enum_narrowed", "/users", "post", "tags[].kind")]
        )

    def test_nested_response_property_removed_is_breaking(self) -> None:
        spec_before = copy.deepcopy(BASE)
        spec_before["paths"]["/health"]["get"]["responses"] = _resp({
            "type": "object", "properties": {"db": {
                "type": "object", "properties": {
                    "up": {"type": "boolean"}, "ms": {"type": "integer"}}}}})
        spec_after = copy.deepcopy(spec_before)
        del spec_after["paths"]["/health"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["db"]["properties"]["ms"]
        report = compare_openapi(spec_before, spec_after)
        self.assertEqual(
            _kinds(report),
            [("response_property_removed", "/health", "get", "db.ms")],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_ref_to_components_schema_is_resolved(self) -> None:
        before = copy.deepcopy(BASE)
        before["components"] = {"schemas": {"User": {"type": "object", "properties": {
            "id": {"type": "integer"}}}}}
        before["paths"]["/users"]["post"].update(_body({"$ref": "#/components/schemas/User"}))
        after = copy.deepcopy(before)
        after["components"]["schemas"]["User"]["required"] = ["id"]
        report = compare_openapi(before, after)
        self.assertEqual(_kinds(report), [("required_field_added", "/users", "post", "id")])


class TestDeterminismAndErrors(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        del after["paths"]["/users"]["post"]
        first = compare_openapi(BASE, after)
        second = compare_openapi(BASE, copy.deepcopy(after))
        self.assertEqual(first, second)
        self.assertEqual(
            [c.path for c in first.changes], ["/health", "/users"]
        )
        self.assertTrue(all(isinstance(c, ChangeRecord) for c in first.changes))

    def test_change_to_dict(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        record = compare_openapi(BASE, after).changes[0]
        self.assertEqual(
            record.to_dict(),
            {
                "kind": "path_removed",
                "breaking": True,
                "path": "/health",
                "method": None,
                "subject": None,
                "message": "path /health was removed",
            },
        )

    def test_non_mapping_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], BASE)
        with self.assertRaises(TypeError):
            compare_openapi(BASE, 42)

    def test_invalid_json_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", BASE)

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, BASE)
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/x": "nope"}}, BASE)

    def test_non_local_ref_raises_value_error(self) -> None:
        bad = _spec({"/x": {"get": {"parameters": [{"$ref": "http://example.com/p.json"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_unresolved_ref_raises_value_error(self) -> None:
        bad = _spec({"/x": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_parameter_without_name_raises_value_error(self) -> None:
        bad = _spec({"/x": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)


if __name__ == "__main__":
    unittest.main()
