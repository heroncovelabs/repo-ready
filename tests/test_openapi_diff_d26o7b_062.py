import copy
import unittest

from repo_ready.openapi_diff_d26o7b_062 import (
    HTTP_METHODS,
    OpenApiDiffReport,
    compare_openapi_documents,
)


def _doc(paths, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}
    if components is not None:
        doc["components"] = components
    return doc


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


BASE = _doc(
    {
        "/items": {
            "get": {
                "parameters": [{"name": "limit", "in": "query", "schema": {"type": "integer"}}],
                "responses": {
                    "200": _resp({"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}}),
                    "404": {"description": "missing"},
                },
            },
            "post": {
                "requestBody": _body({"type": "object", "properties": {"title": {"type": "string"}}}),
                "responses": {"201": {"description": "created"}},
            },
        },
    }
)


def _with(mutator):
    doc = copy.deepcopy(BASE)
    mutator(doc)
    return doc


def _changes(report, kind):
    return [c for c in report.changes if c.kind == kind]


def _only(report, kind):
    found = _changes(report, kind)
    assert len(found) == 1, [c.kind for c in report.changes]
    return found[0]


class TestIdentityAndReport(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        report = compare_openapi_documents(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi_documents("{}", BASE)
        with self.assertRaises(TypeError):
            compare_openapi_documents(BASE, None)

    def test_http_methods_constant_covers_operations(self):
        self.assertIn("patch", HTTP_METHODS)
        self.assertIn("trace", HTTP_METHODS)

    def test_output_is_sorted_and_independent_of_key_order(self):
        def mutate(doc):
            doc["paths"]["/zeta"] = {"get": {}}
            doc["paths"]["/alpha"] = {"get": {}}
            del doc["paths"]["/items"]["post"]

        forward = compare_openapi_documents(BASE, _with(mutate))
        reordered_base = copy.deepcopy(BASE)
        reordered_base["paths"] = dict(reversed(list(reordered_base["paths"].items())))
        reordered = compare_openapi_documents(reordered_base, _with(mutate))
        self.assertEqual(forward.changes, reordered.changes)
        keys = [(c.path, c.method or "", c.target or "", c.kind, c.message) for c in forward.changes]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual([c.path for c in forward.changes], sorted(c.path for c in forward.changes))

    def test_to_dict_reports_verdict_and_changes(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"].pop("/items")))
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report, OpenApiDiffReport)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"].pop("/items")))
        change = _only(report, "path_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.path, "/items")
        self.assertTrue(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"]["/items"].pop("post")))
        change = _only(report, "operation_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.method, "post")

    def test_removed_status_code_is_breaking(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"]["/items"]["get"]["responses"].pop("404")))
        change = _only(report, "response_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:404")

    def test_removed_response_property_is_breaking(self):
        def mutate(doc):
            del doc["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["name"]

        report = compare_openapi_documents(BASE, _with(mutate))
        change = _only(report, "property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:200:application/json.name")


class TestRequiredAdditions(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["parameters"].append({"name": "key", "in": "header", "required": True})

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "parameter_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:header:key")

    def test_optional_parameter_made_required_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["parameters"][0]["required"] = True

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "parameter_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:query:limit")

    def test_new_required_request_field_is_breaking(self):
        def mutate(doc):
            schema = doc["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            schema["properties"]["owner"] = {"type": "string"}
            schema["required"] = ["owner"]

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "field_required_added")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.owner")

    def test_existing_request_field_made_required_is_breaking(self):
        def mutate(doc):
            schema = doc["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            schema["required"] = ["title"]

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "field_made_required")
        self.assertTrue(change.breaking)

    def test_request_body_became_required_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["post"]["requestBody"]["required"] = True

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "request_body_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body")

    def test_required_request_body_added_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["requestBody"] = _body({"type": "object"}, required=True)

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "request_body_required")
        self.assertTrue(change.breaking)


class TestNonBreakingAdditions(unittest.TestCase):
    def test_added_path_is_non_breaking(self):
        def mutate(doc):
            doc["paths"]["/new"] = {"get": {"responses": {"200": {"description": "ok"}}}}

        report = compare_openapi_documents(BASE, _with(mutate))
        self.assertFalse(_only(report, "path_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_non_breaking(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"]["/items"].update(delete={})))
        change = _only(report, "operation_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.method, "delete")

    def test_added_status_code_is_non_breaking(self):
        report = compare_openapi_documents(
            BASE, _with(lambda d: d["paths"]["/items"]["get"]["responses"].update({"500": {"description": "x"}}))
        )
        change = _only(report, "response_added")
        self.assertFalse(change.breaking)
        self.assertEqual(change.target, "response:500")

    def test_added_response_property_is_non_breaking(self):
        def mutate(doc):
            schema = doc["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
            schema["properties"]["extra"] = {"type": "string"}

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "property_added")
        self.assertFalse(change.breaking)

    def test_added_optional_request_field_is_non_breaking(self):
        def mutate(doc):
            schema = doc["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            schema["properties"]["note"] = {"type": "string"}

        report = compare_openapi_documents(BASE, _with(mutate))
        self.assertFalse(_only(report, "field_added").breaking)
        self.assertFalse(report.has_breaking_changes)

    def test_added_optional_parameter_is_non_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["parameters"].append({"name": "q", "in": "query"})

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "parameter_added")
        self.assertFalse(change.breaking)

    def test_removed_optional_parameter_is_non_breaking(self):
        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"]["/items"]["get"].update(parameters=[])))
        self.assertFalse(_only(report, "parameter_removed").breaking)

    def test_parameter_became_optional_is_non_breaking(self):
        def base_required(doc):
            doc["paths"]["/items"]["get"]["parameters"][0]["required"] = True

        base = _with(base_required)
        report = compare_openapi_documents(base, BASE)
        change = _only(report, "parameter_optional")
        self.assertFalse(change.breaking)

    def test_request_field_became_optional_is_non_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"].update(required=["title"]))
        report = compare_openapi_documents(base, BASE)
        change = _only(report, "field_made_optional")
        self.assertFalse(change.breaking)

    def test_request_body_optional_or_removed_is_non_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["post"].update(requestBody=_body({"type": "object"}, required=True)))
        report = compare_openapi_documents(base, BASE)
        self.assertFalse(_only(report, "request_body_optional").breaking)

        report = compare_openapi_documents(BASE, _with(lambda d: d["paths"]["/items"]["post"].pop("requestBody")))
        self.assertFalse(_only(report, "request_body_removed").breaking)

    def test_request_enum_gained_value_is_non_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a"]}))
        candidate = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a", "b"]}))
        change = _only(compare_openapi_documents(base, candidate), "enum_widened")
        self.assertFalse(change.breaking)

    def test_request_enum_removed_altogether_is_non_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a"]}))
        change = _only(compare_openapi_documents(base, BASE), "enum_removed")
        self.assertFalse(change.breaking)

    def test_response_enum_widened_is_non_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"].update(enum=["a"]))
        candidate = _with(lambda d: d["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"].update(enum=["a", "b"]))
        self.assertFalse(_only(compare_openapi_documents(base, candidate), "enum_widened").breaking)


class TestTypeAndEnumNarrowing(unittest.TestCase):
    def test_parameter_type_changed_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["parameters"][0]["schema"] = {"type": "string"}

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:query:limit")

    def test_request_field_type_changed_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["title"]["type"] = "integer"

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "type_changed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.title")

    def test_response_property_type_changed_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"]["type"] = "integer"

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "type_changed")
        self.assertTrue(change.breaking)

    def test_request_enum_narrowed_is_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a", "b"]}))
        candidate = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a"]}))
        change = _only(compare_openapi_documents(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_response_enum_narrowed_is_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"].update(enum=["a", "b"]))
        candidate = _with(lambda d: d["paths"]["/items"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["id"].update(enum=["a"]))
        change = _only(compare_openapi_documents(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)

    def test_enum_added_to_parameter_that_had_none_is_breaking(self):
        base = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string"}))
        candidate = _with(lambda d: d["paths"]["/items"]["get"]["parameters"][0].update(schema={"type": "string", "enum": ["a"]}))
        change = _only(compare_openapi_documents(base, candidate), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "parameter:query:limit")

    def test_enum_added_to_request_field_that_had_none_is_breaking(self):
        def mutate(doc):
            doc["paths"]["/items"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["title"]["enum"] = ["x"]

        change = _only(compare_openapi_documents(BASE, _with(mutate)), "enum_narrowed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.title")


class TestNestedAndReferences(unittest.TestCase):
    def test_nested_request_field_required_addition_is_reported_with_nested_path(self):
        base = _doc({"/o": {"post": {"requestBody": _body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {"zip": {"type": "string"}}}},
        })}}})
        candidate = copy.deepcopy(base)
        address = candidate["paths"]["/o"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["address"]
        address["required"] = ["zip"]
        change = _only(compare_openapi_documents(base, candidate), "field_made_required")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "request_body:application/json.address.zip")

    def test_removed_property_inside_array_items_is_breaking(self):
        base = _doc({"/l": {"get": {"responses": {"200": _resp({
            "type": "array",
            "items": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}},
        })}}}})
        candidate = copy.deepcopy(base)
        del candidate["paths"]["/l"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["items"]["properties"]["b"]
        change = _only(compare_openapi_documents(base, candidate), "property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:200:application/json[].b")

    def test_local_refs_are_resolved_on_each_side(self):
        components = {"schemas": {"Item": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        base = _doc({"/r": {"get": {"responses": {"200": _resp({"$ref": "#/components/schemas/Item"})}}}}, components)
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Item"]["properties"].pop("id")
        change = _only(compare_openapi_documents(base, candidate), "property_removed")
        self.assertTrue(change.breaking)
        self.assertEqual(change.target, "response:200:application/json.id")

    def test_recursive_schema_terminates(self):
        components = {"schemas": {"Node": {"type": "object", "properties": {
            "value": {"type": "string"},
            "child": {"$ref": "#/components/schemas/Node"},
        }}}}
        base = _doc({"/n": {"post": {"requestBody": _body({"$ref": "#/components/schemas/Node"})}}}, components)
        candidate = copy.deepcopy(base)
        candidate["components"]["schemas"]["Node"]["properties"]["value"]["type"] = "integer"
        report = compare_openapi_documents(base, candidate)
        self.assertEqual([c.kind for c in report.changes], ["type_changed"])
        self.assertTrue(report.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
