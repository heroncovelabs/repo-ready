import copy
import unittest

from repo_ready.openapi_diff_d26o7a_102 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    OpenApiDiffReport,
    compare_openapi,
)


def _doc(**paths):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def _op(**extra):
    op = {"responses": {"200": {"description": "ok"}}}
    op.update(extra)
    return op


def _kinds(report):
    return [(c.path, c.method, c.location, c.kind, c.severity) for c in report.changes]


def _body(schema, required=False):
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _resp(schema):
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


class IdenticalAndTypeTests(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = _doc(**{"/pets": {"get": _op()}})
        report = compare_openapi(base, copy.deepcopy(base))
        self.assertIsInstance(report, OpenApiDiffReport)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_non_dict_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi(None, {})
        with self.assertRaises(TypeError):
            compare_openapi({}, ["paths"])

    def test_missing_paths_are_treated_as_empty(self):
        report = compare_openapi({}, {})
        self.assertEqual(report.changes, ())


class EndpointTests(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc(**{"/pets": {"get": _op()}})
        report = compare_openapi(base, _doc())
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_kinds(report), [("/pets", "get", "", "endpoint_removed", BREAKING)])

    def test_removed_method_is_breaking_and_others_kept(self):
        base = _doc(**{"/pets": {"get": _op(), "post": _op()}})
        cand = _doc(**{"/pets": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("/pets", "post", "", "endpoint_removed", BREAKING)])

    def test_added_endpoint_is_non_breaking(self):
        base = _doc()
        cand = _doc(**{"/pets": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("/pets", "get", "", "endpoint_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_non_method_keys_are_ignored(self):
        base = _doc(**{"/pets": {"summary": "x", "get": _op()}})
        cand = _doc(**{"/pets": {"summary": "y", "get": _op()}})
        self.assertEqual(compare_openapi(base, cand).changes, ())


class ParameterTests(unittest.TestCase):
    def _with_params(self, *params):
        return _doc(**{"/pets": {"get": _op(parameters=list(params))}})

    def test_newly_required_param_is_breaking(self):
        base = self._with_params()
        cand = self._with_params({"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}})
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [("/pets", "get", "parameter[query:limit]", "required_parameter_added", BREAKING)],
        )

    def test_new_path_param_counts_as_required(self):
        base = self._with_params()
        cand = self._with_params({"name": "id", "in": "path", "schema": {"type": "string"}})
        self.assertEqual(compare_openapi(base, cand).changes[0].kind, "required_parameter_added")

    def test_additive_optional_param_is_non_breaking(self):
        base = self._with_params()
        cand = self._with_params({"name": "q", "in": "query", "schema": {"type": "string"}})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("/pets", "get", "parameter[query:q]", "parameter_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_param_became_required_is_breaking_and_back_is_not(self):
        opt = {"name": "q", "in": "query", "schema": {"type": "string"}}
        req = dict(opt, required=True)
        forward = compare_openapi(self._with_params(opt), self._with_params(req))
        self.assertEqual(forward.changes[0].kind, "parameter_became_required")
        self.assertTrue(forward.has_breaking_changes)
        backward = compare_openapi(self._with_params(req), self._with_params(opt))
        self.assertEqual(backward.changes[0].kind, "parameter_became_optional")
        self.assertFalse(backward.has_breaking_changes)

    def test_removed_param_is_non_breaking(self):
        base = self._with_params({"name": "q", "in": "query", "schema": {"type": "string"}})
        report = compare_openapi(base, self._with_params())
        self.assertEqual(report.changes[0].kind, "parameter_removed")
        self.assertFalse(report.has_breaking_changes)

    def test_param_ref_is_resolved(self):
        base = _doc(**{"/pets": {"get": _op(parameters=[{"$ref": "#/components/parameters/Limit"}])}})
        base["components"] = {"parameters": {"Limit": {"name": "limit", "in": "query", "schema": {"type": "integer"}}}}
        cand = copy.deepcopy(base)
        cand["components"]["parameters"]["Limit"]["required"] = True
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].kind, "parameter_became_required")


class RequestBodyTests(unittest.TestCase):
    def test_newly_required_request_field_is_breaking(self):
        base = _doc(**{"/pets": {"post": _op(requestBody=_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["tag"] = {"type": "string"}
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["tag"]
        report = compare_openapi(base, cand)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [("/pets", "post", "requestBody.tag", "required_field_added", BREAKING)],
        )

    def test_existing_field_became_required_is_breaking(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        base = _doc(**{"/pets": {"post": _op(requestBody=_body(schema))}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["required"] = ["name"]
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].kind, "field_became_required")
        self.assertTrue(report.has_breaking_changes)

    def test_additive_optional_field_is_non_breaking(self):
        base = _doc(**{"/pets": {"post": _op(requestBody=_body(
            {"type": "object", "properties": {"name": {"type": "string"}}}))}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"]["age"] = {"type": "integer"}
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("/pets", "post", "requestBody.age", "property_added", NON_BREAKING)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_body_added_required_is_breaking_optional_is_not(self):
        base = _doc(**{"/pets": {"post": _op()}})
        req = copy.deepcopy(base)
        req["paths"]["/pets"]["post"]["requestBody"] = _body({"type": "object"}, required=True)
        self.assertTrue(compare_openapi(base, req).has_breaking_changes)
        opt = copy.deepcopy(base)
        opt["paths"]["/pets"]["post"]["requestBody"] = _body({"type": "object"}, required=False)
        self.assertFalse(compare_openapi(base, opt).has_breaking_changes)

    def test_request_body_removed_is_non_breaking(self):
        base = _doc(**{"/pets": {"post": _op(requestBody=_body({"type": "object"}))}})
        report = compare_openapi(base, _doc(**{"/pets": {"post": _op()}}))
        self.assertEqual(report.changes[0].kind, "request_body_removed")
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_narrowed_is_breaking_and_widened_is_not(self):
        def make(values):
            return _doc(**{"/pets": {"post": _op(requestBody=_body(
                {"type": "object", "properties": {"kind": {"type": "string", "enum": values}}}))}})

        narrowed = compare_openapi(make(["cat", "dog"]), make(["cat"]))
        self.assertEqual(narrowed.changes[0].kind, "enum_narrowed")
        self.assertEqual(narrowed.changes[0].location, "requestBody.kind")
        self.assertTrue(narrowed.has_breaking_changes)
        widened = compare_openapi(make(["cat"]), make(["cat", "dog"]))
        self.assertEqual(widened.changes[0].kind, "enum_widened")
        self.assertFalse(widened.has_breaking_changes)


class ResponseTests(unittest.TestCase):
    def test_removed_status_code_is_breaking_added_is_not(self):
        base = _doc(**{"/pets": {"get": {"responses": {"200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = _doc(**{"/pets": {"get": {"responses": {"200": {"description": "ok"}}}}})
        removed = compare_openapi(base, cand)
        self.assertEqual(removed.changes[0].kind, "response_removed")
        self.assertEqual(removed.changes[0].location, "response[404]")
        self.assertTrue(removed.has_breaking_changes)
        added = compare_openapi(cand, base)
        self.assertEqual(added.changes[0].kind, "response_added")
        self.assertFalse(added.has_breaking_changes)

    def test_removed_response_property_is_breaking_added_is_not(self):
        base = _doc(**{"/pets": {"get": _op(responses=_resp(
            {"type": "object", "properties": {"id": {"type": "integer"}, "name": {"type": "string"}}}))}})
        cand = _doc(**{"/pets": {"get": _op(responses=_resp(
            {"type": "object", "properties": {"id": {"type": "integer"}}}))}})
        removed = compare_openapi(base, cand)
        self.assertEqual(
            _kinds(removed),
            [("/pets", "get", "response[200].name", "response_property_removed", BREAKING)],
        )
        added = compare_openapi(cand, base)
        self.assertEqual(added.changes[0].kind, "property_added")
        self.assertFalse(added.has_breaking_changes)

    def test_response_enum_narrowed_is_breaking(self):
        base = _doc(**{"/x": {"get": _op(responses=_resp({"type": "string", "enum": ["a", "b"]}))}})
        cand = _doc(**{"/x": {"get": _op(responses=_resp({"type": "string", "enum": ["a"]}))}})
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].kind, "enum_narrowed")
        self.assertTrue(report.has_breaking_changes)

    def test_enum_introduced_and_dropped(self):
        plain = _doc(**{"/x": {"get": _op(responses=_resp({"type": "string"}))}})
        enum = _doc(**{"/x": {"get": _op(responses=_resp({"type": "string", "enum": ["a"]}))}})
        self.assertEqual(compare_openapi(plain, enum).changes[0].kind, "enum_narrowed")
        self.assertEqual(compare_openapi(enum, plain).changes[0].kind, "enum_widened")


class NestedSchemaTests(unittest.TestCase):
    def test_nested_object_and_array_items_diff(self):
        base = _doc(**{"/o": {"get": _op(responses=_resp({
            "type": "object",
            "properties": {
                "owner": {"$ref": "#/components/schemas/Owner"},
                "tags": {"type": "array", "items": {"type": "object", "properties": {
                    "label": {"type": "string"}, "color": {"type": "string"}}}},
            },
        }))}})
        base["components"] = {"schemas": {"Owner": {"type": "object", "properties": {
            "name": {"type": "string"}, "email": {"type": "string"}}}}}
        cand = copy.deepcopy(base)
        del cand["components"]["schemas"]["Owner"]["properties"]["email"]
        del cand["paths"]["/o"]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["properties"]["tags"]["items"]["properties"]["color"]
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.location, c.kind, c.severity) for c in report.changes],
            [
                ("response[200].owner.email", "response_property_removed", BREAKING),
                ("response[200].tags[].color", "response_property_removed", BREAKING),
            ],
        )

    def test_nested_request_required_field_inside_ref(self):
        base = _doc(**{"/p": {"post": _op(requestBody=_body({"$ref": "#/components/schemas/P"}))}})
        base["components"] = {"schemas": {"P": {"type": "object", "properties": {
            "meta": {"type": "object", "properties": {"a": {"type": "string"}}}}}}}
        cand = copy.deepcopy(base)
        cand["components"]["schemas"]["P"]["properties"]["meta"]["required"] = ["a"]
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.location, c.kind) for c in report.changes],
            [("requestBody.meta.a", "field_became_required")],
        )

    def test_recursive_ref_terminates(self):
        base = _doc(**{"/n": {"get": _op(responses=_resp({"$ref": "#/components/schemas/Node"}))}})
        base["components"] = {"schemas": {"Node": {"type": "object", "properties": {
            "child": {"$ref": "#/components/schemas/Node"}}}}}
        cand = copy.deepcopy(base)
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_unresolvable_ref_does_not_crash(self):
        base = _doc(**{"/n": {"get": _op(responses=_resp({"$ref": "#/components/schemas/Missing"}))}})
        cand = _doc(**{"/n": {"get": _op(responses=_resp({"type": "object"}))}})
        self.assertEqual(compare_openapi(base, base).changes, ())
        compare_openapi(base, cand)


class DeterminismTests(unittest.TestCase):
    def test_changes_are_sorted_and_stable(self):
        base = _doc(
            **{
                "/b": {"get": _op(), "delete": _op()},
                "/a": {"get": _op(), "put": _op()},
            }
        )
        cand = _doc(**{"/a": {"get": _op()}})
        first = compare_openapi(base, cand)
        second = compare_openapi(copy.deepcopy(base), copy.deepcopy(cand))
        self.assertEqual(first.changes, second.changes)
        self.assertEqual(list(first.changes), sorted(first.changes))
        self.assertEqual(
            [(c.path, c.method) for c in first.changes],
            [("/a", "put"), ("/b", "delete"), ("/b", "get")],
        )
        self.assertIsInstance(first.changes[0], ChangeRecord)

    def test_breaking_property_filters_only_breaking(self):
        base = _doc(**{"/a": {"get": _op()}, "/b": {"get": _op()}})
        cand = _doc(**{"/a": {"get": _op()}, "/c": {"get": _op()}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.breaking), 1)
        self.assertEqual(report.breaking[0].path, "/b")
        self.assertTrue(report.has_breaking_changes)


if __name__ == "__main__":
    unittest.main()
