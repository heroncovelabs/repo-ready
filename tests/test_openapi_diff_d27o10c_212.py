import json
import unittest

from repo_ready.openapi_diff_d27o10c_212 import ApiChange, compare_openapi


def _doc(paths=None, components=None):
    doc = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths or {}}
    if components is not None:
        doc["components"] = components
    return doc


def _op(method="get", parameters=None, request=None, responses=None):
    op = {"responses": responses if responses is not None else {"200": _json_resp({"type": "object"})}}
    if parameters is not None:
        op["parameters"] = parameters
    if request is not None:
        op["requestBody"] = request
    return {method: op}


def _json_resp(schema):
    return {"description": "ok", "content": {"application/json": {"schema": schema}}}


def _body(schema, required=None):
    body = {"content": {"application/json": {"schema": schema}}}
    if required is not None:
        body["required"] = required
    return body


def _query(name="limit", required=None, schema=None):
    param = {"name": name, "in": "query", "schema": schema or {"type": "integer"}}
    if required is not None:
        param["required"] = required
    return param


def _kinds(report):
    return [(c.kind, c.breaking) for c in report.changes]


def _find(report, kind):
    matches = [c for c in report.changes if c.kind == kind]
    assert len(matches) == 1, [c.kind for c in report.changes]
    return matches[0]


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self):
        base = _doc({"/a": _op(), "/b": _op()})
        cand = _doc({"/a": _op()})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("path_removed", True)])
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(report.changes[0].path, "/b")

    def test_removed_method_is_breaking(self):
        base = _doc({"/a": {**_op("get"), **_op("delete")}})
        cand = _doc({"/a": _op("get")})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("operation_removed", True)])
        self.assertEqual(report.changes[0].method, "delete")

    def test_removed_status_code_is_breaking(self):
        base = _doc({"/a": _op(responses={"200": _json_resp({"type": "object"}), "404": {"description": "nf"}})})
        cand = _doc({"/a": _op(responses={"200": _json_resp({"type": "object"})})})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_removed", True)])
        self.assertEqual(report.changes[0].target, "response 404")

    def test_removed_response_property_is_breaking(self):
        base = _doc({"/a": _op(responses={"200": _json_resp(
            {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})})})
        cand = _doc({"/a": _op(responses={"200": _json_resp(
            {"type": "object", "properties": {"id": {"type": "string"}}})})})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertEqual(report.changes[0].target, "response 200 application/json.name")

    def test_removed_media_type_is_breaking(self):
        base = _doc({"/a": _op(request=_body({"type": "object"}))})
        base["paths"]["/a"]["get"]["requestBody"]["content"]["application/xml"] = {"schema": {"type": "object"}}
        cand = _doc({"/a": _op(request=_body({"type": "object"}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("media_type_removed", True)])


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = _doc({"/a": _op(parameters=[])})
        cand = _doc({"/a": _op(parameters=[_query("q", required=True)])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])

    def test_new_path_parameter_is_breaking(self):
        base = _doc({"/a/{id}": _op(parameters=[])})
        cand = _doc({"/a/{id}": _op(parameters=[{"name": "id", "in": "path", "schema": {"type": "string"}}])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("required_parameter_added", True)])

    def test_optional_parameter_made_required_is_breaking(self):
        base = _doc({"/a": _op(parameters=[_query(required=False)])})
        cand = _doc({"/a": _op(parameters=[_query(required=True)])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_required", True)])

    def test_new_required_request_field_is_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object", "properties": {"a": {"type": "string"}}}))})
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["b"]}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("required_field_added", True)])
        self.assertEqual(report.changes[0].target, "request body application/json.b")

    def test_existing_request_field_made_required_is_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object", "properties": {"a": {"type": "string"}}}))})
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("field_made_required", True)])

    def test_request_body_added_as_required_is_breaking(self):
        base = _doc({"/a": _op("post")})
        cand = _doc({"/a": _op("post", request=_body({"type": "object"}, required=True))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_added_required", True)])

    def test_request_body_made_required_is_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object"}, required=False))})
        cand = _doc({"/a": _op("post", request=_body({"type": "object"}, required=True))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_made_required", True)])


class TestAdditiveNonBreaking(unittest.TestCase):
    def test_optional_request_field_added_is_not_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object", "properties": {"a": {"type": "string"}}}))})
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}, "c": {"type": "integer"}}}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("optional_field_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_added_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[])})
        cand = _doc({"/a": _op(parameters=[_query("q", required=False)])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("optional_parameter_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_path_is_not_breaking(self):
        report = compare_openapi(_doc({"/a": _op()}), _doc({"/a": _op(), "/b": _op()}))
        self.assertEqual(_kinds(report), [("path_added", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_added_method_is_not_breaking(self):
        report = compare_openapi(_doc({"/a": _op("get")}), _doc({"/a": {**_op("get"), **_op("put")}}))
        self.assertEqual(_kinds(report), [("operation_added", False)])
        self.assertEqual(report.changes[0].method, "put")

    def test_added_status_code_is_not_breaking(self):
        base = _doc({"/a": _op()})
        cand = _doc({"/a": _op(responses={"200": _json_resp({"type": "object"}), "201": {"description": "c"}})})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_added", False)])

    def test_added_response_property_is_not_breaking(self):
        base = _doc({"/a": _op(responses={"200": _json_resp({"type": "object", "properties": {"id": {"type": "string"}}})})})
        cand = _doc({"/a": _op(responses={"200": _json_resp({"type": "object", "properties": {
            "id": {"type": "string"}, "extra": {"type": "string"}}})})})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_added", False)])

    def test_added_request_body_is_not_breaking(self):
        base = _doc({"/a": _op("post")})
        cand = _doc({"/a": _op("post", request=_body({"type": "object"}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_added", False)])

    def test_removed_request_body_is_not_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object"}))})
        cand = _doc({"/a": _op("post")})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_removed", False)])

    def test_request_body_made_optional_is_not_breaking(self):
        base = _doc({"/a": _op("post", request=_body({"type": "object"}, required=True))})
        cand = _doc({"/a": _op("post", request=_body({"type": "object"}, required=False))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("request_body_made_optional", False)])

    def test_required_parameter_made_optional_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[_query(required=True)])})
        cand = _doc({"/a": _op(parameters=[_query(required=False)])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_made_optional", False)])

    def test_removed_parameter_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[_query("q")])})
        cand = _doc({"/a": _op(parameters=[])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("parameter_removed", False)])

    def test_request_field_made_optional_is_not_breaking(self):
        base = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}))})
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}}}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("field_made_optional", False)])

    def test_removed_request_field_is_not_breaking(self):
        base = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}}))})
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"a": {"type": "string"}}}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("field_removed", False)])


class TestEnumsAndTypes(unittest.TestCase):
    def _request_enum(self, values):
        return _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"state": {"type": "string", "enum": values}}}))})

    def test_request_enum_gained_value_is_not_breaking(self):
        report = compare_openapi(self._request_enum(["a", "b"]), self._request_enum(["a", "b", "c"]))
        self.assertEqual(_kinds(report), [("enum_widened", False)])
        self.assertFalse(report.has_breaking_changes)

    def test_request_enum_removed_altogether_is_not_breaking(self):
        base = self._request_enum(["a", "b"])
        cand = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"state": {"type": "string"}}}))})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_removed", False)])

    def test_request_enum_narrowed_is_breaking(self):
        report = compare_openapi(self._request_enum(["a", "b"]), self._request_enum(["a"]))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])
        self.assertTrue(report.has_breaking_changes)

    def test_response_enum_narrowed_is_breaking(self):
        def doc(values):
            return _doc({"/a": _op(responses={"200": _json_resp({
                "type": "object", "properties": {"state": {"type": "string", "enum": values}}})})})
        report = compare_openapi(doc(["a", "b"]), doc(["a"]))
        self.assertEqual(_kinds(report), [("enum_narrowed", True)])

    def test_enum_added_to_request_field_without_enum_is_breaking(self):
        base = _doc({"/a": _op("post", request=_body({
            "type": "object", "properties": {"state": {"type": "string"}}}))})
        report = compare_openapi(base, self._request_enum(["a"]))
        self.assertEqual(_kinds(report), [("enum_added", True)])

    def test_enum_added_to_parameter_without_enum_is_breaking(self):
        base = _doc({"/a": _op(parameters=[_query("state", schema={"type": "string"})])})
        cand = _doc({"/a": _op(parameters=[_query("state", schema={"type": "string", "enum": ["x"]})])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_added", True)])
        self.assertEqual(report.changes[0].target, "parameter query/state")

    def test_parameter_enum_gained_value_is_not_breaking(self):
        base = _doc({"/a": _op(parameters=[_query("state", schema={"type": "string", "enum": ["x"]})])})
        cand = _doc({"/a": _op(parameters=[_query("state", schema={"type": "string", "enum": ["x", "y"]})])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("enum_widened", False)])

    def test_type_changed_is_breaking(self):
        base = _doc({"/a": _op(parameters=[_query("n", schema={"type": "integer"})])})
        cand = _doc({"/a": _op(parameters=[_query("n", schema={"type": "string"})])})
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("type_changed", True)])


class TestNestedAndRefs(unittest.TestCase):
    def test_nested_request_field_in_object_and_array_items(self):
        def doc(item_required):
            item = {"type": "object", "properties": {"sku": {"type": "string"}}}
            if item_required:
                item["required"] = ["sku"]
            return _doc({"/a": _op("post", request=_body({
                "type": "object",
                "properties": {"order": {"type": "object", "properties": {
                    "lines": {"type": "array", "items": item}}}}}))})
        report = compare_openapi(doc(False), doc(True))
        self.assertEqual(_kinds(report), [("field_made_required", True)])
        self.assertEqual(report.changes[0].target, "request body application/json.order.lines[].sku")

    def test_nested_response_property_removed_through_ref(self):
        components = {"schemas": {"User": {"type": "object", "properties": {
            "id": {"type": "string"}, "email": {"type": "string"}}}}}
        base = _doc({"/a": _op(responses={"200": _json_resp({"$ref": "#/components/schemas/User"})})}, components)
        cand_components = {"schemas": {"User": {"type": "object", "properties": {"id": {"type": "string"}}}}}
        cand = _doc({"/a": _op(responses={"200": _json_resp({"$ref": "#/components/schemas/User"})})}, cand_components)
        report = compare_openapi(base, cand)
        self.assertEqual(_kinds(report), [("response_property_removed", True)])
        self.assertEqual(report.changes[0].target, "response 200 application/json.email")

    def test_recursive_schema_terminates(self):
        node = {"type": "object", "properties": {"name": {"type": "string"}}}
        node["properties"]["child"] = node
        base = _doc({"/a": _op(responses={"200": _json_resp(node)})})
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())


class TestReportContract(unittest.TestCase):
    def _mixed(self):
        base = _doc({
            "/z": _op("get", parameters=[_query("q")]),
            "/a": {**_op("get"), **_op("delete")},
        })
        cand = _doc({
            "/a": _op("get", parameters=[_query("q", required=True)]),
            "/m": _op(),
        })
        return base, cand

    def test_changes_are_sorted_and_deterministic(self):
        base, cand = self._mixed()
        first = compare_openapi(base, cand)
        second = compare_openapi(json.loads(json.dumps(base)), json.loads(json.dumps(cand)))
        self.assertEqual(first, second)
        self.assertEqual([c.path for c in first.changes], sorted(c.path for c in first.changes))
        self.assertTrue(all(isinstance(c, ApiChange) for c in first.changes))

    def test_accepts_json_text(self):
        base, cand = self._mixed()
        self.assertEqual(
            compare_openapi(json.dumps(base), json.dumps(cand)),
            compare_openapi(base, cand),
        )

    def test_identical_documents_have_no_changes(self):
        base, _ = self._mixed()
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_has_breaking_changes_gate(self):
        base = _doc({"/a": _op()})
        self.assertTrue(compare_openapi(base, _doc({})).has_breaking_changes)
        self.assertFalse(compare_openapi(base, _doc({"/a": _op(), "/b": _op()})).has_breaking_changes)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(TypeError):
            compare_openapi([], _doc())
        with self.assertRaises(ValueError):
            compare_openapi("{not json", _doc())
        with self.assertRaises(ValueError):
            compare_openapi(_doc({"/a": _op()}), _doc({"/a": _op(parameters=[{"in": "query"}])}))
        with self.assertRaises(ValueError):
            compare_openapi(
                _doc({"/a": _op("post", request={"$ref": "http://elsewhere#/x"})}),
                _doc({"/a": _op("post")}),
            )


if __name__ == "__main__":
    unittest.main()
