"""Compare the documented interface of two OpenAPI 3.x dictionaries.

This is a subset comparator, not a spec validator. It compares operations,
parameter identities and requiredness, request bodies, response status codes,
media types, and schema properties, required fields, and enums. It follows
local JSON Pointer references, but does not fetch external references or
interpret schema composition, type changes, or status-code fallback rules.
"""

from collections.abc import Mapping
from typing import TypedDict
from urllib.parse import unquote

_HTTP_METHODS = frozenset(
    {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
)

class Change(TypedDict):
    path: str
    method: str
    location: str
    kind: str
    breaking: bool

class DiffResult(TypedDict):
    changes: list[Change]
    has_breaking_changes: bool

def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}

def _pointer(parent: str, *tokens: str) -> str:
    return parent + "".join(
        "/" + token.replace("~", "~0").replace("/", "~1") for token in tokens
    )

def _resolve(value: object, document: Mapping) -> Mapping | None:
    seen: set[str] = set()
    while isinstance(value, Mapping):
        if "$ref" not in value:
            return value
        ref = value["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#"):
            return None
        fragment = unquote(ref[1:])
        if fragment in seen or (fragment and not fragment.startswith("/")):
            return None
        seen.add(fragment)
        value = document
        for token in fragment.split("/")[1:]:
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, Mapping) and token in value:
                value = value[token]
            elif (
                isinstance(value, list)
                and token.isascii()
                and token.isdecimal()
                and len(token) <= len(str(len(value)))
                and (token == "0" or not token.startswith("0"))
                and int(token) < len(value)
            ):
                value = value[int(token)]
            else:
                return None
    return None

def _enum_key(value: object) -> tuple:
    """Use JSON equality: booleans aren't numbers, and object order is irrelevant."""
    if isinstance(value, Mapping):
        return ("object", tuple(sorted((k, _enum_key(v)) for k, v in value.items())))
    if isinstance(value, list):
        return ("array", tuple(map(_enum_key, value)))
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    return ("literal", value)

def _enum(schema: Mapping) -> set[tuple] | None:
    values = schema.get("enum")
    return {_enum_key(value) for value in values} if isinstance(values, list) else None

def _required(schema: Mapping) -> set[str]:
    values = schema.get("required")
    return {value for value in values if isinstance(value, str)} if isinstance(values, list) else set()

def _parameters(path_item: Mapping, operation: Mapping, document: Mapping) -> dict:
    effective = {}
    for owner in (path_item, operation):
        parameters = owner.get("parameters", [])
        if not isinstance(parameters, list):
            continue
        for value in parameters:
            parameter = _resolve(value, document)
            if parameter is None:
                continue
            name, where = parameter.get("name"), parameter.get("in")
            if isinstance(name, str) and isinstance(where, str):
                effective[where, name] = parameter
    return effective

class _OperationDiff:
    def __init__(self, base: Mapping, candidate: Mapping, path: str, method: str):
        self.base = base
        self.candidate = candidate
        self.path = path
        self.method = method.upper()
        self.changes: list[Change] = []
        self.active_schemas: set[tuple[int, int]] = set()

    def add(self, location: str, kind: str, breaking: bool) -> None:
        self.changes.append(
            Change(
                path=self.path,
                method=self.method,
                location=location,
                kind=kind,
                breaking=breaking,
            )
        )

    def schema(self, old_value: object, new_value: object, at: str, *, request: bool) -> None:
        old = _resolve(old_value, self.base)
        new = _resolve(new_value, self.candidate)
        if old is None or new is None:
            return
        pair = (id(old), id(new))
        if pair in self.active_schemas:
            return
        self.active_schemas.add(pair)
        try:
            self._schema(old, new, at, request=request)
        finally:
            self.active_schemas.remove(pair)

    def _schema(self, old: Mapping, new: Mapping, at: str, *, request: bool) -> None:
        old_enum, new_enum = _enum(old), _enum(new)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            self.add(_pointer(at, "enum"), "enum_narrowed", True)
        elif old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add(_pointer(at, "enum"), "enum_widened", False)

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        prefix = "request" if request else "response"
        for name in old_props.keys() - new_props.keys():
            self.add(_pointer(at, "properties", name), f"{prefix}_property_removed", True)
        for name in new_props.keys() - old_props.keys():
            if not request or name not in new_required - old_required:
                self.add(_pointer(at, "properties", name), f"{prefix}_property_added", False)
        if request:
            for name in new_required - old_required:
                self.add(_pointer(at, "properties", name), "request_property_required", True)
            for name in (old_required - new_required) & new_props.keys():
                self.add(_pointer(at, "properties", name), "request_property_optional", False)
        else:
            for name in (old_required - new_required) & new_props.keys():
                self.add(_pointer(at, "properties", name), "response_property_optional", True)
        for name in old_props.keys() & new_props.keys():
            self.schema(
                old_props[name], new_props[name], _pointer(at, "properties", name),
                request=request,
            )
        if "items" in old or "items" in new:
            self.schema(old.get("items", {}), new.get("items", {}), _pointer(at, "items"),
                        request=request)

    def content(self, old: Mapping, new: Mapping, at: str, *, request: bool) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media in old_content.keys() - new_content.keys():
            self.add(_pointer(at, "content", media), "media_type_removed", True)
        for media in new_content.keys() - old_content.keys():
            self.add(_pointer(at, "content", media), "media_type_added", False)
        for media in old_content.keys() & new_content.keys():
            self.schema(
                _mapping(old_content[media]).get("schema", {}),
                _mapping(new_content[media]).get("schema", {}),
                _pointer(at, "content", media, "schema"),
                request=request,
            )

    def parameters(self, old: dict, new: dict) -> None:
        for where, name in old.keys() | new.keys():
            key = (where, name)
            at = _pointer("", "parameters", where, name)
            before, after = old.get(key), new.get(key)
            if after is None:
                self.add(at, "parameter_removed", True)
                continue
            required = where == "path" or after.get("required") is True
            if before is None:
                self.add(at, "parameter_required" if required else "parameter_added", required)
                continue
            was_required = where == "path" or before.get("required") is True
            if required != was_required:
                self.add(at, "parameter_required" if required else "parameter_optional", required)
            self.schema(before.get("schema", {}), after.get("schema", {}),
                        _pointer(at, "schema"), request=True)
            self.content(before, after, at, request=True)

    def request_body(self, old: Mapping, new: Mapping) -> None:
        at = "/requestBody"
        if "requestBody" not in new:
            if "requestBody" in old:
                self.add(at, "request_body_removed", True)
            return
        after = _resolve(new["requestBody"], self.candidate)
        if after is None:
            return
        required = after.get("required") is True
        if "requestBody" not in old:
            self.add(at, "request_body_required" if required else "request_body_added", required)
            return
        before = _resolve(old["requestBody"], self.base)
        if before is None:
            return
        if required != (before.get("required") is True):
            self.add(at, "request_body_required" if required else "request_body_optional", required)
        self.content(before, after, at, request=True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        before = {str(code): value for code, value in _mapping(old.get("responses")).items()}
        after = {str(code): value for code, value in _mapping(new.get("responses")).items()}
        for code in before.keys() - after.keys():
            self.add(_pointer("", "responses", code), "response_status_removed", True)
        for code in after.keys() - before.keys():
            self.add(_pointer("", "responses", code), "response_status_added", False)
        for code in before.keys() & after.keys():
            old_response = _resolve(before[code], self.base)
            new_response = _resolve(after[code], self.candidate)
            if old_response is not None and new_response is not None:
                self.content(old_response, new_response, _pointer("", "responses", code),
                             request=False)

def compare_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return changes sorted by path, method, location, and kind.

    Locations are operation-relative JSON Pointers, with parameters keyed by
    ``in`` and name rather than their position in a parameter list. The empty
    pointer identifies an entire operation. A removed path is reported as one
    removal per HTTP method it exposed.
    """
    changes: list[Change] = []
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))
    for path in old_paths.keys() | new_paths.keys():
        if not isinstance(path, str) or not path.startswith("/"):
            continue
        old_item = _resolve(old_paths.get(path, {}), base)
        new_item = _resolve(new_paths.get(path, {}), candidate)
        if old_item is None or new_item is None:
            continue
        for method in (old_item.keys() | new_item.keys()) & _HTTP_METHODS:
            diff = _OperationDiff(base, candidate, path, method)
            if method not in new_item:
                diff.add("", "endpoint_removed", True)
            elif method not in old_item:
                diff.add("", "endpoint_added", False)
            else:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                diff.parameters(
                    _parameters(old_item, old_op, base),
                    _parameters(new_item, new_op, candidate),
                )
                diff.request_body(old_op, new_op)
                diff.responses(old_op, new_op)
            changes.extend(diff.changes)
    changes.sort(key=lambda c: (c["path"], c["method"], c["location"], c["kind"]))
    return DiffResult(
        changes=changes,
        has_breaking_changes=any(change["breaking"] for change in changes),
    )
