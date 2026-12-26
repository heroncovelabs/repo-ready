"""Compare a subset of two parsed OpenAPI 3.x documents.

The comparison covers operations, parameters, request bodies, and responses.
Schemas are compared by declared properties, required names, enums, and array
items. Local JSON Pointer references are supported; external references,
schema composition, and other validation keywords are outside this subset.

This is a contract diff, not a full schema compatibility proof. For example,
narrowing a declared enum is reported as breaking in either direction, and
removing a declared property is breaking even if a schema permits extra keys.
"""

from collections.abc import Mapping
from typing import TypedDict
from urllib.parse import unquote

class Change(TypedDict):
    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

class DiffResult(TypedDict):
    changes: list[Change]
    has_breaking_changes: bool

_HTTP_METHODS = ("delete", "get", "head", "options", "patch", "post", "put", "trace")
_EMPTY: Mapping = {}

def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else _EMPTY

def _location(parent: str, *parts: str) -> str:
    return parent + "".join("/" + part.replace("~", "~0").replace("/", "~1") for part in parts)

def _resolve(document: Mapping, value: object) -> Mapping | None:
    """Resolve a local reference chain; return None for unavailable targets."""
    node = _mapping(value)
    seen: set[str] = set()
    while "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return None
        seen.add(ref)
        target: object = document
        for part in unquote(ref[2:]).split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, Mapping) and key in target:
                target = target[key]
            elif isinstance(target, list) and key.isascii() and key.isdecimal():
                index = int(key)
                if index >= len(target):
                    return None
                target = target[index]
            else:
                return None
        if not isinstance(target, Mapping):
            return None
        node = target
    return node

def _parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict:
    result = {}
    # Operation parameters override path parameters with the same (in, name).
    for owner in (path_item, operation):
        for raw in owner.get("parameters", ()):
            param = _resolve(document, raw)
            if param is None:
                continue
            where, name = param.get("in"), param.get("name")
            if isinstance(where, str) and isinstance(name, str):
                result[where, name] = param
    return result

def _required(schema: Mapping) -> set[str]:
    return {name for name in schema.get("required", ()) if isinstance(name, str)}

def _enum_key(value: object) -> tuple:
    """Hash a JSON value without conflating booleans and numbers."""
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, list):
        return ("array", tuple(_enum_key(item) for item in value))
    if isinstance(value, Mapping):
        return ("object", frozenset((key, _enum_key(item)) for key, item in value.items()))
    return ("scalar", value)

def _enum(schema: Mapping) -> set[tuple] | None:
    values = schema.get("enum")
    if not isinstance(values, list):
        return None
    return {_enum_key(value) for value in values}

class _OperationDiff:
    def __init__(
        self, base: Mapping, candidate: Mapping, path: str, method: str, changes: list[Change]
    ) -> None:
        self.base = base
        self.candidate = candidate
        self.path = path
        self.method = method
        self.changes = changes

    def add(self, kind: str, location: str, breaking: bool, message: str) -> None:
        self.changes.append(
            Change(
                path=self.path,
                method=self.method,
                location=location,
                kind=kind,
                breaking=breaking,
                message=message,
            )
        )

    def schema(
        self,
        old_raw: object,
        new_raw: object,
        location: str,
        *,
        request: bool,
        ancestors: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old_raw)
        new = _resolve(self.candidate, new_raw)
        if old is None or new is None:
            return
        pair = (id(old), id(new))
        if pair in ancestors:
            return
        ancestors = ancestors | {pair}

        old_enum, new_enum = _enum(old), _enum(new)
        if new_enum is not None and (old_enum is None or old_enum - new_enum):
            self.add("enum_narrowed", _location(location, "enum"), True, "Enum excludes previously allowed values.")
        if old_enum is not None and (new_enum is None or new_enum - old_enum):
            self.add("enum_widened", _location(location, "enum"), False, "Enum allows additional values.")

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required, new_required = _required(old), _required(new)
        fields = old_props.keys() | new_props.keys() | old_required | new_required
        for field in sorted(fields):
            field_location = _location(location, "properties", field)
            if field not in new_props and field in old_props:
                self.add("property_removed", field_location, True, f"Property {field!r} was removed.")
                if field not in new_required - old_required:
                    continue
            if field in new_props and field not in old_props:
                if not (request and field in new_required - old_required):
                    self.add("property_added", field_location, False, f"Property {field!r} was added.")
            if field in new_required - old_required:
                self.add("property_now_required", field_location, request, f"Property {field!r} is now required.")
            elif field in old_required - new_required and (
                field in old_props and field in new_props or field not in old_props
            ):
                self.add("property_no_longer_required", field_location, not request, f"Property {field!r} is no longer required.")
            if field in old_props and field in new_props:
                self.schema(
                    old_props[field], new_props[field], field_location,
                    request=request, ancestors=ancestors,
                )
        if "items" in old or "items" in new:
            self.schema(
                old.get("items"), new.get("items"), _location(location, "items"),
                request=request, ancestors=ancestors,
            )

    def content(self, old: Mapping, new: Mapping, location: str, *, request: bool) -> None:
        old_media = _mapping(old.get("content"))
        new_media = _mapping(new.get("content"))
        for media in sorted(old_media.keys() | new_media.keys()):
            media_location = _location(location, "content", media)
            if media not in new_media:
                self.add("media_type_removed", media_location, True, f"Media type {media!r} was removed.")
            elif media not in old_media:
                self.add("media_type_added", media_location, False, f"Media type {media!r} was added.")
            else:
                self.schema(
                    _mapping(old_media[media]).get("schema"),
                    _mapping(new_media[media]).get("schema"),
                    _location(media_location, "schema"),
                    request=request,
                )

    def parameters(self, old_path: Mapping, new_path: Mapping, old: Mapping, new: Mapping) -> None:
        old_params = _parameters(self.base, old_path, old)
        new_params = _parameters(self.candidate, new_path, new)
        for where, name in sorted(old_params.keys() | new_params.keys()):
            key = (where, name)
            location = _location("", "parameters", where, name)
            if key not in new_params:
                self.add("parameter_removed", location, True, f"Parameter {name!r} was removed.")
                continue
            new_param = new_params[key]
            is_required = new_param.get("required") is True
            if key not in old_params:
                qualifier = "Required" if is_required else "Optional"
                self.add("parameter_added", location, is_required, f"{qualifier} parameter {name!r} was added.")
                continue
            old_param = old_params[key]
            was_required = old_param.get("required") is True
            if is_required and not was_required:
                self.add("parameter_now_required", location, True, f"Parameter {name!r} is now required.")
            elif was_required and not is_required:
                self.add("parameter_no_longer_required", location, False, f"Parameter {name!r} is no longer required.")
            self.schema(
                old_param.get("schema"), new_param.get("schema"),
                _location(location, "schema"), request=True,
            )
            self.content(old_param, new_param, location, request=True)

    def request_body(self, old: Mapping, new: Mapping) -> None:
        location = "/requestBody"
        if "requestBody" not in old and "requestBody" not in new:
            return
        old_body = _resolve(self.base, old.get("requestBody"))
        new_body = _resolve(self.candidate, new.get("requestBody"))
        if "requestBody" not in new:
            self.add("request_body_removed", location, True, "Request body was removed.")
        elif "requestBody" not in old:
            required = new_body is not None and new_body.get("required") is True
            self.add("request_body_added", location, required, "Request body was added.")
        elif old_body is not None and new_body is not None:
            was_required = old_body.get("required") is True
            is_required = new_body.get("required") is True
            if is_required and not was_required:
                self.add("request_body_now_required", location, True, "Request body is now required.")
            elif was_required and not is_required:
                self.add("request_body_no_longer_required", location, False, "Request body is no longer required.")
            self.content(old_body, new_body, location, request=True)

    def responses(self, old: Mapping, new: Mapping) -> None:
        old_responses = {str(key): value for key, value in _mapping(old.get("responses")).items()}
        new_responses = {str(key): value for key, value in _mapping(new.get("responses")).items()}
        statuses = old_responses.keys() | new_responses.keys()
        for status in sorted(statuses):
            if status.startswith("x-"):
                continue
            location = _location("", "responses", status)
            if status not in new_responses:
                self.add("response_status_removed", location, True, f"Response status {status!r} was removed.")
            elif status not in old_responses:
                self.add("response_status_added", location, False, f"Response status {status!r} was added.")
            else:
                old_response = _resolve(self.base, old_responses[status])
                new_response = _resolve(self.candidate, new_responses[status])
                if old_response is not None and new_response is not None:
                    self.content(old_response, new_response, location, request=False)

def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Return changes sorted by path, method, operation-relative pointer, and kind.

    Paths are compared by their literal templates. An added or removed path is
    represented by its added or removed HTTP operations, not duplicate path
    records. The verdict is true if at least one reported change is breaking.
    """
    changes: list[Change] = []
    old_paths = _mapping(base.get("paths"))
    new_paths = _mapping(candidate.get("paths"))
    for path in sorted(old_paths.keys() | new_paths.keys()):
        if not isinstance(path, str) or not path.startswith("/"):
            continue
        old_path = _resolve(base, old_paths.get(path))
        new_path = _resolve(candidate, new_paths.get(path))
        if old_path is None or new_path is None:
            continue
        for method in _HTTP_METHODS:
            old = old_path.get(method)
            new = new_path.get(method)
            if old is None and new is None:
                continue
            operation = _OperationDiff(base, candidate, path, method, changes)
            if new is None:
                operation.add("endpoint_removed", "", True, "HTTP operation was removed.")
            elif old is None:
                operation.add("endpoint_added", "", False, "HTTP operation was added.")
            else:
                operation.parameters(old_path, new_path, _mapping(old), _mapping(new))
                operation.request_body(_mapping(old), _mapping(new))
                operation.responses(_mapping(old), _mapping(new))
    changes.sort(key=lambda change: (change["path"], change["method"], change["location"], change["kind"]))
    return DiffResult(
        changes=changes,
        has_breaking_changes=any(change["breaking"] for change in changes),
    )

compare_openapi = diff_openapi
