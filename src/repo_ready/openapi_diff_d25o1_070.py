"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the ``paths`` of a base and
a candidate document (plain mappings, as returned by :func:`json.loads`) and
reports one :class:`ApiChange` per difference it understands:

* paths and HTTP methods: removing one is breaking, adding one is not;
* parameters, identified by location (``in``) and name: a new required
  parameter, or an optional one that became required, is breaking; a new
  optional parameter is not;
* request body schemas (per media type present in both documents): a new
  required property, or an optional one that became required, is breaking;
  a new optional property is not;
* responses: removing a status code, or a property from a response schema,
  is breaking; adding either is not;
* in any compared schema (parameter, request or response): removing ``enum``
  values (a narrowed enum) or changing ``type`` is breaking; adding ``enum``
  values is not.

Schemas are compared recursively through ``properties`` and array ``items``,
and local ``$ref`` pointers (``#/components/...``) are resolved.  Each change
carries a ``location`` such as ``request.application/json.address.zip`` or
``response.200.application/json.items[].id`` naming where it happened.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "BREAKING",
    "HTTP_METHODS",
    "NON_BREAKING",
    "ApiChange",
    "OpenApiDiff",
    "diff_openapi",
]

BREAKING = "breaking"
NON_BREAKING = "non_breaking"

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, ``None`` for path-level changes.
    ``location`` names the parameter, request field or response element that
    changed, and is ``""`` for path and method changes.
    """

    kind: str
    severity: str
    path: str
    method: str | None
    location: str
    message: str

    @property
    def breaking(self) -> bool:
        return self.severity == BREAKING

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiff:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change is breaking."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []
        self.path = ""
        self.method: str | None = None

    def add(self, kind: str, severity: str, location: str, message: str) -> None:
        self.changes.append(
            ApiChange(kind, severity, self.path, self.method, location, message)
        )

    def diff(self) -> list[ApiChange]:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(old_paths.keys() | new_paths.keys()):
            self.path, self.method = path, None
            if path not in new_paths:
                self.add("path_removed", BREAKING, "", f"path {path} was removed")
            elif path not in old_paths:
                self.add("path_added", NON_BREAKING, "", f"path {path} was added")
            else:
                self.diff_path_item(_mapping(old_paths[path]), _mapping(new_paths[path]))
        return sorted(self.changes, key=_sort_key)

    def diff_path_item(self, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            old_op, new_op = old_item.get(method), new_item.get(method)
            if old_op is None and new_op is None:
                continue
            self.method = method
            route = f"{method.upper()} {self.path}"
            if new_op is None:
                self.add("method_removed", BREAKING, "", f"operation {route} was removed")
            elif old_op is None:
                self.add("method_added", NON_BREAKING, "", f"operation {route} was added")
            else:
                self.diff_parameters(
                    self.parameters(self.base, old_item, _mapping(old_op)),
                    self.parameters(self.candidate, new_item, _mapping(new_op)),
                )
                self.diff_request(_mapping(old_op), _mapping(new_op))
                self.diff_responses(_mapping(old_op), _mapping(new_op))

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's own."""
        result: dict[tuple[str, str], Mapping] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            for entry in declared or ():
                parameter = _mapping(_resolve(document, entry))
                result[(str(parameter.get("in")), str(parameter.get("name")))] = parameter
        return result

    def diff_parameters(
        self, old: dict[tuple[str, str], Mapping], new: dict[tuple[str, str], Mapping]
    ) -> None:
        for key in sorted(new):
            location, name = key
            where = f"parameter.{location}.{name}"
            required = _parameter_required(new[key])
            if key not in old:
                if required:
                    self.add(
                        "required_parameter_added", BREAKING, where,
                        f"new required {location} parameter {name!r}",
                    )
                else:
                    self.add(
                        "optional_parameter_added", NON_BREAKING, where,
                        f"new optional {location} parameter {name!r}",
                    )
                continue
            if required and not _parameter_required(old[key]):
                self.add(
                    "parameter_became_required", BREAKING, where,
                    f"{location} parameter {name!r} is now required",
                )
            self.diff_schema(old[key].get("schema"), new[key].get("schema"), where, "request")

    def diff_request(self, old_op: Mapping, new_op: Mapping) -> None:
        old_body = _mapping(_resolve(self.base, old_op.get("requestBody")))
        new_body = _mapping(_resolve(self.candidate, new_op.get("requestBody")))
        self.diff_content(old_body, new_body, "request", "request")

    def diff_responses(self, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = _mapping(old_op.get("responses"))
        new_responses = _mapping(new_op.get("responses"))
        for status in sorted(old_responses.keys() | new_responses.keys(), key=str):
            where = f"response.{status}"
            if status not in new_responses:
                self.add(
                    "response_status_removed", BREAKING, where,
                    f"response status {status} was removed",
                )
            elif status not in old_responses:
                self.add(
                    "response_status_added", NON_BREAKING, where,
                    f"response status {status} was added",
                )
            else:
                self.diff_content(
                    _mapping(_resolve(self.base, old_responses[status])),
                    _mapping(_resolve(self.candidate, new_responses[status])),
                    where,
                    "response",
                )

    def diff_content(self, old: Mapping, new: Mapping, where: str, direction: str) -> None:
        old_content = _mapping(old.get("content"))
        new_content = _mapping(new.get("content"))
        for media_type in sorted(old_content.keys() & new_content.keys()):
            self.diff_schema(
                _mapping(old_content[media_type]).get("schema"),
                _mapping(new_content[media_type]).get("schema"),
                f"{where}.{media_type}",
                direction,
            )

    def diff_schema(
        self, old: object, new: object, where: str, direction: str, seen: frozenset = frozenset()
    ) -> None:
        """Compare two schemas; ``direction`` is ``"request"`` or ``"response"``."""
        refs = (_ref(old), _ref(new))
        if refs != (None, None) and refs in seen:
            return
        seen = seen | {refs}
        old = _mapping(_resolve(self.base, old))
        new = _mapping(_resolve(self.candidate, new))

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(
                "type_changed", BREAKING, where,
                f"type changed from {old['type']!r} to {new['type']!r}",
            )
        if "enum" in old and "enum" in new:
            removed = [value for value in old["enum"] if value not in new["enum"]]
            added = [value for value in new["enum"] if value not in old["enum"]]
            if removed:
                self.add("enum_narrowed", BREAKING, where, f"enum values removed: {removed!r}")
            if added:
                self.add("enum_widened", NON_BREAKING, where, f"enum values added: {added!r}")

        old_props = _mapping(old.get("properties"))
        new_props = _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(old_props.keys() | new_props.keys()):
            field = f"{where}.{name}"
            if name not in new_props:
                if direction == "response":
                    self.add(
                        "response_property_removed", BREAKING, field,
                        f"response property {name!r} was removed",
                    )
                else:
                    self.add(
                        "request_property_removed", NON_BREAKING, field,
                        f"request property {name!r} was removed",
                    )
            elif name not in old_props:
                if direction == "response":
                    self.add(
                        "response_property_added", NON_BREAKING, field,
                        f"response property {name!r} was added",
                    )
                elif name in new_required:
                    self.add(
                        "required_request_property_added", BREAKING, field,
                        f"new required request property {name!r}",
                    )
                else:
                    self.add(
                        "optional_request_property_added", NON_BREAKING, field,
                        f"new optional request property {name!r}",
                    )
            else:
                if direction == "request" and name in new_required and name not in old_required:
                    self.add(
                        "request_property_became_required", BREAKING, field,
                        f"request property {name!r} is now required",
                    )
                self.diff_schema(old_props[name], new_props[name], field, direction, seen)

        if "items" in old and "items" in new:
            self.diff_schema(old["items"], new["items"], f"{where}[]", direction, seen)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _ref(node: object) -> str | None:
    return node.get("$ref") if isinstance(node, Mapping) else None


def _resolve(document: Mapping, node: object) -> object:
    """Follow local ``$ref`` pointers from ``node`` to the object they name."""
    seen: set[str] = set()
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"unresolved $ref {ref!r}")
            node = node[token]
    return node


def _parameter_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


def _sort_key(change: ApiChange) -> tuple:
    return (
        change.path,
        -1 if change.method is None else _METHOD_ORDER[change.method],
        change.location,
        change.kind,
    )


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Raises:
        TypeError: When either document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    return OpenApiDiff(tuple(_Differ(base, candidate).diff()))
