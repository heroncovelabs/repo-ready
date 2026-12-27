"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks the subset of an OpenAPI 3
document that most often breaks clients -- paths, HTTP methods, parameters,
request body schemas and responses -- and reports one :class:`Change` per
difference:

``path_removed`` (breaking) / ``path_added``
    A path key disappeared or appeared.  Operations of a removed path are not
    reported separately.
``operation_removed`` (breaking) / ``operation_added``
    An HTTP method of a kept path disappeared or appeared.
``required_parameter_added`` (breaking) / ``optional_parameter_added``
    A parameter, identified by ``in`` and ``name``, is required now and was
    not before (new, or optional before); or a new optional parameter.  Path
    parameters are always required.
``request_field_required`` (breaking) / ``request_field_added``
    A request schema property is required now and was not before (new, or
    optional before); or a new optional property.
``enum_narrowed`` (breaking) / ``enum_widened``
    A request schema (body or parameter) accepts fewer or more enum values.
    Adding an ``enum`` narrows; dropping it widens.
``response_removed`` (breaking) / ``response_added``
    A response status code disappeared or appeared.
``response_property_removed`` (breaking) / ``response_property_added``
    A response schema property disappeared or appeared.

Schemas are compared recursively through ``properties`` and array ``items``
for media types present in both documents.  Local ``$ref`` pointers such as
``#/components/schemas/User`` are resolved, and recursive schemas are walked
once per pair of nodes.

Changes are sorted by path, method, location and kind, so the report depends
only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "BREAKING_KINDS",
    "HTTP_METHODS",
    "Change",
    "DiffReport",
    "diff_openapi",
]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: Change kinds that break existing clients.
BREAKING_KINDS = frozenset(
    {
        "path_removed",
        "operation_removed",
        "required_parameter_added",
        "request_field_required",
        "enum_narrowed",
        "response_removed",
        "response_property_removed",
    }
)


@dataclass(frozen=True, order=True)
class Change:
    """One difference between two OpenAPI documents.

    ``method`` is the lower-case HTTP method, empty for path-level changes.
    ``location`` names the parameter, body field or response the change is
    about, for example ``request application/json body.address.city``, and is
    empty for path- and operation-level changes.  Field order is sort order.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str


@dataclass(frozen=True)
class DiffReport:
    """The sorted changes from a base document to a candidate document."""

    changes: tuple[Change, ...]

    @property
    def has_breaking_changes(self) -> bool:
        """Gate verdict: ``True`` when any change breaks existing clients."""
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[Change, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _resolve(document: Mapping, node: object) -> Mapping:
    """Follow local ``$ref`` pointers from ``node``; non-objects become ``{}``."""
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
    return node if isinstance(node, Mapping) else {}


def _is_required(parameter: Mapping) -> bool:
    return parameter.get("in") == "path" or parameter.get("required") is True


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[Change] = []

    def add(self, kind: str, path: str, method: str, location: str, message: str) -> None:
        self.changes.append(
            Change(path, method, location, kind, kind in BREAKING_KINDS, message)
        )

    def diff(self) -> None:
        old_paths = _resolve(self.base, self.base.get("paths"))
        new_paths = _resolve(self.candidate, self.candidate.get("paths"))
        for path in old_paths.keys() - new_paths.keys():
            self.add("path_removed", path, "", "", f"path {path} was removed")
        for path in new_paths.keys() - old_paths.keys():
            self.add("path_added", path, "", "", f"path {path} was added")
        for path in old_paths.keys() & new_paths.keys():
            self.diff_path_item(
                path,
                _resolve(self.base, old_paths[path]),
                _resolve(self.candidate, new_paths[path]),
            )

    def diff_path_item(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            route = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add("operation_removed", path, method, "", f"operation {route} was removed")
            elif method in new_item and method not in old_item:
                self.add("operation_added", path, method, "", f"operation {route} was added")
            elif method in old_item:
                old_operation = _resolve(self.base, old_item[method])
                new_operation = _resolve(self.candidate, new_item[method])
                self.diff_parameters(
                    path,
                    method,
                    self.parameters(self.base, old_item, old_operation),
                    self.parameters(self.candidate, new_item, new_operation),
                )
                self.diff_request_body(
                    path,
                    method,
                    _resolve(self.base, old_operation.get("requestBody")),
                    _resolve(self.candidate, new_operation.get("requestBody")),
                )
                self.diff_responses(
                    path,
                    method,
                    _resolve(self.base, old_operation.get("responses")),
                    _resolve(self.candidate, new_operation.get("responses")),
                )

    @staticmethod
    def parameters(
        document: Mapping, item: Mapping, operation: Mapping
    ) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by the operation's, keyed by (in, name)."""
        result: dict[tuple[str, str], Mapping] = {}
        for entry in [*(item.get("parameters") or []), *(operation.get("parameters") or [])]:
            parameter = _resolve(document, entry)
            result[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return result

    def diff_parameters(
        self,
        path: str,
        method: str,
        old_parameters: dict[tuple[str, str], Mapping],
        new_parameters: dict[tuple[str, str], Mapping],
    ) -> None:
        route = f"{method.upper()} {path}"
        for (where, name), parameter in new_parameters.items():
            location = f"parameter {where}.{name}"
            old = old_parameters.get((where, name))
            if _is_required(parameter) and (old is None or not _is_required(old)):
                self.add(
                    "required_parameter_added", path, method, location,
                    f"{route} now requires {where} parameter {name!r}",
                )
            elif old is None:
                self.add(
                    "optional_parameter_added", path, method, location,
                    f"{route} accepts new optional {where} parameter {name!r}",
                )
            if old is not None:
                self.diff_schema(
                    path, method, location, old.get("schema"), parameter.get("schema"),
                    request=True,
                )

    def diff_request_body(
        self, path: str, method: str, old_body: Mapping, new_body: Mapping
    ) -> None:
        old_content = _resolve(self.base, old_body.get("content"))
        new_content = _resolve(self.candidate, new_body.get("content"))
        for media_type in old_content.keys() & new_content.keys():
            self.diff_schema(
                path, method, f"request {media_type} body",
                _resolve(self.base, old_content[media_type]).get("schema"),
                _resolve(self.candidate, new_content[media_type]).get("schema"),
                request=True,
            )

    def diff_responses(
        self, path: str, method: str, old_responses: Mapping, new_responses: Mapping
    ) -> None:
        route = f"{method.upper()} {path}"
        for status in old_responses.keys() - new_responses.keys():
            self.add(
                "response_removed", path, method, f"response {status}",
                f"{route} no longer returns status {status}",
            )
        for status in new_responses.keys() - old_responses.keys():
            self.add(
                "response_added", path, method, f"response {status}",
                f"{route} may now return status {status}",
            )
        for status in old_responses.keys() & new_responses.keys():
            old_content = _resolve(
                self.base, _resolve(self.base, old_responses[status]).get("content")
            )
            new_content = _resolve(
                self.candidate, _resolve(self.candidate, new_responses[status]).get("content")
            )
            for media_type in old_content.keys() & new_content.keys():
                self.diff_schema(
                    path, method, f"response {status} {media_type} body",
                    _resolve(self.base, old_content[media_type]).get("schema"),
                    _resolve(self.candidate, new_content[media_type]).get("schema"),
                    request=False,
                )

    def diff_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_node: object,
        new_node: object,
        *,
        request: bool,
        active: frozenset[tuple[int, int]] = frozenset(),
    ) -> None:
        old = _resolve(self.base, old_node)
        new = _resolve(self.candidate, new_node)
        pair = (id(old), id(new))
        if pair in active:
            return
        active = active | {pair}
        route = f"{method.upper()} {path}"

        if request:
            self.diff_enum(path, method, location, old, new)

        old_properties = _resolve(self.base, old.get("properties"))
        new_properties = _resolve(self.candidate, new.get("properties"))
        if request:
            old_required = set(old.get("required") or ())
            new_required = set(new.get("required") or ())
            for name in new_properties.keys() - old_properties.keys():
                if name in new_required:
                    self.add(
                        "request_field_required", path, method, f"{location}.{name}",
                        f"{route} requires new request field {name!r}",
                    )
                else:
                    self.add(
                        "request_field_added", path, method, f"{location}.{name}",
                        f"{route} accepts new optional request field {name!r}",
                    )
            for name in old_properties.keys() & (new_required - old_required):
                self.add(
                    "request_field_required", path, method, f"{location}.{name}",
                    f"{route} now requires request field {name!r}",
                )
        else:
            for name in old_properties.keys() - new_properties.keys():
                self.add(
                    "response_property_removed", path, method, f"{location}.{name}",
                    f"{route} no longer returns property {name!r}",
                )
            for name in new_properties.keys() - old_properties.keys():
                self.add(
                    "response_property_added", path, method, f"{location}.{name}",
                    f"{route} returns new property {name!r}",
                )

        for name in old_properties.keys() & new_properties.keys():
            self.diff_schema(
                path, method, f"{location}.{name}", old_properties[name], new_properties[name],
                request=request, active=active,
            )
        if "items" in old and "items" in new:
            self.diff_schema(
                path, method, f"{location}[]", old["items"], new["items"],
                request=request, active=active,
            )

    def diff_enum(self, path: str, method: str, location: str, old: Mapping, new: Mapping) -> None:
        route = f"{method.upper()} {path}"
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if new_enum is not None and old_enum is None:
            self.add(
                "enum_narrowed", path, method, location,
                f"{route} now restricts {location} to {list(new_enum)!r}",
            )
        elif old_enum is not None and new_enum is None:
            self.add(
                "enum_widened", path, method, location,
                f"{route} no longer restricts {location} to an enum",
            )
        elif old_enum is not None and new_enum is not None:
            removed = [value for value in old_enum if value not in new_enum]
            added = [value for value in new_enum if value not in old_enum]
            if removed:
                self.add(
                    "enum_narrowed", path, method, location,
                    f"{route} no longer accepts {removed!r} for {location}",
                )
            elif added:
                self.add(
                    "enum_widened", path, method, location,
                    f"{route} accepts new values {added!r} for {location}",
                )


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffReport:
    """Return the changes from OpenAPI document ``base`` to ``candidate``.

    Args:
        base: The current document, as a mapping (for example from ``json.loads``).
        candidate: The proposed document.

    Returns:
        A :class:`DiffReport` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a ``$ref`` is not local, circular or unresolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return DiffReport(tuple(sorted(differ.changes)))
