"""A task's reward from the accessibility tree: assertions that name elements, each checked exactly against
the tree, so the same screen always scores the same, with no model in the loop.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

AX_FIELDS = ("id", "role", "label", "label_contains", "value")


def validate_assertions(assertions: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The assertions, each naming an element by at least one of AX_FIELDS, with no other key but `present`: a
    misspelt key (`lable`) would name nothing, and an absent nothing always passes."""
    out = []
    for i, a in enumerate(assertions):
        if not isinstance(a, Mapping) or set(a) - {*AX_FIELDS, "present"} or not set(a) & set(AX_FIELDS):
            raise ValueError(f"assertions[{i}]: names an element by {', '.join(AX_FIELDS)}, with present? and "
                             "nothing else")
        out.append(dict(a))
    return out


def check_ax_assertions(tree: Iterable[Mapping[str, Any]], assertions: Iterable[Mapping[str, Any]], *,
                        complete: bool = True) -> list[dict[str, Any]]:
    """Each assertion against the tree: one result per assertion, `passed` true or false, never an exception.

    An assertion names an element by any of `id`, `role`, `label`, `label_contains`, `value` (every given field must
    match) and says `present` (default true): whether such an element must be on the screen. Matching is exact, so the
    same tree always gives the same answer. On a tree that is not `complete` (truncated, or never read) an element's
    absence proves nothing, so `present: false` fails closed.
    """
    elements = list(tree)
    out = []
    for a in assertions:
        want_present = bool(a.get("present", True))
        found = any(_matches(e, a) for e in elements)
        out.append({"assertion": dict(a), "passed": found == want_present and (want_present or complete)})
    return out


def _matches(e: Mapping[str, Any], a: Mapping[str, Any]) -> bool:
    for key in ("id", "role", "label", "value"):
        if key in a and e.get(key, "") != a[key]:
            return False
    if "label_contains" in a and str(a["label_contains"]) not in str(e.get("label", "")):
        return False
    return any(k in a for k in AX_FIELDS)


def ax_reward(results: list[dict[str, Any]]) -> float:
    """The share of assertions passed; 0.0 with none, so an empty check never scores."""
    if not results:
        return 0.0
    return sum(1 for r in results if r["passed"]) / len(results)
