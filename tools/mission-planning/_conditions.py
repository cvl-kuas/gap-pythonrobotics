"""Blackboard conditions shared by the state-machine guards and the
behaviour-tree ``Condition`` nodes of the mission-planning bundle.

PythonRobotics (https://github.com/AtsushiSakai/PythonRobotics, MIT) uses
Python callables for guards (``MissionPlanning/StateMachine/state_machine.py``)
and for custom leaf nodes (``MissionPlanning/BehaviorTree/behavior_tree.py``).
A GaP tool takes JSON-like data, so a callable becomes a small expression
evaluated against a blackboard dict:

- ``True`` / ``False`` — a constant;
- ``"key"`` — truthiness of ``blackboard["key"]``; ``"!key"`` negates it;
  ``"a.b"`` descends into nested dicts when ``"a.b"`` itself is not a key;
- ``{"key": k, "op": op, "value": v}`` — a comparison; ``op`` is one of
  ``== != < <= > >= in not_in truthy falsy exists`` (default ``truthy``) and
  ``"value_key"`` may replace ``"value"`` to compare with another entry;
- ``{"all": [...]}``, ``{"any": [...]}``, ``{"not": expr}`` — combinations.

Copyright (c) 2016 - now Atsushi Sakai and other contributors (MIT).
"""

from __future__ import annotations

import operator

_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "in": lambda a, b: a in b,
    "not_in": lambda a, b: a not in b,
}
_UNARY = ("truthy", "falsy", "exists")
OPS = tuple(_COMPARE) + _UNARY


class MissingKey(Exception):
    """A condition refers to a key the blackboard does not hold."""

    def __init__(self, key: str):
        super().__init__(key)
        self.key = key


def check(expr, where: str = "condition") -> list[str]:
    """Return what is wrong with a condition expression (``[]`` when fine)."""
    if isinstance(expr, bool):
        return []
    if isinstance(expr, str):
        return [] if expr.lstrip("!") else [f"{where}: empty key"]
    if not isinstance(expr, dict):
        return [f"{where}: must be a bool, a key string or a dict, got {type(expr).__name__}"]
    combos = [k for k in ("all", "any", "not", "key") if k in expr]
    if len(combos) != 1:
        return [f"{where}: needs exactly one of 'key', 'all', 'any', 'not'"]
    kind = combos[0]
    if kind in ("all", "any"):
        if not isinstance(expr[kind], list | tuple):
            return [f"{where}: '{kind}' must be a list"]
        out = []
        for i, sub in enumerate(expr[kind]):
            out += check(sub, f"{where}.{kind}[{i}]")
        return out
    if kind == "not":
        return check(expr["not"], f"{where}.not")
    if not isinstance(expr["key"], str) or not expr["key"]:
        return [f"{where}: 'key' must be a non-empty string"]
    op = expr.get("op", "truthy")
    if op not in OPS:
        return [f"{where}: unknown op {op!r} (use one of {', '.join(OPS)})"]
    if op in _COMPARE:
        if ("value" in expr) == ("value_key" in expr):
            return [f"{where}: op {op!r} needs exactly one of 'value' or 'value_key'"]
        if "value_key" in expr and not isinstance(expr["value_key"], str):
            return [f"{where}: 'value_key' must be a string"]
    return []


def keys(expr) -> list[str]:
    """Blackboard keys a (valid) condition expression reads, in order."""
    if isinstance(expr, str):
        return [expr.lstrip("!")]
    if not isinstance(expr, dict):
        return []
    out: list[str] = []
    if "all" in expr or "any" in expr:
        for sub in expr.get("all", expr.get("any")):
            out += keys(sub)
    elif "not" in expr:
        out += keys(expr["not"])
    elif "key" in expr:
        out.append(expr["key"])
        if "value_key" in expr:
            out.append(expr["value_key"])
    return out


def label(expr) -> str:
    """Short human-readable form of a condition (diagram and reason text)."""
    if isinstance(expr, bool):
        return str(expr).lower()
    if isinstance(expr, str):
        return expr
    if isinstance(expr, dict):
        if isinstance(expr.get("name"), str):
            return expr["name"]
        if "all" in expr:
            return "(" + " and ".join(label(e) for e in expr["all"]) + ")"
        if "any" in expr:
            return "(" + " or ".join(label(e) for e in expr["any"]) + ")"
        if "not" in expr:
            return "not " + label(expr["not"])
        op = expr.get("op", "truthy")
        if op in _UNARY:
            return expr["key"] if op == "truthy" else f"{expr['key']} {op}"
        rhs = expr["value_key"] if "value_key" in expr else repr(expr["value"])
        return f"{expr['key']} {op} {rhs}"
    return repr(expr)


def _lookup(blackboard: dict, key: str):
    if key in blackboard:
        return blackboard[key]
    node = blackboard
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise MissingKey(key)
        node = node[part]
    return node


def evaluate(expr, blackboard: dict) -> bool:
    """Evaluate a valid condition; raises :class:`MissingKey` for an absent key."""
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, str):
        negate = len(expr) - len(expr.lstrip("!"))
        value = bool(_lookup(blackboard, expr.lstrip("!")))
        return value if negate % 2 == 0 else not value
    if "all" in expr:
        return all(evaluate(e, blackboard) for e in expr["all"])
    if "any" in expr:
        return any(evaluate(e, blackboard) for e in expr["any"])
    if "not" in expr:
        return not evaluate(expr["not"], blackboard)
    op = expr.get("op", "truthy")
    if op == "exists":
        try:
            _lookup(blackboard, expr["key"])
        except MissingKey:
            return False
        return True
    value = _lookup(blackboard, expr["key"])
    if op == "truthy":
        return bool(value)
    if op == "falsy":
        return not value
    other = _lookup(blackboard, expr["value_key"]) if "value_key" in expr else expr["value"]
    try:
        return bool(_COMPARE[op](value, other))
    except TypeError as exc:
        raise ValueError(
            f"condition {label(expr)!r}: cannot compare {value!r} with {other!r}") from exc
